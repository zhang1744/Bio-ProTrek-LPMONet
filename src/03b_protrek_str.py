"""Step 3B: Extract Foldseek 3Di strings + ProTrek-650M residue-level structure representations H_str (L x 640) into HDF5."""
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

PROJECT = Path(__file__).resolve().parents[1]
STRUCT_DIR = PROJECT / "structures"
TMP_3DI = PROJECT / "tmp" / "3di"
TMP_3DI.mkdir(parents=True, exist_ok=True)

PROTREK_REPO = Path(os.environ.get("PROTREK_REPO", PROJECT / "tools/ProTrek"))
PROTREK_WEIGHTS = Path(os.environ.get("PROTREK_WEIGHTS", PROJECT / "models/ProTrek_650M"))
FOLDSEEK_BIN = os.environ.get(
    "LPMO_FOLDSEEK",
    "foldseek",
)

sys.path.insert(0, str(PROTREK_REPO / "model" / "ProTrek"))
from structure_encoder import StructureEncoder


def extract_3di_chunk(items):
    """Run foldseek structureto3didescriptor on a batch of PDBs in one call."""
    results = {}
    with TemporaryDirectory(prefix="fs3di_", dir=TMP_3DI) as tmp:
        tmp_p = Path(tmp)
        pdb_dir = tmp_p / "pdbs"
        pdb_dir.mkdir()
        seq_map = {}
        for sid, seq in items:
            src = STRUCT_DIR / f"{sid}.pdb"
            if src.is_file() and src.stat().st_size > 1000:
                os.symlink(src, pdb_dir / f"{sid}.pdb")
                seq_map[sid] = seq
        if not seq_map:
            return results
        out_tsv = tmp_p / "desc.tsv"
        subprocess.run(
            [
                FOLDSEEK_BIN,
                "structureto3didescriptor",
                "--threads",
                "1",
                "--chain-name-mode",
                "1",
                "-v",
                "0",
                str(pdb_dir),
                str(out_tsv),
            ],
            check=True,
        )
        for line in out_tsv.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            name = parts[0].split()[0]
            # Strip chain suffix (_A) and optional .pdb
            if name.endswith("_A"):
                name = name[:-2]
            if name.endswith(".pdb"):
                name = name[:-4]
            if name in seq_map:
                di = parts[2].lower().strip()
                if len(di) == len(seq_map[name]):
                    results[name] = di
    return results


def load_protrek_str_encoder(device: str):
    ckpt = torch.load(
        PROTREK_WEIGHTS / "ProTrek_650M.pt",
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    weights = ckpt.get("model", ckpt)
    encoder = StructureEncoder(str(PROTREK_WEIGHTS / "foldseek_t30_150M"), 1024)
    prefix = "3."
    selected = {k[len(prefix):]: v for k, v in weights.items() if k.startswith(prefix)}
    missing, _ = encoder.load_state_dict(selected, strict=False)
    inactive = {
        "model.esm.embeddings.position_embeddings.weight",
        "model.esm.contact_head.regression.weight",
        "model.esm.contact_head.regression.bias",
    }
    if set(missing) - inactive:
        raise ValueError(f"ProTrek str encoder missing weights: {sorted(set(missing) - inactive)}")
    encoder.eval().requires_grad_(False).to(device)
    return encoder


@torch.no_grad()
def main():
    device = os.environ.get("PROTREK_DEVICE", "cuda:0")
    batch_size = int(os.environ.get("PROTREK_BS", "32"))
    workers = int(os.environ.get("FOLDSEEK_WORKERS", "24"))

    df = pd.read_csv(PROJECT / "data/dataset_splits.csv")
    cache_3di = PROJECT / "data/foldseek_3di.csv"

    # Step 1: Extract 3Di strings in parallel via Foldseek
    if cache_3di.is_file():
        di_df = pd.read_csv(cache_3di)
        di_map = dict(zip(di_df["seq_id"], di_df["seq_3di"]))
    else:
        di_map = {}

    missing_3di = [(sid, seq) for sid, seq in zip(df["seq_id"], df["seq"]) if sid not in di_map]
    if missing_3di:
        print(f"Extracting Foldseek 3Di for {len(missing_3di)} structures using {workers} workers...", flush=True)
        t0 = time.time()
        chunk_size = max(1, len(missing_3di) // (workers * 4))
        chunks = [missing_3di[i : i + chunk_size] for i in range(0, len(missing_3di), chunk_size)]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(extract_3di_chunk, ch) for ch in chunks]
            for fut in as_completed(futs):
                di_map.update(fut.result())
        pd.DataFrame(
            [{"seq_id": sid, "seq_3di": di_map.get(sid, "")} for sid in df["seq_id"]]
        ).to_csv(cache_3di, index=False)
        n_valid = sum(1 for sid in df["seq_id"] if len(di_map.get(sid, "")) > 0)
        print(f"Foldseek 3Di done in {time.time() - t0:.1f}s: valid={n_valid}/{len(df)}", flush=True)

    # Step 2: Run ProTrek-650M StructureEncoder on GPU
    out_h5 = PROJECT / "features/protrek_str.h5"
    done_ids = set()
    if out_h5.is_file():
        with h5py.File(out_h5, "r") as hf:
            done_ids = set(hf.keys())

    order = np.argsort(df["length"].values)
    todo = []
    for idx in order:
        sid = df["seq_id"].values[idx]
        L = int(df["length"].values[idx])
        di = str(di_map.get(sid, ""))
        if sid not in done_ids and len(di) == L:
            todo.append((sid, di, L))

    print(f"ProTrek-650M Structure Encoder on {device}: total={len(df)}, cached={len(done_ids)}, todo={len(todo)}", flush=True)
    if not todo:
        print("All ProTrek structure embeddings already cached!", flush=True)
        return

    t0 = time.time()
    encoder = load_protrek_str_encoder(device)
    tok = encoder.tokenizer
    backbone = encoder.model.esm if hasattr(encoder.model, "esm") else encoder.model
    print(f"Loaded ProTrek-650M StructureEncoder in {time.time() - t0:.1f}s", flush=True)

    t_start = time.time()
    processed = 0
    with h5py.File(out_h5, "a") as hf:
        for i in range(0, len(todo), batch_size):
            batch = todo[i : i + batch_size]
            b_ids = [x[0] for x in batch]
            b_dis = [x[1] for x in batch]
            b_lens = [x[2] for x in batch]

            inputs = tok(b_dis, return_tensors="pt", padding=True)
            inputs = {k: v.to(device) for k, v in inputs.items()}

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = backbone(**inputs)
                hidden = out.last_hidden_state  # [B, L_max+2, 640]
                cls_pooled = F.normalize(encoder.out(hidden[:, 0]).float(), dim=-1)

            hidden_np = hidden.to(torch.float16).cpu().numpy()
            pooled_np = cls_pooled.cpu().numpy().astype(np.float32)

            for idx, (sid, L) in enumerate(zip(b_ids, b_lens)):
                h_res = hidden_np[idx, 1 : L + 1]
                assert h_res.shape == (L, 640), f"Shape mismatch for {sid}: {h_res.shape}"
                grp = hf.create_group(sid)
                grp.create_dataset("h_str", data=h_res, dtype=np.float16)
                grp.create_dataset("pooled_str", data=pooled_np[idx], dtype=np.float32)

            processed += len(batch)
            if processed % 512 == 0 or processed == len(todo):
                elapsed = time.time() - t_start
                rate = processed / max(elapsed, 1e-6)
                eta = (len(todo) - processed) / max(rate, 1e-6)
                print(
                    f"[ProTrek-Str] {processed}/{len(todo)} ({processed/len(todo)*100:.1f}%) | "
                    f"{rate:.1f} seq/s | ETA {eta:.0f}s",
                    flush=True,
                )

    print(f"Finished ProTrek-650M Structure residue extraction in {time.time() - t_start:.1f}s -> {out_h5}", flush=True)


if __name__ == "__main__":
    main()
