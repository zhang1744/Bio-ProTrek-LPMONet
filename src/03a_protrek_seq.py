"""Step 3A: Extract ProTrek-650M residue-level sequence representations H_seq (L x 1280) into HDF5."""
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

PROJECT = Path(__file__).resolve().parents[1]
PROTREK_REPO = Path(os.environ.get("PROTREK_REPO", PROJECT / "tools/ProTrek"))
PROTREK_WEIGHTS = Path(os.environ.get("PROTREK_WEIGHTS", PROJECT / "models/ProTrek_650M"))

sys.path.insert(0, str(PROTREK_REPO / "model" / "ProTrek"))
from protein_encoder import ProteinEncoder


def load_protrek_seq_encoder(device: str):
    ckpt = torch.load(
        PROTREK_WEIGHTS / "ProTrek_650M.pt",
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    weights = ckpt.get("model", ckpt)
    encoder = ProteinEncoder(
        str(PROTREK_WEIGHTS / "esm2_t33_650M_UR50D"),
        1024,
        load_pretrained=False,
    )
    prefix = "1."
    selected = {k[len(prefix):]: v for k, v in weights.items() if k.startswith(prefix)}
    missing, _ = encoder.load_state_dict(selected, strict=False)
    inactive = {
        "model.esm.embeddings.position_embeddings.weight",
        "model.esm.contact_head.regression.weight",
        "model.esm.contact_head.regression.bias",
    }
    if set(missing) - inactive:
        raise ValueError(f"ProTrek seq encoder missing weights: {sorted(set(missing) - inactive)}")
    encoder.eval().requires_grad_(False).to(device)
    return encoder


@torch.no_grad()
def main():
    device = os.environ.get("PROTREK_DEVICE", "cuda:0")
    batch_size = int(os.environ.get("PROTREK_BS", "16"))

    df = pd.read_csv(PROJECT / "data/dataset_splits.csv")
    out_h5 = PROJECT / "features/protrek_seq.h5"
    out_h5.parent.mkdir(parents=True, exist_ok=True)

    # Sort by length for minimal padding overhead
    order = np.argsort(df["length"].values)
    seq_ids = df["seq_id"].values[order]
    seqs = df["seq"].values[order]

    done_ids = set()
    if out_h5.is_file():
        with h5py.File(out_h5, "r") as hf:
            done_ids = set(hf.keys())

    todo = [(sid, seq) for sid, seq in zip(seq_ids, seqs) if sid not in done_ids]
    print(f"ProTrek-650M Sequence Encoder on {device}: total={len(df)}, cached={len(done_ids)}, todo={len(todo)}", flush=True)
    if not todo:
        print("All ProTrek sequence embeddings already cached!", flush=True)
        return

    t0 = time.time()
    encoder = load_protrek_seq_encoder(device)
    tok = encoder.tokenizer
    backbone = encoder.model.esm if hasattr(encoder.model, "esm") else encoder.model
    print(f"Loaded ProTrek-650M ProteinEncoder in {time.time() - t0:.1f}s", flush=True)

    t_start = time.time()
    processed = 0
    with h5py.File(out_h5, "a") as hf:
        for i in range(0, len(todo), batch_size):
            batch = todo[i : i + batch_size]
            b_ids = [x[0] for x in batch]
            b_seqs = [x[1] for x in batch]

            inputs = tok(b_seqs, return_tensors="pt", padding=True)
            inputs = {k: v.to(device) for k, v in inputs.items()}

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = backbone(**inputs)
                hidden = out.last_hidden_state  # [B, L_max+2, 1280]
                cls_pooled = F.normalize(encoder.out(hidden[:, 0]).float(), dim=-1)

            hidden_np = hidden.to(torch.float16).cpu().numpy()
            pooled_np = cls_pooled.cpu().numpy().astype(np.float32)

            for idx, (sid, seq) in enumerate(zip(b_ids, b_seqs)):
                L = len(seq)
                h_res = hidden_np[idx, 1 : L + 1]  # exact L residues excluding <cls>/<eos>
                assert h_res.shape == (L, 1280), f"Shape mismatch for {sid}: {h_res.shape}"
                grp = hf.create_group(sid)
                grp.create_dataset("h_seq", data=h_res, dtype=np.float16)
                grp.create_dataset("pooled_seq", data=pooled_np[idx], dtype=np.float32)

            processed += len(batch)
            if processed % 512 == 0 or processed == len(todo):
                elapsed = time.time() - t_start
                rate = processed / max(elapsed, 1e-6)
                eta = (len(todo) - processed) / max(rate, 1e-6)
                print(
                    f"[ProTrek-Seq] {processed}/{len(todo)} ({processed/len(todo)*100:.1f}%) | "
                    f"{rate:.1f} seq/s | ETA {eta:.0f}s",
                    flush=True,
                )

    print(f"Finished ProTrek-650M Sequence residue extraction in {time.time() - t_start:.1f}s -> {out_h5}", flush=True)


if __name__ == "__main__":
    main()
