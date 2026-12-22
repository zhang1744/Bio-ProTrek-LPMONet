"""Step 1C: Batched ESMFold fallback on RTX 4090 GPUs (supports --only_non_uniprot for concurrent run alongside AFDB)."""
import argparse
import os
import re
import time
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoTokenizer, EsmForProteinFolding

PROJECT = Path(__file__).resolve().parents[1]
STRUCT_DIR = PROJECT / "structures"
STRUCT_DIR.mkdir(exist_ok=True)
ESMFOLD_WEIGHTS = Path(os.environ.get("ESMFOLD_WEIGHTS", PROJECT / "models/esmfold_v1"))
UNIPROT_RE = re.compile(r"^([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9]([A-Z][A-Z0-9]{2}[0-9]){1,2})$")


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--batch_tokens", type=int, default=1400)
    ap.add_argument("--only_non_uniprot", action="store_true")
    args = ap.parse_args()

    df = pd.read_csv(PROJECT / "data/dataset_splits.csv")
    missing = []
    for sid, seq, acc_str in zip(df["seq_id"], df["seq"], df["accession"]):
        p = STRUCT_DIR / f"{sid}.pdb"
        if p.is_file() and p.stat().st_size > 1000:
            continue
        if args.only_non_uniprot:
            is_uni = any(UNIPROT_RE.match(a.strip()) for a in str(acc_str).split(";") if a.strip())
            if is_uni:
                continue
        missing.append((sid, seq))

    missing.sort(key=lambda x: (len(x[1]), x[0]))
    todo = missing[args.shard :: args.shards]
    print(
        f"[ESMFold shard {args.shard}/{args.shards} on {args.device} only_non_uni={args.only_non_uniprot}] "
        f"total_missing={len(missing)}, shard_todo={len(todo)}",
        flush=True,
    )
    if not todo:
        print("No missing structures in this shard!", flush=True)
        return

    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(ESMFOLD_WEIGHTS, local_files_only=True)
    model = EsmForProteinFolding.from_pretrained(ESMFOLD_WEIGHTS, local_files_only=True)
    model.esm = model.esm.half()
    model.trunk.set_chunk_size(64)
    model = model.to(args.device).eval()
    print(f"Loaded ESMFold on {args.device} in {time.time() - t0:.1f}s", flush=True)

    batches = []
    cur = []
    for item in todo:
        L = len(item[1])
        if cur and (L > 520 or (len(cur) + 1) * L > args.batch_tokens or len(cur) >= 4):
            batches.append(cur)
            cur = []
        cur.append(item)
    if cur:
        batches.append(cur)

    t_start = time.time()
    done = 0
    for b_idx, batch in enumerate(batches):
        batch = [
            (sid, seq)
            for sid, seq in batch
            if not ((STRUCT_DIR / f"{sid}.pdb").is_file() and (STRUCT_DIR / f"{sid}.pdb").stat().st_size > 1000)
        ]
        if not batch:
            continue
        b_ids = [x[0] for x in batch]
        b_seqs = [x[1] for x in batch]

        try:
            tokenized = tokenizer(b_seqs, return_tensors="pt", add_special_tokens=False, padding=True)
            tokenized = {k: v.to(args.device) for k, v in tokenized.items()}
            outputs = model(**tokenized)
            pdbs = model.output_to_pdb(outputs)
            for sid, pdb_txt in zip(b_ids, pdbs):
                out_p = STRUCT_DIR / f"{sid}.pdb"
                tmp_p = STRUCT_DIR / f"{sid}.{os.getpid()}.part"
                tmp_p.write_text(pdb_txt, encoding="utf-8")
                tmp_p.replace(out_p)
            done += len(batch)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            for sid, seq in batch:
                tokenized = tokenizer([seq], return_tensors="pt", add_special_tokens=False)
                tokenized = {k: v.to(args.device) for k, v in tokenized.items()}
                outputs = model(**tokenized)
                pdb_txt = model.output_to_pdb(outputs)[0]
                out_p = STRUCT_DIR / f"{sid}.pdb"
                tmp_p = STRUCT_DIR / f"{sid}.{os.getpid()}.part"
                tmp_p.write_text(pdb_txt, encoding="utf-8")
                tmp_p.replace(out_p)
                done += 1
                torch.cuda.empty_cache()

        if done % 25 == 0 or b_idx == len(batches) - 1:
            elapsed = time.time() - t_start
            rate = done / max(elapsed, 1e-6)
            eta = (len(todo) - done) / max(rate, 1e-6)
            print(
                f"[ESMFold shard {args.shard}] {done}/{len(todo)} ({done/len(todo)*100:.1f}%) | "
                f"len~{len(b_seqs[-1])} | {rate:.2f} seq/s | ETA {eta/60:.1f} min",
                flush=True,
            )

    print(f"[ESMFold shard {args.shard}] Completed {done} structures in {(time.time()-t_start)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
