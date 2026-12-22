"""Step 2: 12-shard parallel SignalP 6.0 across 96 CPU cores."""
import os
import sys
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT / "data"
OUT_DIR = PROJECT / "tool_outputs" / "signalp6_shards"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SIGNALP_PKG = Path(os.environ.get("SIGNALP_PKG", PROJECT / "tools/signalp-6-package"))
PY_BIN = os.environ.get("SIGNALP_PYTHON", sys.executable)


def locate_his1(seq: str, cs: int):
    if cs <= 0:
        for j in (0, 1):
            if j < len(seq) and seq[j] == "H":
                return j, j
        return -1, 99
    for off in (0, -1, 1, -2, 2):
        j = cs + off
        if 0 <= j < len(seq) and seq[j] == "H":
            return j, off
    return -1, 99


def parse_signalp_txt(path: Path) -> pd.DataFrame:
    rows = []
    p_other_col = None
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("# ID\t"):
                cols = line[2:].rstrip("\n").split("\t")
                p_other_col = cols.index("OTHER")
                continue
            if line.startswith("#") or not line.strip():
                continue
            parts = line.rstrip("\n").split("\t")
            sid = parts[0].split()[0]
            pred = parts[1]
            p_other = float(parts[p_other_col])
            m = re.search(r"CS pos:\s*(\d+)-(\d+)\.\s*Pr:\s*([\d.]+)", line)
            cs_pos = int(m.group(1)) if m else 0
            cs_prob = float(m.group(3)) if m else 0.0
            rows.append(
                {
                    "seq_id": sid,
                    "sp_type": pred,
                    "sp_prob": max(0.0, min(1.0, 1.0 - p_other)),
                    "cs_pos": cs_pos,
                    "cs_prob": cs_prob,
                    "has_sp": int(pred != "OTHER"),
                }
            )
    return pd.DataFrame(rows)


def run_shard(shard_id: int, items: list):
    sdir = OUT_DIR / f"shard_{shard_id:02d}"
    sdir.mkdir(parents=True, exist_ok=True)
    pred_txt = sdir / "prediction_results.txt"
    if pred_txt.is_file() and pred_txt.stat().st_size > 200:
        return parse_signalp_txt(pred_txt)

    fa = sdir / "input.fasta"
    with open(fa, "w", encoding="utf-8") as fh:
        for sid, seq in items:
            fh.write(f">{sid}\n{seq}\n")

    env = dict(os.environ)
    env["PYTHONPATH"] = str(SIGNALP_PKG)
    env["MPLCONFIGDIR"] = str(PROJECT / "tmp" / f"mpl_{shard_id}")
    env["OMP_NUM_THREADS"] = "8"
    env["MKL_NUM_THREADS"] = "8"
    Path(env["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

    cmd = [
        PY_BIN,
        "-c",
        "import sys; from signalp import predict; sys.argv[0]='signalp6'; predict()",
        "--mode", "slow-sequential",
        "--model_dir", str(SIGNALP_PKG / "models"),
        "--fastafile", str(fa),
        "--organism", "other",
        "--output_dir", str(sdir),
        "--format", "none",
        "--bsize", "64",
        "--torch_num_threads", "8",
        "--write_procs", "2",
    ]
    t0 = time.time()
    subprocess.run(cmd, check=True, env=env, stdout=subprocess.DEVNULL, stderr=None)
    print(f"[SignalP6 Shard {shard_id:02d}] Finished {len(items)} seqs in {time.time()-t0:.1f}s", flush=True)
    return parse_signalp_txt(pred_txt)


def main():
    t0 = time.time()
    df = pd.read_csv(DATA_DIR / "dataset_splits.csv")
    final_csv = DATA_DIR / "signalp6_results.csv"

    if not (SIGNALP_PKG / "models").is_dir():
        raise FileNotFoundError("Set SIGNALP_PKG to the SignalP 6 package containing models/")
    todo_rows = list(zip(df["seq_id"], df["seq"]))
    n_shards = 12
    shards = [todo_rows[i::n_shards] for i in range(n_shards)]
    pred_dfs = []
    with ThreadPoolExecutor(max_workers=n_shards) as pool:
        futs = [pool.submit(run_shard, sid, sh) for sid, sh in enumerate(shards) if sh]
        for fut in as_completed(futs):
            pred_dfs.append(fut.result())

    sp = pd.concat(pred_dfs, ignore_index=True).drop_duplicates(subset=["seq_id"])
    if set(sp["seq_id"]) != set(df["seq_id"]):
        raise ValueError("SignalP IDs do not match the dataset; check cached shards.")
    sp = df[["seq_id", "seq", "label"]].merge(sp, on="seq_id", how="left")
    sp["sp_type"] = sp["sp_type"].fillna("OTHER")
    sp["sp_prob"] = sp["sp_prob"].fillna(0.0)
    sp["cs_pos"] = sp["cs_pos"].fillna(0).astype(int)
    sp["cs_prob"] = sp["cs_prob"].fillna(0.0)
    sp["has_sp"] = sp["has_sp"].fillna(0).astype(int)

    his1_idx, his1_off, mat_his, near_cs = [], [], [], []
    for seq, cs, has_sp in zip(sp["seq"], sp["cs_pos"], sp["has_sp"]):
        idx, off = locate_his1(seq, cs if has_sp else 0)
        his1_idx.append(idx)
        his1_off.append(off)
        mat_his.append(int(has_sp == 1 and cs < len(seq) and seq[cs] == "H"))
        near_cs.append(int(idx >= 0 and abs(off) <= 2))

    sp["his1_idx"] = his1_idx
    sp["his1_offset"] = his1_off
    sp["mature_first_is_his"] = mat_his
    sp["his_near_cs"] = near_cs

    out_cols = [
        "seq_id", "sp_type", "sp_prob", "cs_pos", "cs_prob",
        "has_sp", "his1_idx", "his1_offset", "mature_first_is_his", "his_near_cs",
    ]
    sp[out_cols].to_csv(final_csv, index=False)
    print(f"Saved SignalP6 results ({len(sp)} rows) in {time.time()-t0:.1f}s -> {final_csv}", flush=True)
    for lbl in (1, 0):
        sub = sp[sp["label"] == lbl]
        print(
            f"  label={lbl}: has_sp={sub.has_sp.mean()*100:.1f}% | "
            f"mature_first_is_his={sub.mature_first_is_his.mean()*100:.1f}% | "
            f"his_near_cs={sub.his_near_cs.mean()*100:.1f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
