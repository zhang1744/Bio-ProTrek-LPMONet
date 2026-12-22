"""Optional split reconstruction (not the frozen test protocol): Parse LPMO_balanced_7838.fasta, run MMseqs2 30% native clustering, and create leak-free homology-grouped splits."""
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

PROJECT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT / "data"
TMP_DIR = PROJECT / "tmp" / "mmseqs_split"
TMP_DIR.mkdir(parents=True, exist_ok=True)

FASTA_PATH = DATA_DIR / "LPMO_balanced_7838.fasta"
MMSEQS_BIN = os.environ.get(
    "LPMO_MMSEQS",
    "mmseqs",
)


def parse_fasta(path: Path) -> pd.DataFrame:
    rows = []
    header, buf = None, []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    rows.append((header, "".join(buf)))
                header, buf = line[1:], []
            else:
                buf.append(line)
        if header is not None:
            rows.append((header, "".join(buf)))

    parsed = []
    for h, seq in rows:
        tokens = h.split()
        seq_id = tokens[0]
        kv = dict(tok.split("=", 1) for tok in tokens[1:] if "=" in tok)
        parsed.append(
            {
                "seq_id": seq_id,
                "label": int(kv["label"]),
                "pair_id": kv["pair"],
                "accession": kv.get("accession", ""),
                "seq": seq,
                "length": len(seq),
            }
        )
    df = pd.DataFrame(parsed)
    assert len(df) == 7838, f"Expected 7838 sequences, got {len(df)}"
    assert df["seq_id"].nunique() == len(df), "Duplicate seq_id found"
    return df


def run_cmd(cmd):
    cmd = [str(c) for c in cmd]
    print("[CMD]", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def run_mmseqs_cluster_native(df: pd.DataFrame, min_seq_id: float = 0.30, cov: float = 0.80) -> dict:
    """Use native MMseqs2 commands (no shell script execution on noexec HDD mount)."""
    work = TMP_DIR / f"native_{int(min_seq_id*100)}"
    tsv = work / "clu.tsv"
    if not tsv.is_file():
        work.mkdir(parents=True, exist_ok=True)

        clean_fa = work / "clean_7838.fasta"
        with open(clean_fa, "w", encoding="utf-8") as fh:
            for sid, seq in zip(df["seq_id"], df["seq"]):
                fh.write(f">{sid}\n{seq}\n")

        seq_db = work / "seqDB"
        pref_db = work / "prefDB"
        aln_db = work / "alnDB"
        clu_db = work / "cluDB"

        run_cmd([MMSEQS_BIN, "createdb", clean_fa, seq_db, "--shuffle", "0", "-v", "1"])
        run_cmd([
            MMSEQS_BIN, "prefilter", seq_db, seq_db, pref_db,
            "-s", "7.5", "--max-seqs", "1000", "-c", str(cov), "--cov-mode", "0",
            "--threads", "32", "-v", "1",
        ])
        run_cmd([
            MMSEQS_BIN, "align", seq_db, seq_db, pref_db, aln_db,
            "--alignment-mode", "3", "--min-seq-id", str(min_seq_id), "-e", "0.001",
            "-c", str(cov), "--cov-mode", "0", "--threads", "32", "-v", "1",
        ])
        run_cmd([
            MMSEQS_BIN, "clust", seq_db, aln_db, clu_db,
            "--cluster-mode", "0", "--threads", "32", "-v", "1",
        ])
        run_cmd([MMSEQS_BIN, "createtsv", seq_db, seq_db, clu_db, tsv, "--threads", "32", "-v", "1"])

    cluster_map = {}
    with open(tsv, "r", encoding="utf-8") as fh:
        for line in fh:
            rep, mem = line.strip().split("\t")
            cluster_map[mem] = rep
    assert len(cluster_map) == len(df), f"Cluster map size {len(cluster_map)} != {len(df)}"
    return cluster_map


def main():
    df = parse_fasta(FASTA_PATH)
    print(f"Loaded {len(df)} sequences: pos={(df.label==1).sum()}, neg={(df.label==0).sum()}", flush=True)

    cluster_30 = run_mmseqs_cluster_native(df, min_seq_id=0.30, cov=0.80)
    df["cluster_30"] = df["seq_id"].map(cluster_30)
    clu_sizes = df["cluster_30"].value_counts()
    print(
        f"MMseqs2 30% identity clusters: {len(clu_sizes)} unique clusters, "
        f"max_cluster_size={clu_sizes.max()}, top5={clu_sizes.head(5).tolist()}",
        flush=True,
    )

    # Group strictly by cluster_30 to guarantee zero >=30% sequence homology leakage across splits
    # (Avoids bipartite giant-component chaining across unrelated families via arbitrary pair_id)
    df["group_id"] = df["cluster_30"]

    # Split 1: Hold out ~15% (1 of 7 stratified group folds) as frozen Independent Test Set
    sgkf_outer = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=42)
    outer_splits = list(sgkf_outer.split(df, df["label"], df["group_id"]))
    best_test_idx = min(
        range(7),
        key=lambda i: abs(len(outer_splits[i][1]) / len(df) - 0.15)
        + 2.0 * abs(df.iloc[outer_splits[i][1]]["label"].mean() - 0.5),
    )
    dev_idx, test_idx = outer_splits[best_test_idx]

    df["split"] = "dev"
    df.loc[test_idx, "split"] = "test"
    df["fold"] = -1

    # Split 2: 5-Fold StratifiedGroupKFold on Dev Set
    dev_df = df.loc[dev_idx].reset_index()
    sgkf_inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    for fold_id, (_, val_pos) in enumerate(sgkf_inner.split(dev_df, dev_df["label"], dev_df["group_id"])):
        orig_indices = dev_df.loc[val_pos, "index"].values
        df.loc[orig_indices, "fold"] = fold_id

    # Verify zero homology leakage across cluster_30
    dev_vals = set(df.loc[df["split"] == "dev", "cluster_30"])
    test_vals = set(df.loc[df["split"] == "test", "cluster_30"])
    assert len(dev_vals & test_vals) == 0, "Homology leakage detected between dev and test!"
    for f1 in range(5):
        v1 = set(df.loc[df["fold"] == f1, "cluster_30"])
        for f2 in range(f1 + 1, 5):
            v2 = set(df.loc[df["fold"] == f2, "cluster_30"])
            assert len(v1 & v2) == 0, f"Homology leakage detected between fold {f1} and {f2}!"

    out_csv = TMP_DIR / "regenerated_splits.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nSaved verified zero-leakage (30% identity) splits to {out_csv}", flush=True)
    print("\nSplit Summary:")
    for name, sub in [("TEST (Independent)", df[df["split"] == "test"])] + [
        (f"DEV Fold {k}", df[df["fold"] == k]) for k in range(5)
    ]:
        print(
            f"  {name:18s}: n={len(sub):4d} ({len(sub)/len(df)*100:5.2f}%) | "
            f"pos={(sub.label==1).sum():4d} ({sub.label.mean()*100:5.1f}%) neg={(sub.label==0).sum():4d} | "
            f"clusters30={sub.cluster_30.nunique():4d} | len_mean={sub.length.mean():.1f}"
        )


if __name__ == "__main__":
    main()
