"""Step 1B (Polite Retry): Parallel-fetch AFDB v6 structures with 429 rate-limit backoff and exact sequence verification."""
import os
import random
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT / "data"
STRUCT_DIR = PROJECT / "structures"
STRUCT_DIR.mkdir(parents=True, exist_ok=True)

UNIPROT_RE = re.compile(r"^([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9]([A-Z][A-Z0-9]{2}[0-9]){1,2})$")
AA3TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}
CLEAN_ENV = {k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}


def pdb_ca_sequence(text: str) -> str:
    residues, chain_id, seen = [], None, set()
    for line in text.splitlines():
        if not line.startswith("ATOM  ") or line[12:16].strip() != "CA":
            continue
        ch = line[21]
        if chain_id is None:
            chain_id = ch
        elif ch != chain_id:
            break
        res_key = (line[22:26], line[26])
        if res_key in seen:
            continue
        seen.add(res_key)
        residues.append(AA3TO1.get(line[17:20].strip(), "X"))
    return "".join(residues)


def fetch_one_afdb(row):
    seq_id, seq, acc_str = row
    out_path = STRUCT_DIR / f"{seq_id}.pdb"
    if out_path.is_file() and out_path.stat().st_size > 1000:
        return seq_id, "cached"

    accs = [a.strip() for a in str(acc_str).split(";") if a.strip()]
    uniprot_accs = [a for a in accs if UNIPROT_RE.match(a)]
    if not uniprot_accs:
        return seq_id, "non_uniprot"

    for acc in uniprot_accs:
        url = f"https://alphafold.ebi.ac.uk/files/AF-{acc}-F1-model_v6.pdb"
        for attempt in range(4):
            try:
                res = subprocess.run(
                    [
                        "curl", "-sS", "-A", "Mozilla/5.0",
                        "--max-time", "18", "-w", "\n__HTTP_CODE__%{http_code}", url
                    ],
                    capture_output=True,
                    text=True,
                    env=CLEAN_ENV,
                )
                if res.returncode != 0:
                    time.sleep(1.5 * (attempt + 1) + random.uniform(0, 0.5))
                    continue
                body, _, code_str = res.stdout.rpartition("\n__HTTP_CODE__")
                code = int(code_str.strip()) if code_str.strip().isdigit() else 0
                if code == 200 and len(body) > 1000:
                    if pdb_ca_sequence(body) == seq:
                        tmp = out_path.with_suffix(".part")
                        tmp.write_text(body, encoding="utf-8")
                        tmp.replace(out_path)
                        return seq_id, "afdb_v6"
                    else:
                        return seq_id, "seq_mismatch"
                elif code == 404:
                    break  # not in AFDB
                elif code in (429, 500, 502, 503, 504):
                    time.sleep(2.5 * (2 ** attempt) + random.uniform(0.2, 1.2))
                else:
                    break
            except Exception:
                time.sleep(1.0)
    return seq_id, "afdb_miss"


def main():
    df = pd.read_csv(DATA_DIR / "dataset_splits.csv")
    need = []
    cached = 0
    for sid, seq, acc_str in zip(df["seq_id"], df["seq"], df["accession"]):
        p = STRUCT_DIR / f"{sid}.pdb"
        if p.is_file() and p.stat().st_size > 1000:
            cached += 1
        elif any(UNIPROT_RE.match(a.strip()) for a in str(acc_str).split(";") if a.strip()):
            need.append((sid, seq, acc_str))

    print(f"AFDB polite fetcher: already_have={cached}, uniprot_todo={len(need)}", flush=True)
    t0 = time.time()
    counts = {}
    done = 0
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(fetch_one_afdb, item) for item in need]
        for fut in as_completed(futs):
            _, st = fut.result()
            counts[st] = counts.get(st, 0) + 1
            done += 1
            if done % 200 == 0 or done == len(need):
                elapsed = time.time() - t0
                rate = done / max(elapsed, 1e-6)
                eta = (len(need) - done) / max(rate, 1e-6)
                print(
                    f"[AFDB-Polite] {done}/{len(need)} ({done/len(need)*100:.1f}%) | "
                    f"hits={counts.get('afdb_v6',0)} | miss={counts.get('afdb_miss',0)} | "
                    f"mismatch={counts.get('seq_mismatch',0)} | {rate:.1f}/s | ETA {eta/60:.1f} min",
                    flush=True,
                )
    print("AFDB polite fetch complete:", counts, flush=True)


if __name__ == "__main__":
    main()
