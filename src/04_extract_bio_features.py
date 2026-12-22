"""Step 4: Extract 32-dim Residue-Level (B_res) and 64-dim Global-Level (b_glob) Biological Representations into HDF5."""
import json
import math
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import freesasa
import h5py
import numpy as np
import pandas as pd
from Bio.SeqUtils.ProtParam import ProteinAnalysis

PROJECT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT / "data"
STRUCT_DIR = PROJECT / "structures"
FEAT_DIR = PROJECT / "features"
FEAT_DIR.mkdir(parents=True, exist_ok=True)

freesasa.setVerbosity(freesasa.nowarnings)

# Physicochemical lookup tables (normalized roughly to [-1, 1] or [0, 1])
AA20 = "ACDEFGHIKLMNPQRSTVWY"
AA_IDX = {a: i for i, a in enumerate(AA20)}
AA3TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}
# Max ASA (Tien et al. 2013 theoretical)
MAX_ASA = {
    "A": 129.0, "R": 274.0, "N": 195.0, "D": 193.0, "C": 167.0,
    "E": 223.0, "Q": 225.0, "G": 104.0, "H": 224.0, "I": 197.0,
    "L": 201.0, "K": 236.0, "M": 224.0, "F": 240.0, "P": 159.0,
    "S": 155.0, "T": 172.0, "W": 285.0, "Y": 263.0, "V": 174.0,
}
KD_HYDRO = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5,
    "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8,
    "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}
CHARGE_PH7 = {a: 0.0 for a in AA20}
CHARGE_PH7.update({"K": 1.0, "R": 1.0, "H": 0.1, "D": -1.0, "E": -1.0})
VOLUME = {
    "A": 88.6, "R": 173.4, "N": 114.1, "D": 111.1, "C": 108.5, "Q": 143.8,
    "E": 138.4, "G": 60.1, "H": 153.2, "I": 166.7, "L": 166.7, "K": 168.6,
    "M": 162.9, "F": 189.9, "P": 112.7, "S": 89.0, "T": 116.1, "W": 227.8,
    "Y": 193.6, "V": 140.0,
}
POLARITY = {
    "A": 0.046, "R": 0.291, "N": 0.134, "D": 0.105, "C": 0.128, "Q": 0.180,
    "E": 0.151, "G": 0.000, "H": 0.230, "I": 0.186, "L": 0.186, "K": 0.219,
    "M": 0.221, "F": 0.290, "P": 0.131, "S": 0.062, "T": 0.108, "W": 0.409,
    "Y": 0.298, "V": 0.140,
}
HB_DONOR = {a: 0.0 for a in AA20}
HB_DONOR.update({"R": 5.0, "K": 3.0, "N": 2.0, "Q": 2.0, "H": 1.0, "S": 1.0, "T": 1.0, "W": 1.0, "Y": 1.0, "C": 1.0})
HB_ACCEPTOR = {a: 0.0 for a in AA20}
HB_ACCEPTOR.update({"D": 4.0, "E": 4.0, "N": 2.0, "Q": 2.0, "H": 1.0, "S": 2.0, "T": 2.0, "Y": 1.0})

RES_FEATURE_NAMES = [
    # Group A: Active site & Histidine brace priors (6)
    "is_his", "is_his1_mature", "is_his2_cand", "is_axial_yf", "is_arom_ywf", "is_cys",
    # Group B: 3D Geometry & Surface Chemistry (10)
    "rel_sasa", "local_planarity", "rbf_his1_6A", "rbf_his1_15A",
    "contact_num_8A", "contact_num_12A", "sin_phi", "cos_phi", "sin_psi", "cos_psi",
    # Group C: Secondary structure, Domain & PTM tracks (8)
    "ss_helix", "ss_sheet", "ss_coil", "sp_prob_res", "mature_mask",
    "pts_win15", "oglyc_propensity", "plddt_norm",
    # Group D: Physicochemical & positional tracks (8)
    "kd_hydro", "charge_ph7", "volume_norm", "polarizability",
    "hb_donor", "hb_acceptor", "rel_pos_full", "rel_pos_mature",
]

GLOB_FEATURE_NAMES = [
    # Group A: Histidine Brace & Active-Site 3D Geometry (16)
    "has_sp", "sp_prob", "cs_prob", "cs_pos_norm", "mature_first_is_his", "his_near_cs",
    "his1_offset_norm", "brace_found", "d_his1_his2_ca", "d_his1_his2_ne2",
    "d_his1_axial_yf", "axial_is_tyr", "triad_planarity", "patch_rsasa_mean",
    "patch_flatness", "patch_arom_frac",
    # Group B: Global Beta-Sandwich Fold & 3D Topology (16)
    "has_struct", "frac_helix", "frac_sheet", "frac_coil", "sheet_to_helix_ratio",
    "rg_norm", "contact_order_norm", "n_cys", "n_disulfide", "cys_even",
    "plddt_mean", "plddt_active", "plddt_gt80_frac", "plddt_lt60_frac",
    "his_count_n100", "patch_charge_mean",
    # Group C: Multi-Modular Linker / PTS / Glycosylation / CBM (12)
    "cterm_pts_frac", "max_pts_win20", "pts_lcr_len_norm", "cterm_disorder_frac",
    "oglyc_site_count_norm", "nglyc_sequon_count_norm", "cterm60_arom_frac",
    "cterm60_cys_count", "cbm_signature_score", "mature_len_norm",
    "nterm_cleavage_his_motif", "his_spatial_cluster_cnt",
    # Group D: Mature-Chain Physicochemical & Composition (20)
    "frac_arom_mat", "frac_basic_mat", "frac_acidic_mat", "frac_polar_mat",
    "frac_hydro_mat", "frac_special_cgp_mat", "pi_norm", "mw_norm",
    "gravy_mat", "instability_norm", "aliphatic_norm", "net_charge_mat_norm",
    "frac_H_mat", "frac_C_mat", "frac_Y_mat", "frac_W_mat",
    "frac_G_mat", "frac_P_mat", "frac_S_mat", "frac_T_mat",
]

assert len(RES_FEATURE_NAMES) == 32
assert len(GLOB_FEATURE_NAMES) == 64


def dihedral(p0, p1, p2, p3):
    b0 = -(p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2
    n1 = np.linalg.norm(b1)
    if n1 < 1e-6:
        return 0.0
    b1 = b1 / n1
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    x = np.dot(v, w)
    y = np.dot(np.cross(b1, v), w)
    return float(math.atan2(y, x))


def parse_pdb_coords(pdb_path: Path, seq: str):
    """Fast backbone/sidechain coordinate & pLDDT parser aligned to seq length L."""
    L = len(seq)
    N = np.full((L, 3), np.nan, dtype=np.float32)
    CA = np.full((L, 3), np.nan, dtype=np.float32)
    C = np.full((L, 3), np.nan, dtype=np.float32)
    CB = np.full((L, 3), np.nan, dtype=np.float32)
    SG = np.full((L, 3), np.nan, dtype=np.float32)
    NE2 = np.full((L, 3), np.nan, dtype=np.float32)
    OH = np.full((L, 3), np.nan, dtype=np.float32)
    plddt = np.zeros(L, dtype=np.float32)

    if not pdb_path.is_file():
        return None

    res_order = {}
    chain0 = None
    idx_counter = -1
    with open(pdb_path, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if not line.startswith("ATOM  "):
                continue
            ch = line[21]
            if chain0 is None:
                chain0 = ch
            elif ch != chain0:
                break
            rkey = (line[22:26], line[26])
            if rkey not in res_order:
                idx_counter += 1
                if idx_counter >= L:
                    break
                res_order[rkey] = idx_counter
            ridx = res_order[rkey]
            atom = line[12:16].strip()
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
            if atom == "CA":
                CA[ridx] = (x, y, z)
                b = float(line[60:66])
                # ESMFold stores pLDDT in [0,1] or [0,100]; normalize to [0,100]
                plddt[ridx] = b * 100.0 if b <= 1.0 else b
            elif atom == "N":
                N[ridx] = (x, y, z)
            elif atom == "C":
                C[ridx] = (x, y, z)
            elif atom == "CB":
                CB[ridx] = (x, y, z)
            elif atom == "SG":
                SG[ridx] = (x, y, z)
            elif atom == "NE2":
                NE2[ridx] = (x, y, z)
            elif atom in ("OH", "CZ"):
                if np.isnan(OH[ridx, 0]) or atom == "OH":
                    OH[ridx] = (x, y, z)

    if idx_counter + 1 != L or np.isnan(CA).any():
        return None
    # Use CA fallback where CB is missing (Glycine)
    missing_cb = np.isnan(CB[:, 0])
    CB[missing_cb] = CA[missing_cb]
    return {"N": N, "CA": CA, "C": C, "CB": CB, "SG": SG, "NE2": NE2, "OH": OH, "plddt": plddt}


def compute_freesasa_rsasa(pdb_path: Path, seq: str) -> np.ndarray:
    L = len(seq)
    rsasa = np.full(L, 0.35, dtype=np.float32)
    try:
        struct = freesasa.Structure(str(pdb_path))
        res = freesasa.calc(struct)
        areas = res.residueAreas()
        if areas:
            chain_key = next(iter(areas.keys()))
            chain_dict = areas[chain_key]
            vals = list(chain_dict.values())
            if len(vals) == L:
                for i, v in enumerate(vals):
                    rsasa[i] = min(1.5, max(0.0, v.total / MAX_ASA.get(seq[i], 180.0)))
    except Exception:
        pass
    return rsasa


def assign_ss_from_dihedrals(phi: np.ndarray, psi: np.ndarray, ca_dist: np.ndarray):
    """Fast, accurate 3-state secondary structure (Helix/Sheet/Coil) from Ramachandran + CA geometry."""
    L = len(phi)
    ss_h = np.zeros(L, dtype=np.float32)
    ss_e = np.zeros(L, dtype=np.float32)
    ss_c = np.ones(L, dtype=np.float32)

    phi_deg = np.degrees(phi)
    psi_deg = np.degrees(psi)

    # Alpha-helix core region: phi in [-100, -30], psi in [-75, -10]
    raw_h = (phi_deg >= -110) & (phi_deg <= -25) & (psi_deg >= -80) & (psi_deg <= -5)
    # Beta-sheet extended region: phi in [-180, -70], psi in [85, 180] or [-180, -150]
    raw_e = (phi_deg >= -180) & (phi_deg <= -65) & ((psi_deg >= 80) | (psi_deg <= -150))

    # Confirm helices with i..i+3 CA distance ~5.1A (<6.2A) and sheets with extended i..i+2 > 5.8A
    for i in range(L):
        if raw_h[i]:
            d3 = ca_dist[i, min(L - 1, i + 3)] if i + 3 < L else 5.5
            if d3 < 6.4:
                ss_h[i] = 1.0
                ss_c[i] = 0.0
        elif raw_e[i]:
            d2 = ca_dist[i, min(L - 1, i + 2)] if i + 2 < L else 6.5
            if d2 > 5.6:
                ss_e[i] = 1.0
                ss_c[i] = 0.0

    # Smooth isolated single-residue spikes
    for i in range(1, L - 1):
        if ss_h[i] == 1.0 and ss_h[i - 1] == 0.0 and ss_h[i + 1] == 0.0:
            ss_h[i] = 0.0
            ss_c[i] = 1.0
        if ss_e[i] == 1.0 and ss_e[i - 1] == 0.0 and ss_e[i + 1] == 0.0:
            ss_e[i] = 0.0
            ss_c[i] = 1.0
    return ss_h, ss_e, ss_c


def extract_one_protein(args):
    sid, seq, sp_row = args
    L = len(seq)
    pdb_path = STRUCT_DIR / f"{sid}.pdb"

    has_sp = int(sp_row["has_sp"])
    sp_prob = float(sp_row["sp_prob"])
    cs_pos = int(sp_row["cs_pos"]) if has_sp else 0
    cs_prob = float(sp_row["cs_prob"])
    his1_idx = int(sp_row["his1_idx"])
    his1_off = int(sp_row["his1_offset"])
    mature_first_is_his = int(sp_row["mature_first_is_his"])
    his_near_cs = int(sp_row["his_near_cs"])

    # Mature chain start
    mat_start = min(cs_pos, L - 20) if has_sp and cs_pos > 0 else 0
    mature_seq = seq[mat_start:]
    L_mat = max(1, len(mature_seq))

    # Residue matrix [L, 32]
    B_res = np.zeros((L, 32), dtype=np.float32)

    # Sequence-derived residue tracks
    is_his = np.array([1.0 if a == "H" else 0.0 for a in seq], dtype=np.float32)
    is_yf = np.array([1.0 if a in ("Y", "F") else 0.0 for a in seq], dtype=np.float32)
    is_arom = np.array([1.0 if a in ("Y", "W", "F") else 0.0 for a in seq], dtype=np.float32)
    is_cys = np.array([1.0 if a == "C" else 0.0 for a in seq], dtype=np.float32)
    is_pts = np.array([1.0 if a in ("P", "T", "S") else 0.0 for a in seq], dtype=np.float32)
    is_st = np.array([1.0 if a in ("S", "T") else 0.0 for a in seq], dtype=np.float32)

    is_his1 = np.zeros(L, dtype=np.float32)
    if 0 <= his1_idx < L:
        is_his1[his1_idx] = 1.0

    # Sliding window PTS density (w=15) and O-glyc mucin-type propensity (S/T enriched in P/S/T neighborhood)
    kernel15 = np.ones(15, dtype=np.float32) / 15.0
    pts_win15 = np.convolve(is_pts, kernel15, mode="same")
    oglyc_prop = is_st * pts_win15

    # Signal peptide probability track & mature mask
    sp_prob_res = np.zeros(L, dtype=np.float32)
    mature_mask = np.ones(L, dtype=np.float32)
    if has_sp and mat_start > 0:
        sp_prob_res[:mat_start] = sp_prob
        mature_mask[:mat_start] = 0.0

    # Physicochemical residue tracks
    kd = np.array([KD_HYDRO[a] / 4.5 for a in seq], dtype=np.float32)
    chg = np.array([CHARGE_PH7[a] for a in seq], dtype=np.float32)
    vol = np.array([(VOLUME[a] - 60.0) / 170.0 for a in seq], dtype=np.float32)
    pol = np.array([POLARITY[a] / 0.41 for a in seq], dtype=np.float32)
    hbd = np.array([HB_DONOR[a] / 5.0 for a in seq], dtype=np.float32)
    hba = np.array([HB_ACCEPTOR[a] / 4.0 for a in seq], dtype=np.float32)
    rel_pos_full = np.linspace(0.0, 1.0, L, dtype=np.float32)
    rel_pos_mat = np.clip((np.arange(L, dtype=np.float32) - mat_start) / float(L_mat), 0.0, 1.0)

    # 3D structure-derived features
    coords = parse_pdb_coords(pdb_path, seq)
    has_struct = 1.0 if coords is not None else 0.0

    is_his2_cand = np.zeros(L, dtype=np.float32)
    rel_sasa = np.full(L, 0.35, dtype=np.float32)
    local_planarity = np.zeros(L, dtype=np.float32)
    rbf_6 = np.zeros(L, dtype=np.float32)
    rbf_15 = np.zeros(L, dtype=np.float32)
    cnum_8 = np.zeros(L, dtype=np.float32)
    cnum_12 = np.zeros(L, dtype=np.float32)
    phi = np.zeros(L, dtype=np.float32)
    psi = np.zeros(L, dtype=np.float32)
    ss_h = np.zeros(L, dtype=np.float32)
    ss_e = np.zeros(L, dtype=np.float32)
    ss_c = np.ones(L, dtype=np.float32)
    plddt_norm = np.full(L, 0.7, dtype=np.float32)

    # Global 3D defaults
    brace_found = 0.0
    d_h1_h2_ca = 20.0
    d_h1_h2_ne2 = 20.0
    d_h1_axial = 20.0
    axial_is_tyr = 0.0
    triad_planarity = 0.0
    patch_rsasa_mean = 0.35
    patch_flatness = 0.0
    patch_arom_frac = 0.0
    patch_charge_mean = 0.0
    rg_norm = 0.0
    contact_order_norm = 0.0
    n_disulfide = 0.0
    plddt_mean = 0.7
    plddt_active = 0.7
    plddt_gt80 = 0.0
    plddt_lt60 = 0.0
    cterm_disorder = 0.0
    his_spatial_cluster_cnt = 0.0

    if coords is not None:
        CA = coords["CA"]
        CB = coords["CB"]
        N_at = coords["N"]
        C_at = coords["C"]
        SG = coords["SG"]
        NE2 = coords["NE2"]
        OH = coords["OH"]
        plddt = coords["plddt"]
        plddt_norm = np.clip(plddt / 100.0, 0.0, 1.0)

        # Pairwise CA distance matrix [L, L]
        diff = CA[:, None, :] - CA[None, :, :]
        ca_dist = np.sqrt(np.sum(diff * diff, axis=-1) + 1e-8)

        # Contact numbers
        cnum_8 = (ca_dist < 8.0).sum(axis=1).astype(np.float32) / 15.0
        cnum_12 = (ca_dist < 12.0).sum(axis=1).astype(np.float32) / 35.0

        # Backbone dihedrals
        for i in range(L):
            if i > 0:
                phi[i] = dihedral(C_at[i - 1], N_at[i], CA[i], C_at[i])
            if i < L - 1:
                psi[i] = dihedral(N_at[i], CA[i], C_at[i], N_at[i + 1])

        ss_h, ss_e, ss_c = assign_ss_from_dihedrals(phi, psi, ca_dist)
        rel_sasa = compute_freesasa_rsasa(pdb_path, seq)

        # Local surface planarity via PCA smallest-eigenvalue ratio in 10A CA neighborhood
        for i in range(L):
            nbrs = np.where(ca_dist[i] < 10.0)[0]
            if len(nbrs) >= 5:
                pts = CA[nbrs] - CA[nbrs].mean(axis=0, keepdims=True)
                cov = (pts.T @ pts) / len(nbrs)
                eigvals = np.linalg.eigvalsh(cov)
                eigvals = np.maximum(eigvals, 1e-6)
                # Higher planarity when smallest eigenvalue is small relative to largest
                local_planarity[i] = float(1.0 - (eigvals[0] / (eigvals[2] + 1e-6)))

        # Anchor residue for active-site distance (His1 if found, else mature N-terminus mat_start)
        anchor = his1_idx if 0 <= his1_idx < L else mat_start
        d_anchor = ca_dist[anchor]
        rbf_6 = np.exp(-d_anchor / 6.0).astype(np.float32)
        rbf_15 = np.exp(-d_anchor / 15.0).astype(np.float32)

        # Histidine Brace 3D Geometry: locate second His spatially near His1 (seq separation >= 15)
        his_indices = [i for i, a in enumerate(seq) if a == "H" and i >= mat_start and abs(i - anchor) >= 15]
        if 0 <= his1_idx < L and his_indices:
            his_dists = [(ca_dist[his1_idx, j], j) for j in his_indices]
            his_dists.sort()
            d_h1_h2_ca, best_h2 = his_dists[0]
            his_spatial_cluster_cnt = float(sum(1 for d, _ in his_dists if d < 10.0))

            # Sidechain NE2-N1/NE2 distance
            p_h1 = NE2[his1_idx] if not np.isnan(NE2[his1_idx, 0]) else CA[his1_idx]
            p_h2 = NE2[best_h2] if not np.isnan(NE2[best_h2, 0]) else CA[best_h2]
            d_h1_h2_ne2 = float(np.linalg.norm(p_h1 - p_h2))

            if d_h1_h2_ca < 10.5:
                brace_found = 1.0
                is_his2_cand[best_h2] = 1.0

            # Axial Tyr/Phe near copper center midpoint
            cu_est = 0.5 * (p_h1 + p_h2)
            yf_indices = [i for i, a in enumerate(seq) if a in ("Y", "F") and i >= mat_start and i != his1_idx and i != best_h2]
            if yf_indices:
                best_yf_d, best_yf_idx = 99.0, -1
                for j in yf_indices:
                    pj = OH[j] if not np.isnan(OH[j, 0]) else CB[j]
                    dj = float(np.linalg.norm(cu_est - pj))
                    if dj < best_yf_d:
                        best_yf_d, best_yf_idx = dj, j
                d_h1_axial = min(20.0, best_yf_d)
                if best_yf_idx >= 0 and d_h1_axial < 8.0:
                    axial_is_tyr = 1.0 if seq[best_yf_idx] == "Y" else 0.0
                    # Triad geometry quality: angle between N1-Cu, NE2(H1)-Cu, NE2(H2)-Cu
                    v1 = N_at[his1_idx] - cu_est
                    v2 = p_h1 - cu_est
                    v3 = p_h2 - cu_est
                    cross = np.cross(v1, v2)
                    cn = np.linalg.norm(cross) * np.linalg.norm(v3) + 1e-6
                    # Planarity = 1 - |cos(angle with normal)| -> 1.0 means coplanar T-shape
                    triad_planarity = float(1.0 - abs(np.dot(cross, v3) / cn))

        # Active-site 10A surface patch around anchor
        patch_idx = np.where((d_anchor < 10.0) & (np.arange(L) >= mat_start))[0]
        if len(patch_idx) > 0:
            patch_rsasa_mean = float(rel_sasa[patch_idx].mean())
            patch_flatness = float(local_planarity[patch_idx].mean())
            patch_arom_frac = float(is_arom[patch_idx].mean())
            patch_charge_mean = float(chg[patch_idx].mean())
            plddt_active = float(plddt_norm[patch_idx].mean())

        # Mature-chain global fold geometry
        ca_mat = CA[mat_start:]
        com = ca_mat.mean(axis=0, keepdims=True)
        rg = float(np.sqrt(np.mean(np.sum((ca_mat - com) ** 2, axis=1))))
        rg_norm = rg / (2.5 * (L_mat ** 0.4) + 1e-6)

        # Relative Contact Order on mature chain (CA < 8A, |i-j| >= 6)
        mat_dist = ca_dist[mat_start:, mat_start:]
        ii, jj = np.where((mat_dist < 8.0) & (np.abs(np.arange(L_mat)[:, None] - np.arange(L_mat)[None, :]) >= 6))
        if len(ii) > 0:
            contact_order_norm = float(np.mean(np.abs(ii - jj)) / float(L_mat))

        # Disulfide bonds (Cys SG-SG < 3.0A or CB-CB < 4.8A)
        cys_idx = [i for i, a in enumerate(seq) if a == "C" and i >= mat_start]
        paired = set()
        disulf = 0
        for a_i in range(len(cys_idx)):
            ia = cys_idx[a_i]
            if ia in paired:
                continue
            for b_i in range(a_i + 1, len(cys_idx)):
                ib = cys_idx[b_i]
                if ib in paired:
                    continue
                if not np.isnan(SG[ia, 0]) and not np.isnan(SG[ib, 0]):
                    d_ss = float(np.linalg.norm(SG[ia] - SG[ib]))
                    is_bond = d_ss < 3.0
                else:
                    d_ss = float(np.linalg.norm(CB[ia] - CB[ib]))
                    is_bond = d_ss < 4.8
                if is_bond:
                    disulf += 1
                    paired.add(ia)
                    paired.add(ib)
                    break
        n_disulfide = float(disulf)

        plddt_mean = float(plddt_norm[mat_start:].mean())
        plddt_gt80 = float((plddt[mat_start:] > 80.0).mean())
        plddt_lt60 = float((plddt[mat_start:] < 60.0).mean())
        cterm_disorder = float((plddt[L // 2 :] < 60.0).mean())

    # Assemble B_res [L, 32]
    B_res[:, 0] = is_his
    B_res[:, 1] = is_his1
    B_res[:, 2] = is_his2_cand
    B_res[:, 3] = is_yf
    B_res[:, 4] = is_arom
    B_res[:, 5] = is_cys
    B_res[:, 6] = rel_sasa
    B_res[:, 7] = local_planarity
    B_res[:, 8] = rbf_6
    B_res[:, 9] = rbf_15
    B_res[:, 10] = cnum_8
    B_res[:, 11] = cnum_12
    B_res[:, 12] = np.sin(phi)
    B_res[:, 13] = np.cos(phi)
    B_res[:, 14] = np.sin(psi)
    B_res[:, 15] = np.cos(psi)
    B_res[:, 16] = ss_h
    B_res[:, 17] = ss_e
    B_res[:, 18] = ss_c
    B_res[:, 19] = sp_prob_res
    B_res[:, 20] = mature_mask
    B_res[:, 21] = pts_win15
    B_res[:, 22] = oglyc_prop
    B_res[:, 23] = plddt_norm
    B_res[:, 24] = kd
    B_res[:, 25] = chg
    B_res[:, 26] = vol
    B_res[:, 27] = pol
    B_res[:, 28] = hbd
    B_res[:, 29] = hba
    B_res[:, 30] = rel_pos_full
    B_res[:, 31] = rel_pos_mat

    # Global biological features [64]
    frac_h = float(ss_h[mat_start:].mean())
    frac_e = float(ss_e[mat_start:].mean())
    frac_c = float(ss_c[mat_start:].mean())
    sheet_to_helix = float(min(10.0, frac_e / (frac_h + 0.05)))

    n_cys_mat = float(mature_seq.count("C"))
    cys_even = 1.0 if (int(n_cys_mat) > 0 and int(n_cys_mat) % 2 == 0) else 0.0
    his_n100 = float(seq[:100].count("H"))

    # Linker / PTS / Glycosylation / CBM
    cterm_half = seq[L // 2 :]
    cterm_pts = float((cterm_half.count("P") + cterm_half.count("T") + cterm_half.count("S")) / max(1, len(cterm_half)))
    kernel20 = np.ones(20, dtype=np.float32) / 20.0
    pts_w20 = np.convolve(is_pts, kernel20, mode="valid") if L >= 20 else is_pts
    max_pts_w20 = float(pts_w20.max()) if len(pts_w20) else 0.0
    # Longest run with pts_win15 >= 0.45
    pts_lcr = float((pts_win15 >= 0.45).sum()) / float(L)
    oglyc_cnt = float((oglyc_prop >= 0.35).sum()) / float(L)
    nglyc_cnt = float(len(re.findall(r"N[^P][ST]", mature_seq))) / float(L_mat) * 100.0
    cterm60 = seq[-60:]
    cterm60_arom = float((cterm60.count("Y") + cterm60.count("W") + cterm60.count("F")) / max(1, len(cterm60)))
    cterm60_cys = float(cterm60.count("C"))
    cbm_sig = float(cterm60_arom * min(4.0, cterm60_cys) * (1.0 + max_pts_w20))
    nterm_cleav_motif = 1.0 if re.search(r"[AVSTG]H[GASYF]", seq[12:45]) else 0.0

    # Mature-chain physicochemical & composition
    pa = ProteinAnalysis(mature_seq)
    pi_val = pa.isoelectric_point() / 14.0
    mw_val = pa.molecular_weight() / 100000.0
    gravy_val = pa.gravy()
    try:
        instab_val = pa.instability_index() / 100.0
    except Exception:
        instab_val = 0.4
    aliph_val = (
        100.0 * (mature_seq.count("A") + 2.9 * mature_seq.count("V") + 3.9 * (mature_seq.count("I") + mature_seq.count("L"))) / L_mat
    ) / 100.0
    net_chg_mat = float(chg[mat_start:].mean())

    def mfrac(chars):
        return float(sum(mature_seq.count(c) for c in chars)) / float(L_mat)

    b_glob = np.array(
        [
            # Group A (16)
            float(has_sp), sp_prob, cs_prob, float(cs_pos) / float(L),
            float(mature_first_is_his), float(his_near_cs),
            min(1.0, abs(his1_off) / 10.0), brace_found,
            min(20.0, d_h1_h2_ca) / 20.0, min(20.0, d_h1_h2_ne2) / 20.0,
            min(20.0, d_h1_axial) / 20.0, axial_is_tyr, triad_planarity,
            patch_rsasa_mean, patch_flatness, patch_arom_frac,
            # Group B (16)
            has_struct, frac_h, frac_e, frac_c, sheet_to_helix / 10.0,
            rg_norm, contact_order_norm, n_cys_mat / 20.0, n_disulfide / 10.0, cys_even,
            plddt_mean, plddt_active, plddt_gt80, plddt_lt60,
            his_n100 / 10.0, patch_charge_mean,
            # Group C (12)
            cterm_pts, max_pts_w20, pts_lcr, cterm_disorder,
            oglyc_cnt, nglyc_cnt, cterm60_arom, cterm60_cys / 10.0,
            cbm_sig, float(L_mat) / 800.0, nterm_cleav_motif, his_spatial_cluster_cnt / 5.0,
            # Group D (20)
            mfrac("FWY"), mfrac("KRH"), mfrac("DE"), mfrac("STNQ"),
            mfrac("AVILM"), mfrac("CGP"), pi_val, mw_val,
            gravy_val, instab_val, aliph_val, net_chg_mat,
            mfrac("H"), mfrac("C"), mfrac("Y"), mfrac("W"),
            mfrac("G"), mfrac("P"), mfrac("S"), mfrac("T"),
        ],
        dtype=np.float32,
    )

    B_res = np.nan_to_num(B_res, nan=0.0, posinf=0.0, neginf=0.0)
    b_glob = np.nan_to_num(b_glob, nan=0.0, posinf=0.0, neginf=0.0)
    assert B_res.shape == (L, 32) and b_glob.shape == (64,)
    return sid, B_res, b_glob


def main():
    t0 = time.time()
    df = pd.read_csv(DATA_DIR / "dataset_splits.csv")
    sp_df = pd.read_csv(DATA_DIR / "signalp6_results.csv").set_index("seq_id")

    tasks = []
    for sid, seq in zip(df["seq_id"], df["seq"]):
        sp_row = sp_df.loc[sid].to_dict()
        tasks.append((sid, seq, sp_row))

    workers = int(os.environ.get("BIO_WORKERS", "32"))
    print(f"Extracting 32-dim residue + 64-dim global biological features for {len(tasks)} proteins ({workers} CPUs)...", flush=True)

    out_h5 = FEAT_DIR / "bio_features.h5"
    meta_json = FEAT_DIR / "bio_feature_names.json"
    meta_json.write_text(
        json.dumps({"res_features": RES_FEATURE_NAMES, "glob_features": GLOB_FEATURE_NAMES}, indent=2),
        encoding="utf-8",
    )

    done = 0
    glob_rows = []
    with h5py.File(out_h5, "w") as hf:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(extract_one_protein, t) for t in tasks]
            for fut in as_completed(futs):
                sid, b_res, b_glob = fut.result()
                grp = hf.create_group(sid)
                grp.create_dataset("b_res", data=b_res, dtype=np.float32)
                grp.create_dataset("b_glob", data=b_glob, dtype=np.float32)
                glob_rows.append((sid, b_glob))
                done += 1
                if done % 1000 == 0 or done == len(tasks):
                    print(f"[BioFeat] {done}/{len(tasks)} ({done/len(tasks)*100:.1f}%) | elapsed={time.time()-t0:.1f}s", flush=True)

    # Also save global biological features as flat CSV for fast tabular baselines & SHAP/importance analysis
    glob_dict = {sid: vec for sid, vec in glob_rows}
    mat = np.stack([glob_dict[sid] for sid in df["seq_id"]], axis=0)
    gdf = pd.DataFrame(mat, columns=GLOB_FEATURE_NAMES)
    gdf.insert(0, "seq_id", df["seq_id"].values)
    gdf.to_csv(FEAT_DIR / "bio_global_64.csv", index=False)

    # Print key diagnostic differences between Pos and Neg
    gdf["label"] = df["label"].values
    print("\nBiological Feature Sanity Check (Pos vs Neg mean):")
    for col in ["has_sp", "mature_first_is_his", "brace_found", "d_his1_his2_ca", "frac_sheet", "sheet_to_helix_ratio", "patch_flatness", "cterm_pts_frac", "has_struct"]:
        m1 = gdf.loc[gdf["label"] == 1, col].mean()
        m0 = gdf.loc[gdf["label"] == 0, col].mean()
        print(f"  {col:22s}: LPMO={m1:.4f} vs Non-LPMO={m0:.4f}")
    print(f"Finished biological feature extraction in {time.time()-t0:.1f}s -> {out_h5}", flush=True)


if __name__ == "__main__":
    main()
