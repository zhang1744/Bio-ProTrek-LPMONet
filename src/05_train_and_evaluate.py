"""Step 5 (Fast Dual-GPU Optimized): Train & evaluate Bio-ProTrek-LPMONet, M1-M9, A1-A4, external baselines, and interpretability."""
import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import h5py
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVC
from torch.utils.data import DataLoader, Dataset

PROJECT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT / "data"
FEAT_DIR = PROJECT / "features"
RUNS_DIR = PROJECT / "runs"
RES_DIR = PROJECT / "results"
RUNS_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class InMemoryLPMOStore:
    def __init__(self, df: pd.DataFrame):
        t0 = time.time()
        self.seq_ids = df["seq_id"].tolist()
        self.labels = df["label"].values.astype(np.float32)
        self.pair_ids = df["pair_id"].tolist()
        self.lengths = df["length"].values.astype(np.int32)
        self.splits = df["split"].values
        self.folds = df["fold"].values.astype(np.int32)

        N = len(self.seq_ids)
        self.h_seq = [None] * N
        self.h_str = [None] * N
        self.b_res = [None] * N
        self.b_glob = np.zeros((N, 64), dtype=np.float32)
        self.pooled_seq = np.zeros((N, 1024), dtype=np.float32)
        self.pooled_str = np.zeros((N, 1024), dtype=np.float32)

        with h5py.File(FEAT_DIR / "protrek_seq.h5", "r") as hf_seq, \
             h5py.File(FEAT_DIR / "protrek_str.h5", "r") as hf_str, \
             h5py.File(FEAT_DIR / "bio_features.h5", "r") as hf_bio:
            for i, sid in enumerate(self.seq_ids):
                L = int(self.lengths[i])
                self.h_seq[i] = torch.from_numpy(hf_seq[sid]["h_seq"][:])       # fp16 Tensor [L, 1280]
                self.pooled_seq[i] = hf_seq[sid]["pooled_seq"][:]
                self.h_str[i] = torch.from_numpy(hf_str[sid]["h_str"][:])       # fp16 Tensor [L, 640]
                self.pooled_str[i] = hf_str[sid]["pooled_str"][:]
                self.b_res[i] = hf_bio[sid]["b_res"][:]                         # fp32 ndarray [L, 32]
                self.b_glob[i] = hf_bio[sid]["b_glob"][:]                       # fp32 ndarray [64]

        print(f"Loaded all {N} multi-modal samples into RAM in {time.time() - t0:.1f}s", flush=True)


class FastBatchIterator:
    """Zero-fork, length-bucketed in-memory batcher keeping h_seq/h_str in fp16 until GPU autocast."""
    def __init__(self, store, indices, glob_scaled, res_mean, res_std, cfg, bs=64, shuffle=False, seed=42):
        self.store = store
        self.indices = np.array(indices, dtype=np.int64)
        self.glob_scaled = torch.from_numpy(glob_scaled)
        self.res_mean = res_mean
        self.res_std = res_std
        self.use_seq = cfg["use_seq"]
        self.use_str = cfg["use_str"]
        self.use_bio_res = cfg["use_bio_res"]
        self.use_bio_glob = cfg["use_bio_glob"]
        self.bs = bs
        self.shuffle = shuffle
        self.rng = np.random.RandomState(seed)
        self.prior_cols = [0, 8, 6, 20]

        # Precompute normalized b_res tensors once per fold (only ~360MB total, saves huge CPU per epoch!)
        self.b_res_norm = {}
        self.b_prior = {}
        self.mature_mask = {}
        if self.use_bio_res or self.use_seq or self.use_str:
            for idx in self.indices:
                raw = store.b_res[int(idx)]
                self.b_prior[int(idx)] = torch.from_numpy(raw[:, self.prior_cols].copy())
                self.mature_mask[int(idx)] = torch.from_numpy(raw[:, 20].copy())
                if self.use_bio_res:
                    normed = np.clip((raw - res_mean) / res_std, -6.0, 6.0).astype(np.float32)
                    self.b_res_norm[int(idx)] = torch.from_numpy(normed)

    def __iter__(self):
        if self.shuffle:
            # Mega-batch length bucketing: shuffle, group into blocks of 8*bs, sort within block by length, then shuffle batches
            perm = self.rng.permutation(self.indices)
            block = self.bs * 8
            batches = []
            for s in range(0, len(perm), block):
                chunk = perm[s : s + block]
                chunk = chunk[np.argsort(self.store.lengths[chunk])]
                for b in range(0, len(chunk), self.bs):
                    batches.append(chunk[b : b + self.bs])
            self.rng.shuffle(batches)
        else:
            order = self.indices[np.argsort(self.store.lengths[self.indices])]
            batches = [order[b : b + self.bs] for b in range(0, len(order), self.bs)]

        for b_idxs in batches:
            B = len(b_idxs)
            lens = [int(self.store.lengths[i]) for i in b_idxs]
            L_max = max(lens)
            mask = torch.zeros((B, L_max), dtype=torch.bool)
            b_prior = torch.zeros((B, L_max, 4), dtype=torch.float32)
            mature_mask = torch.zeros((B, L_max), dtype=torch.float32)
            h_seq = torch.zeros((B, L_max, 1280), dtype=torch.float16) if self.use_seq else None
            h_str = torch.zeros((B, L_max, 640), dtype=torch.float16) if self.use_str else None
            b_res = torch.zeros((B, L_max, 32), dtype=torch.float32) if self.use_bio_res else None

            for bi, idx in enumerate(b_idxs):
                idx = int(idx)
                L = lens[bi]
                mask[bi, :L] = True
                if self.use_seq or self.use_str or self.use_bio_res:
                    b_prior[bi, :L] = self.b_prior[idx]
                    mature_mask[bi, :L] = self.mature_mask[idx]
                if self.use_seq:
                    h_seq[bi, :L] = self.store.h_seq[idx]
                if self.use_str:
                    h_str[bi, :L] = self.store.h_str[idx]
                if self.use_bio_res:
                    b_res[bi, :L] = self.b_res_norm[idx]

            b_idxs_t = torch.from_numpy(b_idxs.copy())
            yield {
                "idx": b_idxs_t,
                "h_seq": h_seq,
                "h_str": h_str,
                "b_res": b_res,
                "b_glob": self.glob_scaled[b_idxs_t],
                "b_prior": b_prior,
                "mask": mask,
                "mature_mask": mature_mask,
                "label": torch.from_numpy(self.store.labels[b_idxs].copy()),
            }


# =============================================================================
# 2. Bio-ProTrek-LPMONet Architecture
# =============================================================================
class SEChannelBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        self.fc1 = nn.Linear(channels, channels // reduction)
        self.fc2 = nn.Linear(channels // reduction, channels)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mask_f = mask.unsqueeze(-1).to(x.dtype)
        denom = mask_f.sum(dim=1, keepdim=True).clamp(min=1.0)
        pooled = (x * mask_f).sum(dim=1, keepdim=True) / denom
        scale = torch.sigmoid(self.fc2(F.gelu(self.fc1(pooled))))
        return x * scale


class ModalityAdapter(nn.Module):
    def __init__(self, in_dim: int, d_model: int = 256, kernel_size: int = 3, dropout: float = 0.25):
        super().__init__()
        self.proj = nn.Linear(in_dim, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.dw_conv = nn.Conv1d(
            d_model, d_model, kernel_size=kernel_size, padding=kernel_size // 2, groups=d_model
        )
        self.pw_conv = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mf = mask.unsqueeze(-1).to(x.dtype)
        h = self.norm1(self.proj(x)) * mf
        conv_out = self.dw_conv(F.gelu(h).transpose(1, 2)).transpose(1, 2)
        conv_out = self.dropout(self.pw_conv(F.gelu(conv_out)))
        return self.norm2(h + conv_out) * mf


class BioGuidedMultiQueryPooling(nn.Module):
    def __init__(self, d_model: int = 256, num_queries: int = 4, prior_dim: int = 4, use_bio_prior: bool = True, use_glob_cond: bool = True):
        super().__init__()
        self.d_model = d_model
        self.num_queries = num_queries
        self.use_bio_prior = use_bio_prior
        self.use_glob_cond = use_glob_cond
        self.base_queries = nn.Parameter(torch.randn(1, num_queries, d_model) * 0.02)
        if use_glob_cond:
            self.cond_proj = nn.Linear(d_model, num_queries * d_model)
        if use_bio_prior:
            self.prior_proj = nn.Linear(prior_dim, num_queries)
        self.out_proj = nn.Sequential(
            nn.Linear((num_queries + 2) * d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

    def forward(self, z, g_bio, b_prior, mask, mature_mask):
        B, L, D = z.shape
        if self.use_glob_cond and g_bio is not None:
            queries = self.base_queries + self.cond_proj(g_bio).view(B, self.num_queries, D)
        else:
            queries = self.base_queries.expand(B, -1, -1)

        attn_logits = torch.bmm(queries, z.transpose(1, 2)) / math.sqrt(D)
        if self.use_bio_prior and b_prior is not None:
            attn_logits = attn_logits + self.prior_proj(b_prior).transpose(1, 2)

        attn_logits = attn_logits.masked_fill(~mask.unsqueeze(1), -1e4)
        attn_weights = F.softmax(attn_logits.float(), dim=-1).to(z.dtype)
        v_queries = torch.bmm(attn_weights, z).reshape(B, self.num_queries * D)

        valid_mat = (mature_mask * mask.float()).unsqueeze(-1).to(z.dtype)
        denom = valid_mat.sum(dim=1).clamp(min=1.0)
        has_mat = (valid_mat.sum(dim=1) > 0.5).to(z.dtype)
        full_m = mask.unsqueeze(-1).to(z.dtype)
        v_mean_mat = (z * valid_mat).sum(dim=1) / denom
        v_mean_full = (z * full_m).sum(dim=1) / full_m.sum(dim=1).clamp(min=1.0)
        v_mean = has_mat * v_mean_mat + (1.0 - has_mat) * v_mean_full

        v_max = z.masked_fill(~mask.unsqueeze(-1), -1e4).max(dim=1).values
        v_res = self.out_proj(torch.cat([v_queries, v_mean, v_max], dim=-1))
        return v_res, attn_weights, queries


class BioProTrekLPMONet(nn.Module):
    def __init__(
        self,
        use_seq: bool = True,
        use_str: bool = True,
        use_bio_res: bool = True,
        use_bio_glob: bool = True,
        use_cross_gmu: bool = True,
        use_mq_pool: bool = True,
        use_film: bool = True,
        d_model: int = 256,
        n_heads: int = 4,
        num_queries: int = 4,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.use_seq = use_seq
        self.use_str = use_str
        self.use_bio_res = use_bio_res
        self.use_bio_glob = use_bio_glob
        self.use_cross_gmu = use_cross_gmu
        self.use_mq_pool = use_mq_pool
        self.use_film = use_film
        self.d_model = d_model

        self.has_any_res = use_seq or use_str or use_bio_res
        self.n_res_streams = int(use_seq) + int(use_str) + int(use_bio_res)

        if use_seq:
            self.seq_adapter = ModalityAdapter(1280, d_model, kernel_size=3, dropout=dropout)
        if use_str:
            self.str_adapter = ModalityAdapter(640, d_model, kernel_size=5, dropout=dropout)
        if use_bio_res:
            self.bio_res_encoder = nn.Sequential(
                nn.Linear(32, d_model // 2),
                nn.GELU(),
                nn.Linear(d_model // 2, d_model),
                nn.LayerNorm(d_model),
            )
            self.bio_res_se = SEChannelBlock(d_model)

        if use_bio_glob:
            self.bio_glob_fc1 = nn.Linear(64, d_model)
            self.bio_glob_fc2 = nn.Linear(d_model, d_model)
            self.bio_glob_skip = nn.Linear(64, d_model)
            self.bio_glob_norm = nn.LayerNorm(d_model)
            self.bio_glob_drop = nn.Dropout(dropout)

        if self.has_any_res:
            if use_seq and use_str and use_cross_gmu:
                self.seq_cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
                self.str_cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
                self.norm_seq_ca = nn.LayerNorm(d_model)
                self.norm_str_ca = nn.LayerNorm(d_model)

            if self.n_res_streams > 1:
                if use_cross_gmu:
                    self.gmu_gate = nn.Linear(d_model * self.n_res_streams, d_model * self.n_res_streams)
                    self.gmu_norm = nn.LayerNorm(d_model)
                else:
                    self.concat_proj = nn.Sequential(
                        nn.Linear(d_model * self.n_res_streams, d_model),
                        nn.LayerNorm(d_model),
                        nn.GELU(),
                    )

            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=d_model * 2,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.refiner = nn.TransformerEncoder(enc_layer, num_layers=1)

            if use_mq_pool:
                self.pooling = BioGuidedMultiQueryPooling(
                    d_model=d_model,
                    num_queries=num_queries,
                    prior_dim=4,
                    use_bio_prior=use_bio_res,
                    use_glob_cond=use_bio_glob,
                )

        if self.has_any_res and use_bio_glob:
            if use_film:
                self.film_gamma = nn.Linear(d_model, d_model)
                self.film_beta = nn.Linear(d_model, d_model)
                cls_in = d_model * 3
            else:
                cls_in = d_model * 2
        else:
            cls_in = d_model

        self.classifier = nn.Sequential(
            nn.LayerNorm(cls_in),
            nn.Linear(cls_in, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def forward(self, batch):
        mask = batch["mask"]
        key_padding_mask = ~mask

        g_bio = None
        if self.use_bio_glob:
            bg = batch["b_glob"]
            g_bio = self.bio_glob_norm(
                self.bio_glob_fc2(self.bio_glob_drop(F.gelu(self.bio_glob_fc1(bg)))) + self.bio_glob_skip(bg)
            )

        attn_weights = None
        gates = None
        queries = None

        if not self.has_any_res:
            logits = self.classifier(g_bio).squeeze(-1)
            return {"logits": logits, "attn_weights": None, "gates": None, "queries": None}

        e_seq = self.seq_adapter(batch["h_seq"], mask) if self.use_seq else None
        e_str = self.str_adapter(batch["h_str"], mask) if self.use_str else None
        e_bio = self.bio_res_se(self.bio_res_encoder(batch["b_res"]), mask) if self.use_bio_res else None

        if self.use_seq and self.use_str and self.use_cross_gmu:
            ca_s, _ = self.seq_cross_attn(e_seq, e_str, e_str, key_padding_mask=key_padding_mask, need_weights=False)
            e_seq = self.norm_seq_ca(e_seq + ca_s)
            ca_t, _ = self.str_cross_attn(e_str, e_seq, e_seq, key_padding_mask=key_padding_mask, need_weights=False)
            e_str = self.norm_str_ca(e_str + ca_t)

        streams = [s for s in (e_seq, e_str, e_bio) if s is not None]
        if len(streams) == 1:
            z = streams[0]
        elif self.use_cross_gmu:
            cat_s = torch.cat(streams, dim=-1)
            gate_chunks = torch.sigmoid(self.gmu_gate(cat_s)).chunk(len(streams), dim=-1)
            z = self.gmu_norm(sum(g * s for g, s in zip(gate_chunks, streams)))
            gates = gate_chunks
        else:
            z = self.concat_proj(torch.cat(streams, dim=-1))

        z = self.refiner(z, src_key_padding_mask=key_padding_mask)

        if self.use_mq_pool:
            v_res, attn_weights, queries = self.pooling(
                z, g_bio, batch["b_prior"], mask, batch["mature_mask"]
            )
        else:
            mf = mask.unsqueeze(-1).to(z.dtype)
            v_res = (z * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0)

        if self.use_bio_glob:
            if self.use_film:
                gamma = torch.tanh(self.film_gamma(g_bio))
                beta = self.film_beta(g_bio)
                v_mod = (1.0 + gamma) * v_res + beta
                f_final = torch.cat([v_mod, g_bio, v_res * g_bio], dim=-1)
            else:
                f_final = torch.cat([v_res, g_bio], dim=-1)
        else:
            f_final = v_res

        logits = self.classifier(f_final).squeeze(-1)
        return {"logits": logits, "attn_weights": attn_weights, "gates": gates, "queries": queries}


def compute_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5, pair_ids=None):
    preds = (probs >= threshold).astype(int)
    y_int = y_true.astype(int)
    tn, fp, fn, tp = confusion_matrix(y_int, preds, labels=[0, 1]).ravel()
    spec = tn / max(1, tn + fp)
    out = {
        "MCC": float(matthews_corrcoef(y_int, preds)),
        "AUROC": float(roc_auc_score(y_int, probs)),
        "AUPRC": float(average_precision_score(y_int, probs)),
        "F1": float(f1_score(y_int, preds, zero_division=0)),
        "ACC": float(accuracy_score(y_int, preds)),
        "Sensitivity": float(recall_score(y_int, preds, zero_division=0)),
        "Specificity": float(spec),
        "Precision": float(precision_score(y_int, preds, zero_division=0)),
        "Brier": float(brier_score_loss(y_int, probs)),
    }
    if pair_ids is not None:
        by_pair = {}
        for pid, yv, pv in zip(pair_ids, y_int, probs):
            by_pair.setdefault(pid, {})[yv] = pv
        complete = [v for v in by_pair.values() if 0 in v and 1 in v]
        if complete:
            out["PairRankAcc"] = float(np.mean([v[1] > v[0] for v in complete]))
            out["CompletePairs"] = len(complete)
    return out


def compute_loss(out, labels, use_pair_rank=True, label_smoothing=0.05):
    logits = out["logits"].float()
    targets = labels * (1.0 - label_smoothing) + 0.5 * label_smoothing
    loss = F.binary_cross_entropy_with_logits(logits, targets)

    if use_pair_rank:
        pos_l = logits[labels > 0.5]
        neg_l = logits[labels < 0.5]
        if len(pos_l) > 0 and len(neg_l) > 0:
            diff = pos_l[:, None] - neg_l[None, :]
            rank_loss = F.relu(1.0 - diff).mean()
            loss = loss + 0.15 * rank_loss

    if out["queries"] is not None:
        q = F.normalize(out["queries"].float(), dim=-1)
        sim = torch.bmm(q, q.transpose(1, 2))
        eye = torch.eye(sim.shape[1], device=sim.device).unsqueeze(0)
        div_loss = ((sim - eye) ** 2).mean()
        loss = loss + 0.01 * div_loss

    return loss


def fit_fold_scalers(store: InMemoryLPMOStore, train_idx: np.ndarray):
    scaler_glob = RobustScaler()
    scaler_glob.fit(store.b_glob[train_idx])
    glob_scaled = np.clip(scaler_glob.transform(store.b_glob), -6.0, 6.0).astype(np.float32)

    all_res = np.concatenate([store.b_res[i] for i in train_idx], axis=0)
    res_mean = all_res.mean(axis=0).astype(np.float32)
    res_std = all_res.std(axis=0).astype(np.float32)
    res_std = np.where(res_std < 1e-4, 1.0, res_std)
    binary_cols = [0, 1, 2, 3, 4, 5, 16, 17, 18, 20]
    res_mean[binary_cols] = 0.0
    res_std[binary_cols] = 1.0
    return glob_scaled, res_mean, res_std


@torch.no_grad()
def predict_iter(model, batch_iter, device):
    model.eval()
    all_probs, all_labels, all_idxs = [], [], []
    for batch in batch_iter:
        batch_dev = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(batch_dev)
        probs = torch.sigmoid(out["logits"].float()).cpu().numpy()
        all_probs.append(probs)
        all_labels.append(batch["label"].numpy())
        all_idxs.append(batch["idx"].numpy())
    idxs = np.concatenate(all_idxs)
    order = np.argsort(idxs)
    return idxs[order], np.concatenate(all_labels)[order], np.concatenate(all_probs)[order]


def run_experiment(name: str, cfg: dict, store: InMemoryLPMOStore, device: str, epochs: int = 25, bs: int = 64, save_ckpt: bool = False):
    t_exp = time.time()
    print(f"\n{'='*72}\nRunning Experiment: {name} on {device}\n{'='*72}", flush=True)
    test_idx = np.where(store.splits == "test")[0]
    dev_idx = np.where(store.splits == "dev")[0]

    oof_probs = np.zeros(len(store.seq_ids), dtype=np.float32)
    test_probs_folds = []
    fold_metrics = []
    best_states = []

    for fold in range(5):
        t_f = time.time()
        set_seed(42 + fold)
        tr_idx = dev_idx[store.folds[dev_idx] != fold]
        va_idx = dev_idx[store.folds[dev_idx] == fold]

        glob_scaled, res_mean, res_std = fit_fold_scalers(store, tr_idx)

        it_tr = FastBatchIterator(store, tr_idx, glob_scaled, res_mean, res_std, cfg, bs=bs, shuffle=True, seed=42 + fold)
        it_va = FastBatchIterator(store, va_idx, glob_scaled, res_mean, res_std, cfg, bs=bs * 2, shuffle=False)
        it_te = FastBatchIterator(store, test_idx, glob_scaled, res_mean, res_std, cfg, bs=bs * 2, shuffle=False)

        model_kwargs = {k: v for k, v in cfg.items() if k != "use_pair_rank"}
        model = BioProTrekLPMONet(**model_kwargs).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-2)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

        best_score = -1.0
        best_state = None
        patience = 6
        bad_epochs = 0

        for ep in range(1, epochs + 1):
            model.train()
            for batch in it_tr:
                batch_dev = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(batch_dev)
                    loss = compute_loss(out, batch_dev["label"], use_pair_rank=cfg.get("use_pair_rank", True))
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            scheduler.step()

            _, va_y, va_p = predict_iter(model, it_va, device)
            m_va = compute_metrics(va_y, va_p)
            score = m_va["MCC"] + 0.5 * m_va["AUPRC"]
            if score > best_score:
                best_score = score
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= patience:
                    break

        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        va_ids, va_y, va_p = predict_iter(model, it_va, device)
        oof_probs[va_ids] = va_p
        fm = compute_metrics(va_y, va_p)
        fold_metrics.append(fm)

        te_ids, te_y, te_p = predict_iter(model, it_te, device)
        test_probs_folds.append(te_p)

        if save_ckpt:
            torch.save(
                {"state_dict": best_state, "cfg": cfg, "res_mean": res_mean, "res_std": res_std},
                RUNS_DIR / f"{name}_fold{fold}.pt",
            )
            best_states.append((best_state, glob_scaled, res_mean, res_std))

        print(
            f"  [{name}] Fold {fold} ({ep}ep, {time.time()-t_f:.1f}s): Val MCC={fm['MCC']:.4f} | "
            f"AUROC={fm['AUROC']:.4f} | AUPRC={fm['AUPRC']:.4f} | F1={fm['F1']:.4f}",
            flush=True,
        )

    cv_summary = {}
    for k in ["MCC", "AUROC", "AUPRC", "F1", "ACC", "Sensitivity", "Specificity", "Precision", "Brier"]:
        vals = [m[k] for m in fold_metrics]
        cv_summary[f"cv_{k}_mean"] = float(np.mean(vals))
        cv_summary[f"cv_{k}_std"] = float(np.std(vals))

    # Align test_idx order (predict_iter returns sorted by idx)
    test_idx_sorted = np.sort(test_idx)
    test_ens_probs = np.mean(test_probs_folds, axis=0)
    test_pair_ids = [store.pair_ids[i] for i in test_idx_sorted]
    test_m = compute_metrics(store.labels[test_idx_sorted], test_ens_probs, pair_ids=test_pair_ids)

    print(
        f"==> [{name}] ({time.time()-t_exp:.1f}s) 5-Fold CV: MCC={cv_summary['cv_MCC_mean']:.4f}±{cv_summary['cv_MCC_std']:.4f}, "
        f"AUROC={cv_summary['cv_AUROC_mean']:.4f}±{cv_summary['cv_AUROC_std']:.4f}, "
        f"AUPRC={cv_summary['cv_AUPRC_mean']:.4f}±{cv_summary['cv_AUPRC_std']:.4f}",
        flush=True,
    )
    print(
        f"==> [{name}] Indep TEST (n={len(test_idx_sorted)}): MCC={test_m['MCC']:.4f} | AUROC={test_m['AUROC']:.4f} | "
        f"AUPRC={test_m['AUPRC']:.4f} | F1={test_m['F1']:.4f} | ACC={test_m['ACC']:.4f} | "
        f"Sens={test_m['Sensitivity']:.4f} | Spec={test_m['Specificity']:.4f}",
        flush=True,
    )

    result = {"experiment": name, "cfg": cfg, "cv_folds": fold_metrics, "cv_summary": cv_summary, "test_metrics": test_m}
    (RES_DIR / f"result_{name}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    np.savez(
        RES_DIR / f"preds_{name}.npz",
        oof_probs=oof_probs[dev_idx],
        oof_labels=store.labels[dev_idx],
        test_probs=test_ens_probs,
        test_labels=store.labels[test_idx_sorted],
    )
    return result, best_states


def run_external_baselines(store: InMemoryLPMOStore):
    print(f"\n{'='*72}\nRunning External Baselines (LightGBM, RF, LR, SVM-RBF)\n{'='*72}", flush=True)
    dev_idx = np.where(store.splits == "dev")[0]
    test_idx = np.sort(np.where(store.splits == "test")[0])
    test_pair_ids = [store.pair_ids[i] for i in test_idx]

    feature_sets = {
        "BioGlob64": store.b_glob,
        "ProTrekPool_Seq1024": store.pooled_seq,
        "ProTrekPool_Str1024": store.pooled_str,
        "ProTrekPool_Dual_BioGlob": np.concatenate([store.pooled_seq, store.pooled_str, store.b_glob], axis=1),
    }

    models_fn = {
        "LightGBM": lambda seed: lgb.LGBMClassifier(
            n_estimators=500, learning_rate=0.04, num_leaves=31, subsample=0.8,
            colsample_bytree=0.8, random_state=seed, n_jobs=16, verbose=-1
        ),
        "RandomForest": lambda seed: RandomForestClassifier(
            n_estimators=300, max_depth=18, random_state=seed, n_jobs=16
        ),
        "LogisticReg": lambda seed: LogisticRegression(C=1.0, max_iter=1000, random_state=seed),
        "SVM_RBF": lambda seed: SVC(C=2.0, kernel="rbf", probability=True, random_state=seed),
    }

    results = []
    for fname, X in feature_sets.items():
        for mname, mfn in models_fn.items():
            exp_name = f"Baseline_{mname}_{fname}"
            fold_m, test_ps = [], []
            for fold in range(5):
                tr_idx = dev_idx[store.folds[dev_idx] != fold]
                va_idx = dev_idx[store.folds[dev_idx] == fold]
                scaler = RobustScaler()
                X_tr = np.clip(scaler.fit_transform(X[tr_idx]), -6, 6)
                X_va = np.clip(scaler.transform(X[va_idx]), -6, 6)
                X_te = np.clip(scaler.transform(X[test_idx]), -6, 6)

                clf = mfn(42 + fold)
                clf.fit(X_tr, store.labels[tr_idx].astype(int))
                va_p = clf.predict_proba(X_va)[:, 1]
                te_p = clf.predict_proba(X_te)[:, 1]
                fold_m.append(compute_metrics(store.labels[va_idx], va_p))
                test_ps.append(te_p)

            cv_sum = {}
            for k in ["MCC", "AUROC", "AUPRC", "F1", "ACC"]:
                cv_sum[f"cv_{k}_mean"] = float(np.mean([m[k] for m in fold_m]))
                cv_sum[f"cv_{k}_std"] = float(np.std([m[k] for m in fold_m]))
            te_m = compute_metrics(store.labels[test_idx], np.mean(test_ps, axis=0), pair_ids=test_pair_ids)
            print(
                f"  [{exp_name:38s}] CV MCC={cv_sum['cv_MCC_mean']:.4f}±{cv_sum['cv_MCC_std']:.4f} | "
                f"TEST MCC={te_m['MCC']:.4f} AUROC={te_m['AUROC']:.4f} AUPRC={te_m['AUPRC']:.4f}",
                flush=True,
            )
            results.append({"experiment": exp_name, "cv_summary": cv_sum, "test_metrics": te_m})
    (RES_DIR / "external_baselines.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


@torch.no_grad()
def run_interpretability(store: InMemoryLPMOStore, best_states, cfg: dict, device: str):
    print(f"\n{'='*72}\nRunning Biological Interpretability Analysis (M9 on Independent Test Set)\n{'='*72}", flush=True)
    test_idx = np.sort(np.where(store.splits == "test")[0])
    feat_names = json.loads((FEAT_DIR / "bio_feature_names.json").read_text())
    glob_names = feat_names["glob_features"]

    state0, glob_scaled0, res_mean0, res_std0 = best_states[0]
    model_kwargs = {k: v for k, v in cfg.items() if k != "use_pair_rank"}
    model = BioProTrekLPMONet(**model_kwargs).to(device)
    model.load_state_dict({k: v.to(device) for k, v in state0.items()})
    model.eval()

    it_te = FastBatchIterator(store, test_idx, glob_scaled0, res_mean0, res_std0, cfg, bs=64, shuffle=False)

    query_enrich = {q: {"his1": [], "his2": [], "all_his": [], "arom": [], "sheet": [], "pts": [], "sp": []} for q in range(4)}
    gate_regions = {r: {"seq": [], "str": [], "bio": []} for r in ["signal_peptide", "his_brace", "beta_core", "pts_linker", "other_mature"]}

    for batch in it_te:
        batch_dev = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(batch_dev)
        attn = out["attn_weights"].float().cpu().numpy()
        g_seq, g_str, g_bio = [g.float().mean(dim=-1).cpu().numpy() for g in out["gates"]]

        for bi in range(len(batch["idx"])):
            idx = int(batch["idx"][bi])
            if store.labels[idx] < 0.5:
                continue
            L = int(store.lengths[idx])
            br = store.b_res[idx]
            uniform = 1.0 / float(L)

            is_his = br[:, 0] > 0.5
            is_his1 = br[:, 1] > 0.5
            is_his2 = br[:, 2] > 0.5
            is_arom = br[:, 4] > 0.5
            is_sheet = br[:, 17] > 0.5
            is_sp = br[:, 20] < 0.5
            is_pts = br[:, 21] >= 0.40

            for q in range(4):
                w = attn[bi, q, :L]
                if is_his1.any(): query_enrich[q]["his1"].append(float(w[is_his1].mean() / uniform))
                if is_his2.any(): query_enrich[q]["his2"].append(float(w[is_his2].mean() / uniform))
                if is_his.any(): query_enrich[q]["all_his"].append(float(w[is_his].mean() / uniform))
                if is_arom.any(): query_enrich[q]["arom"].append(float(w[is_arom].mean() / uniform))
                if is_sheet.any(): query_enrich[q]["sheet"].append(float(w[is_sheet].mean() / uniform))
                if is_pts.any(): query_enrich[q]["pts"].append(float(w[is_pts].mean() / uniform))
                if is_sp.any(): query_enrich[q]["sp"].append(float(w[is_sp].mean() / uniform))

            gs, gt, gb = g_seq[bi, :L], g_str[bi, :L], g_bio[bi, :L]
            reg_masks = {
                "signal_peptide": is_sp,
                "his_brace": is_his1 | is_his2,
                "beta_core": is_sheet & (~is_sp),
                "pts_linker": is_pts & (~is_sp),
                "other_mature": (~is_sp) & (~(is_his1 | is_his2)) & (~is_sheet) & (~is_pts),
            }
            for rname, rmask in reg_masks.items():
                if rmask.any():
                    gate_regions[rname]["seq"].append(float(gs[rmask].mean()))
                    gate_regions[rname]["str"].append(float(gt[rmask].mean()))
                    gate_regions[rname]["bio"].append(float(gb[rmask].mean()))

    attn_summary = {
        f"Query_{q+1}": {k: round(float(np.mean(v)), 3) if v else 0.0 for k, v in d.items()}
        for q, d in query_enrich.items()
    }
    gate_summary = {
        r: {m: round(float(np.mean(v)), 4) if v else 0.0 for m, v in d.items()}
        for r, d in gate_regions.items()
    }

    _, te_y, base_p = predict_iter(model, it_te, device)
    base_auroc = roc_auc_score(te_y, base_p)
    base_mcc = matthews_corrcoef(te_y.astype(int), (base_p >= 0.5).astype(int))
    perm_imp = []
    rng = np.random.RandomState(42)
    for fi, fname in enumerate(glob_names):
        g_perm = glob_scaled0.copy()
        g_perm[test_idx, fi] = rng.permutation(g_perm[test_idx, fi])
        it_p = FastBatchIterator(store, test_idx, g_perm, res_mean0, res_std0, cfg, bs=128, shuffle=False)
        _, _, pp = predict_iter(model, it_p, device)
        perm_imp.append({
            "feature": fname,
            "delta_AUROC": round(float(base_auroc - roc_auc_score(te_y, pp)), 6),
            "delta_MCC": round(float(base_mcc - matthews_corrcoef(te_y.astype(int), (pp >= 0.5).astype(int))), 6),
        })
    perm_imp.sort(key=lambda x: x["delta_AUROC"], reverse=True)
    interp = {
        "attention_enrichment_fold_over_uniform": attn_summary,
        "gmu_gate_activation_by_region": gate_summary,
        "global_bio_permutation_importance_top20": perm_imp[:20],
    }
    (RES_DIR / "interpretability_M9.json").write_text(json.dumps(interp, indent=2), encoding="utf-8")
    print("\nAttention Enrichment (Fold over Uniform = 1.0):")
    print(json.dumps(attn_summary, indent=2))
    print("\nGMU Gate Activation by Biological Region:")
    print(json.dumps(gate_summary, indent=2))
    print("\nTop-10 Global Bio Features by Permutation delta_AUROC:")
    for row in perm_imp[:10]:
        print(f"  {row['feature']:26s}: dAUROC={row['delta_AUROC']:+.5f} | dMCC={row['delta_MCC']:+.5f}")
    return interp


ALL_EXPERIMENTS = [
    ("M1_ProTrek_Seq", dict(use_seq=True, use_str=False, use_bio_res=False, use_bio_glob=False, use_cross_gmu=True, use_mq_pool=True, use_film=True, use_pair_rank=True)),
    ("M2_ProTrek_Str", dict(use_seq=False, use_str=True, use_bio_res=False, use_bio_glob=False, use_cross_gmu=True, use_mq_pool=True, use_film=True, use_pair_rank=True)),
    ("M3_Bio_Global", dict(use_seq=False, use_str=False, use_bio_res=False, use_bio_glob=True, use_cross_gmu=True, use_mq_pool=True, use_film=True, use_pair_rank=True)),
    ("M4_Bio_Residue", dict(use_seq=False, use_str=False, use_bio_res=True, use_bio_glob=False, use_cross_gmu=True, use_mq_pool=True, use_film=True, use_pair_rank=True)),
    ("M5_ProTrek_Seq_Str", dict(use_seq=True, use_str=True, use_bio_res=False, use_bio_glob=False, use_cross_gmu=True, use_mq_pool=True, use_film=True, use_pair_rank=True)),
    ("M6_Bio_Res_Glob", dict(use_seq=False, use_str=False, use_bio_res=True, use_bio_glob=True, use_cross_gmu=True, use_mq_pool=True, use_film=True, use_pair_rank=True)),
    ("M7_ProTrek_Dual_BioGlob", dict(use_seq=True, use_str=True, use_bio_res=False, use_bio_glob=True, use_cross_gmu=True, use_mq_pool=True, use_film=True, use_pair_rank=True)),
    ("M8_ProTrek_Dual_BioRes", dict(use_seq=True, use_str=True, use_bio_res=True, use_bio_glob=False, use_cross_gmu=True, use_mq_pool=True, use_film=True, use_pair_rank=True)),
    ("M9_Full_BioProTrek_LPMONet", dict(use_seq=True, use_str=True, use_bio_res=True, use_bio_glob=True, use_cross_gmu=True, use_mq_pool=True, use_film=True, use_pair_rank=True)),
    ("A1_wo_CrossAttn_GMU", dict(use_seq=True, use_str=True, use_bio_res=True, use_bio_glob=True, use_cross_gmu=False, use_mq_pool=True, use_film=True, use_pair_rank=True)),
    ("A2_wo_BioPrior_MQPool", dict(use_seq=True, use_str=True, use_bio_res=True, use_bio_glob=True, use_cross_gmu=True, use_mq_pool=False, use_film=True, use_pair_rank=True)),
    ("A3_wo_FiLM_Bilinear", dict(use_seq=True, use_str=True, use_bio_res=True, use_bio_glob=True, use_cross_gmu=True, use_mq_pool=True, use_film=False, use_pair_rank=True)),
    ("A4_wo_PairRankLoss", dict(use_seq=True, use_str=True, use_bio_res=True, use_bio_glob=True, use_cross_gmu=True, use_mq_pool=True, use_film=True, use_pair_rank=False)),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--subset", default="all", help="Comma-separated experiment names or 'all' or 'baselines_only'")
    ap.add_argument("--run_baselines", action="store_true")
    ap.add_argument("--run_interp", action="store_true")
    args = ap.parse_args()

    df = pd.read_csv(DATA_DIR / "dataset_splits.csv")
    store = InMemoryLPMOStore(df)

    if args.subset != "baselines_only":
        selected = ALL_EXPERIMENTS if args.subset == "all" else [
            (n, c) for n, c in ALL_EXPERIMENTS if n in set(args.subset.split(","))
        ]
        for name, cfg in selected:
            is_m9 = name == "M9_Full_BioProTrek_LPMONet"
            _, states = run_experiment(name, cfg, store, args.device, epochs=args.epochs, bs=args.bs, save_ckpt=is_m9)
            if is_m9 and args.run_interp:
                run_interpretability(store, states, cfg, args.device)

    if args.run_baselines or args.subset == "baselines_only":
        run_external_baselines(store)

    # Assemble combined summary table if all result_*.json exist
    rows = []
    for name, _ in ALL_EXPERIMENTS:
        p = RES_DIR / f"result_{name}.json"
        if p.is_file():
            r = json.loads(p.read_text())
            cs, tm = r["cv_summary"], r["test_metrics"]
            rows.append({
                "Experiment": name,
                "CV_MCC": f"{cs['cv_MCC_mean']:.4f}±{cs['cv_MCC_std']:.4f}",
                "CV_AUROC": f"{cs['cv_AUROC_mean']:.4f}±{cs['cv_AUROC_std']:.4f}",
                "CV_AUPRC": f"{cs['cv_AUPRC_mean']:.4f}±{cs['cv_AUPRC_std']:.4f}",
                "Test_MCC": round(tm["MCC"], 4),
                "Test_AUROC": round(tm["AUROC"], 4),
                "Test_AUPRC": round(tm["AUPRC"], 4),
                "Test_F1": round(tm["F1"], 4),
                "Test_ACC": round(tm["ACC"], 4),
                "Test_Sens": round(tm["Sensitivity"], 4),
                "Test_Spec": round(tm["Specificity"], 4),
                "Test_Brier": round(tm["Brier"], 4),
            })
    bp = RES_DIR / "external_baselines.json"
    if bp.is_file():
        for r in json.loads(bp.read_text()):
            cs, tm = r["cv_summary"], r["test_metrics"]
            rows.append({
                "Experiment": r["experiment"],
                "CV_MCC": f"{cs['cv_MCC_mean']:.4f}±{cs['cv_MCC_std']:.4f}",
                "CV_AUROC": f"{cs['cv_AUROC_mean']:.4f}±{cs['cv_AUROC_std']:.4f}",
                "CV_AUPRC": f"{cs['cv_AUPRC_mean']:.4f}±{cs['cv_AUPRC_std']:.4f}",
                "Test_MCC": round(tm["MCC"], 4),
                "Test_AUROC": round(tm["AUROC"], 4),
                "Test_AUPRC": round(tm["AUPRC"], 4),
                "Test_F1": round(tm["F1"], 4),
                "Test_ACC": round(tm["ACC"], 4),
                "Test_Sens": round(tm["Sensitivity"], 4),
                "Test_Spec": round(tm["Specificity"], 4),
                "Test_Brier": round(tm["Brier"], 4),
            })
    if rows:
        sdf = pd.DataFrame(rows)
        sdf.to_csv(RES_DIR / "summary_all_experiments.csv", index=False)
        print("\n=== Updated summary_all_experiments.csv (rows=%d) ===" % len(sdf), flush=True)


if __name__ == "__main__":
    main()
