from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from typing import Any
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
)
import torch
import torch.nn as nn

ORDINAL_LABELS: list[str] = [
    "Supportive",
    "Indicator",
    "Ideation",
    "Behavior",
    "Attempt",
]

FIRST_PERSON_WORDS = {"i", "me", "my", "myself", "im", "ive", "id"}
SECOND_PERSON_WORDS = {"you", "your", "yours", "yourself", "youre", "youve", "youd"}
CLINICAL_CAP_WORDS = {
    "depression",
    "depressed",
    "pain",
    "tired",
    "exhaustion",
    "fatigue",
    "asthenia",
    "anxiety",
    "suicidal",
    "suicide",
    "hyperactive",
    "irritable",
    "illness",
    "stress",
    "fear",
    "anger",
    "mood",
    "dysfunction",
    "ache",
    "overdose",
}
ATTEMPT_KW_RE = re.compile(
    r"\b(attempt|attempted|attempts|overdose|overdosed|od|hospital|hospitalized|er|psych ward|icu|stomach pumped|survived|last night|goodbye|suicide note|hang myself|slit|cut my|jumped|jump off|pulled the trigger)\b",
    re.IGNORECASE,
)
CAP_MID_RE = re.compile(r"(?<=[a-z]\s)[A-Z][a-z]+")
WORD_RE = re.compile(r"[A-Za-z']+")


def extract_chunk_features(df: pd.DataFrame) -> np.ndarray:
    ordered = df.sort_values("row_id").reset_index(drop=True)
    texts = ordered["text"].fillna("").astype(str).tolist()
    feats = np.zeros((len(texts), 5), dtype=np.float32)

    for idx, txt in enumerate(texts):
        words = WORD_RE.findall(txt)
        n_w = max(len(words), 1)
        lower_words = [w.lower().replace("'", "") for w in words]

        fp_count = sum(1 for w in lower_words if w in FIRST_PERSON_WORDS)
        sp_count = sum(1 for w in lower_words if w in SECOND_PERSON_WORDS)

        mid_caps = {m.group(0).lower() for m in CAP_MID_RE.finditer(txt)}
        clin_hits = len(mid_caps & CLINICAL_CAP_WORDS) + (1 if len(mid_caps) >= 2 else 0)
        att_hits = len(ATTEMPT_KW_RE.findall(txt))

        feats[idx, 0] = fp_count / n_w
        feats[idx, 1] = sp_count / n_w
        feats[idx, 2] = float(np.log1p(len(words)))
        feats[idx, 3] = float(np.log1p(clin_hits))
        feats[idx, 4] = float(np.log1p(att_hits))

    return feats


class AttentionMILOrdinal(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        hidden_dim: int = 64,
        dropout: float = 0.3,
        num_classes: int = 5,
        pooling: str = "attn_max",
        use_bag_stats: bool = False,
        bag_stats_dim: int = 2,
        chunk_feat_dim: int = 0,
    ) -> None:
        super().__init__()
        if pooling not in {"attn", "attn_max"}:
            raise ValueError(f"Unsupported pooling: {pooling}")
        self.pooling = pooling
        self.use_bag_stats = use_bag_stats
        self.bag_stats_dim = bag_stats_dim if use_bag_stats else 0
        self.chunk_feat_dim = chunk_feat_dim

        in_dim = embed_dim + chunk_feat_dim
        self.proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
        )
        self.attn_v = nn.Linear(hidden_dim, hidden_dim // 2)
        self.attn_u = nn.Linear(hidden_dim, hidden_dim // 2)
        self.attn_w = nn.Linear(hidden_dim // 2, 1, bias=False)

        base_dim = hidden_dim * 2 if pooling == "attn_max" else hidden_dim
        classifier_in_dim = base_dim + self.bag_stats_dim
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(classifier_in_dim, num_classes - 1),
        )

    def compute_bag_stats(
        self,
        mask: torch.Tensor,
        weights: torch.Tensor,
        log_len_mean: float,
        log_len_std: float,
    ) -> torch.Tensor:
        lengths = mask.sum(dim=-1).to(dtype=weights.dtype)
        log_len = torch.log1p(lengths)
        log_len_norm = (log_len - log_len_mean) / max(log_len_std, 1e-6)

        max_attn = (weights.masked_fill(~mask, 0.0)).max(dim=-1).values
        return torch.stack([log_len_norm, max_attn], dim=-1)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        log_len_mean: float = 0.0,
        log_len_std: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.proj(x)
        a_tanh = torch.tanh(self.attn_v(h))
        a_sigm = torch.sigmoid(self.attn_u(h))
        scores = self.attn_w(a_tanh * a_sigm).squeeze(-1)
        scores = scores.masked_fill(~mask, -1e9)
        weights = torch.softmax(scores, dim=-1)
        attn_repr = torch.bmm(weights.unsqueeze(1), h).squeeze(1)

        if self.pooling == "attn_max":
            h_masked = h.masked_fill(~mask.unsqueeze(-1), -1e9)
            max_repr = h_masked.max(dim=1).values
            bag_repr = torch.cat([attn_repr, max_repr], dim=-1)
        else:
            bag_repr = attn_repr

        if self.use_bag_stats:
            bag_stats = self.compute_bag_stats(mask, weights, log_len_mean, log_len_std)
            bag_repr = torch.cat([bag_repr, bag_stats], dim=-1)

        logits = self.classifier(bag_repr)
        return logits, weights


def thresholds_to_class_probs(cum_probs: np.ndarray) -> np.ndarray:
    n_samples, k_minus_1 = cum_probs.shape
    num_classes = k_minus_1 + 1
    p_gt = np.clip(cum_probs, 0.0, 1.0)
    probs = np.zeros((n_samples, num_classes), dtype=np.float64)
    probs[:, 0] = 1.0 - p_gt[:, 0]
    for c in range(1, num_classes - 1):
        probs[:, c] = np.maximum(0.0, p_gt[:, c - 1] - p_gt[:, c])
    probs[:, -1] = p_gt[:, -1]
    row_sums = probs.sum(axis=1, keepdims=True)
    row_sums = np.where(row_sums <= 1e-12, 1.0, row_sums)
    return probs / row_sums


def build_user_tensors(
    df: pd.DataFrame,
    embeddings: np.ndarray,
    chunk_feats: np.ndarray | None = None,
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ordered = df.sort_values(["user_id", "post_idx", "row_id"]).reset_index(drop=True)
    users: list[str] = []
    y_list: list[int] = []
    fold_list: list[int] = []
    user_mats: list[np.ndarray] = []

    use_cf = chunk_feats is not None
    for uid, grp in ordered.groupby("user_id", sort=True):
        row_ids = grp["row_id"].to_numpy(dtype=np.int64)
        emb_part = embeddings[row_ids]
        if use_cf:
            cf_part = chunk_feats[row_ids]
            user_mats.append(np.concatenate([emb_part, cf_part], axis=-1).astype(np.float32))
        else:
            user_mats.append(emb_part.astype(np.float32))
        users.append(str(uid))
        y_list.append(int(grp["ordinal_label"].iloc[0]))
        fold_list.append(int(grp["fold"].iloc[0]))

    max_posts = max(m.shape[0] for m in user_mats)
    feat_dim = user_mats[0].shape[1]
    n_users = len(users)

    x_pad = np.zeros((n_users, max_posts, feat_dim), dtype=np.float32)
    mask = np.zeros((n_users, max_posts), dtype=bool)
    for i, mat in enumerate(user_mats):
        m_len = mat.shape[0]
        x_pad[i, :m_len, :] = mat
        mask[i, :m_len] = True

    return (
        users,
        x_pad,
        mask,
        np.asarray(y_list, dtype=np.int64),
        np.asarray(fold_list, dtype=np.int64),
    )


def standardize_chunk_feats_fold(
    x_tr: np.ndarray,
    m_tr: np.ndarray,
    x_va: np.ndarray,
    m_va: np.ndarray,
    embed_dim: int,
) -> tuple[np.ndarray, np.ndarray]:
    if x_tr.shape[-1] == embed_dim:
        return x_tr, x_va

    x_tr_out = x_tr.copy()
    x_va_out = x_va.copy()

    tr_cf = x_tr[:, :, embed_dim:][m_tr]
    mean_cf = np.mean(tr_cf, axis=0, keepdims=True).astype(np.float32)
    std_cf = np.maximum(np.std(tr_cf, axis=0, keepdims=True), 1e-6).astype(np.float32)

    x_tr_out[:, :, embed_dim:] = np.where(
        m_tr[:, :, None],
        (x_tr[:, :, embed_dim:] - mean_cf) / std_cf,
        0.0,
    )
    x_va_out[:, :, embed_dim:] = np.where(
        m_va[:, :, None],
        (x_va[:, :, embed_dim:] - mean_cf) / std_cf,
        0.0,
    )
    return x_tr_out, x_va_out


def compute_pos_weights(
    y_train: np.ndarray,
    num_classes: int,
    device: torch.device,
    cap: float = 2.5,
) -> torch.Tensor:
    weights = []
    n_total = len(y_train)
    for k in range(num_classes - 1):
        pos = float((y_train > k).sum())
        neg = float(n_total - pos)
        w = neg / max(pos, 1.0)
        weights.append(min(max(w, 0.5), cap))
    return torch.tensor(weights, dtype=torch.float32, device=device)


def compute_log_len_stats(m_tr: np.ndarray) -> tuple[float, float]:
    lengths = m_tr.sum(axis=1).astype(np.float64)
    log_lens = np.log1p(lengths)
    mean_val = float(np.mean(log_lens))
    std_val = float(np.std(log_lens))
    return mean_val, max(std_val, 1e-6)


def train_one_fold(
    x_tr: np.ndarray,
    m_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    m_va: np.ndarray,
    embed_dim: int,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    hidden_dim: int,
    dropout: float,
    pooling: str,
    use_bag_stats: bool,
    use_pos_weight: bool,
    pos_weight_cap: float,
    seed: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    x_tr_s, x_va_s = standardize_chunk_feats_fold(x_tr, m_tr, x_va, m_va, embed_dim=embed_dim)
    chunk_feat_dim = max(0, x_tr_s.shape[-1] - embed_dim)

    model = AttentionMILOrdinal(
        embed_dim=embed_dim,
        hidden_dim=hidden_dim,
        dropout=dropout,
        num_classes=len(ORDINAL_LABELS),
        pooling=pooling,
        use_bag_stats=use_bag_stats,
        chunk_feat_dim=chunk_feat_dim,
    ).to(device)

    log_len_mean, log_len_std = compute_log_len_stats(m_tr)

    if use_pos_weight:
        pos_weight = compute_pos_weights(y_tr, len(ORDINAL_LABELS), device, cap=pos_weight_cap)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    else:
        criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    targets_tr = np.zeros((len(y_tr), len(ORDINAL_LABELS) - 1), dtype=np.float32)
    for k in range(len(ORDINAL_LABELS) - 1):
        targets_tr[:, k] = (y_tr > k).astype(np.float32)

    x_tr_t = torch.from_numpy(x_tr_s).to(device)
    m_tr_t = torch.from_numpy(m_tr).to(device)
    t_tr_t = torch.from_numpy(targets_tr).to(device)

    n_tr = len(y_tr)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            optimizer.zero_grad()
            logits, _ = model(x_tr_t[idx], m_tr_t[idx], log_len_mean, log_len_std)
            loss = criterion(logits, t_tr_t[idx])
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        x_va_t = torch.from_numpy(x_va_s).to(device)
        m_va_t = torch.from_numpy(m_va).to(device)
        logits_va, attn_va = model(x_va_t, m_va_t, log_len_mean, log_len_std)
        cum_probs_va = torch.sigmoid(logits_va).cpu().numpy()
        weights_va = attn_va.cpu().numpy()

    class_probs_va = thresholds_to_class_probs(cum_probs_va)
    return class_probs_va, weights_va


def predict_from_probs(oof_probs: np.ndarray, decision_rule: str = "expected") -> np.ndarray:
    if decision_rule == "argmax":
        return np.argmax(oof_probs, axis=1)
    expected_scores = oof_probs @ np.arange(oof_probs.shape[1], dtype=np.float64)
    return np.rint(expected_scores).astype(int)


def evaluate_oof(
    users: list[str],
    y_true: np.ndarray,
    oof_probs: np.ndarray,
    folds: np.ndarray,
    decision_rule: str = "expected",
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    oof_pred = predict_from_probs(oof_probs, decision_rule=decision_rule)
    fold_macro_f1: list[float] = []
    fold_qwk: list[float] = []

    for f in sorted(np.unique(folds).tolist()):
        mask_f = folds == f
        fold_macro_f1.append(float(f1_score(y_true[mask_f], oof_pred[mask_f], average="macro", zero_division=0)))
        fold_qwk.append(float(cohen_kappa_score(y_true[mask_f], oof_pred[mask_f], weights="quadratic")))

    qwk_oof = float(cohen_kappa_score(y_true, oof_pred, weights="quadratic"))
    macro_f1_oof = float(f1_score(y_true, oof_pred, average="macro", zero_division=0))
    mae_ordinal = float(np.mean(np.abs(y_true - oof_pred)))

    per_class: dict[str, dict[str, Any]] = {}
    pr_aucs: dict[str, float] = {}
    for idx, label in enumerate(ORDINAL_LABELS):
        y_bin = (y_true == idx).astype(int)
        p_bin = (oof_pred == idx).astype(int)
        tp = int(((y_bin == 1) & (p_bin == 1)).sum())
        fp = int(((y_bin == 0) & (p_bin == 1)).sum())
        fn = int(((y_bin == 1) & (p_bin == 0)).sum())
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = (2 * prec * rec) / max(prec + rec, 1e-12)
        ap = float(average_precision_score(y_bin, oof_probs[:, idx]))
        per_class[label] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "pr_auc": round(ap, 4),
            "support_users": int(y_bin.sum()),
        }
        pr_aucs[label] = round(ap, 4)

    pr_aucs["macro_pr_auc"] = round(float(np.mean([v["pr_auc"] for v in per_class.values()])), 4)

    result: dict[str, Any] = {
        "n_users": int(len(users)),
        "labels_order": ORDINAL_LABELS,
        "oof_macro_f1": round(macro_f1_oof, 4),
        "fold_macro_f1_mean": round(float(np.mean(fold_macro_f1)), 4),
        "fold_macro_f1_std": round(float(np.std(fold_macro_f1)), 4),
        "oof_qwk": round(qwk_oof, 4),
        "fold_qwk_mean": round(float(np.mean(fold_qwk)), 4),
        "oof_ordinal_mae": round(mae_ordinal, 4),
        "oof_pr_auc": pr_aucs,
        "oof_confusion_matrix": confusion_matrix(y_true, oof_pred, labels=list(range(len(ORDINAL_LABELS)))).tolist(),
        "per_class_metrics": per_class,
    }
    if config is not None:
        result["config"] = config
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train 5-fold Attention MIL Ordinal model on cached post embeddings")
    parser.add_argument("--input-parquet", type=Path, default=Path("data/interim/posts_folds_ordinal.parquet"))
    parser.add_argument("--embeddings-npy", type=Path, default=Path("data/interim/post_embeddings_minilm.npy"))
    parser.add_argument("--metrics-out", type=Path, default=Path("artifacts/runs/step3_mil_ordinal.json"))
    parser.add_argument("--oof-probs-out", type=Path, default=None)
    parser.add_argument("--pooling", type=str, choices=["attn", "attn_max"], default="attn_max")
    parser.add_argument("--use-bag-stats", action="store_true")
    parser.add_argument("--use-chunk-feats", action="store_true")
    parser.add_argument("--pos-weight-cap", type=float, default=2.5)
    parser.add_argument("--no-pos-weight", action="store_true")
    parser.add_argument("--decision-rule", type=str, choices=["expected", "argmax"], default="expected")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.set_num_threads(min(12, torch.get_num_threads()))
    device = torch.device("cpu")

    df = pd.read_parquet(args.input_parquet)
    if "row_id" not in df.columns:
        df = df.reset_index(drop=True)
        df["row_id"] = df.index.astype(int)

    emb = np.load(args.embeddings_npy)
    assert len(df) == emb.shape[0]
    embed_dim = int(emb.shape[1])

    chunk_feats = extract_chunk_features(df) if args.use_chunk_feats else None
    users, x_pad, mask, y_all, folds_all = build_user_tensors(df, emb, chunk_feats=chunk_feats)
    oof_probs = np.zeros((len(users), len(ORDINAL_LABELS)), dtype=np.float64)

    for fold in sorted(np.unique(folds_all).tolist()):
        va_mask = folds_all == fold
        tr_mask = ~va_mask
        probs_va, _ = train_one_fold(
            x_tr=x_pad[tr_mask],
            m_tr=mask[tr_mask],
            y_tr=y_all[tr_mask],
            x_va=x_pad[va_mask],
            m_va=mask[va_mask],
            embed_dim=embed_dim,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            hidden_dim=args.hidden_dim,
            dropout=args.dropout,
            pooling=args.pooling,
            use_bag_stats=args.use_bag_stats,
            use_pos_weight=not args.no_pos_weight,
            pos_weight_cap=args.pos_weight_cap,
            seed=args.seed + int(fold),
            device=device,
        )
        oof_probs[va_mask] = probs_va

    config = {
        "input_parquet": str(args.input_parquet),
        "embeddings_npy": str(args.embeddings_npy),
        "pooling": args.pooling,
        "use_bag_stats": args.use_bag_stats,
        "use_chunk_feats": args.use_chunk_feats,
        "use_pos_weight": not args.no_pos_weight,
        "pos_weight_cap": args.pos_weight_cap,
        "decision_rule": args.decision_rule,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "hidden_dim": args.hidden_dim,
        "dropout": args.dropout,
        "seed": args.seed,
    }
    results = evaluate_oof(users, y_all, oof_probs, folds_all, decision_rule=args.decision_rule, config=config)
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.oof_probs_out is not None:
        args.oof_probs_out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            args.oof_probs_out,
            oof_probs=oof_probs,
            y_true=y_all,
            folds=folds_all,
            users=np.asarray(users),
        )

    print("Saved metrics to:", args.metrics_out)
    print(
        f"OOF Macro-F1: {results['oof_macro_f1']} | "
        f"OOF QWK: {results['oof_qwk']} | "
        f"Ordinal MAE: {results['oof_ordinal_mae']}"
    )
    print(
        f"Attempt F1: {results['per_class_metrics']['Attempt']['f1']} (PR-AUC: {results['per_class_metrics']['Attempt']['pr_auc']}) | "
        f"Behavior F1: {results['per_class_metrics']['Behavior']['f1']} (PR-AUC: {results['per_class_metrics']['Behavior']['pr_auc']})"
    )


if __name__ == "__main__":
    main()