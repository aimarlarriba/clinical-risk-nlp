from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Any
import numpy as np
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score

ORDINAL_LABELS: list[str] = [
    "Supportive",
    "Indicator",
    "Ideation",
    "Behavior",
    "Attempt",
]


def apply_thresholds(scores: np.ndarray, thresholds: tuple[float, float, float, float]) -> np.ndarray:
    t0, t1, t2, t3 = thresholds
    preds = np.zeros_like(scores, dtype=int)
    preds[scores >= t0] = 1
    preds[scores >= t1] = 2
    preds[scores >= t2] = 3
    preds[scores >= t3] = 4
    return preds


def objective_score(
    y_true: np.ndarray,
    preds: np.ndarray,
    metric: str,
    qwk_weight: float = 0.4,
) -> float:
    macro_f1 = float(f1_score(y_true, preds, average="macro", zero_division=0))
    if metric == "macro_f1":
        return macro_f1
    qwk = float(cohen_kappa_score(y_true, preds, weights="quadratic"))
    if np.isnan(qwk):
        qwk = 0.0
    if metric == "qwk":
        return qwk
    return (1.0 - qwk_weight) * macro_f1 + qwk_weight * qwk


def search_fold_thresholds(
    y_tr: np.ndarray,
    scores_tr: np.ndarray,
    metric: str,
    qwk_weight: float,
    min_attempt_preds: int,
) -> tuple[float, float, float, float]:
    grid_0 = np.linspace(0.55, 1.35, 17)
    grid_1 = np.linspace(1.35, 2.15, 17)
    grid_2 = np.linspace(2.10, 2.90, 17)
    grid_3 = np.linspace(2.55, 3.45, 19)

    best_val = -1e9
    best_th = (0.95, 1.75, 2.50, 3.10)

    for t0, t1, t2, t3 in itertools.product(grid_0, grid_1, grid_2, grid_3):
        if not (t0 < t1 < t2 < t3):
            continue
        preds = apply_thresholds(scores_tr, (float(t0), float(t1), float(t2), float(t3)))
        if int((preds == 4).sum()) < min_attempt_preds:
            continue
        val = objective_score(y_tr, preds, metric=metric, qwk_weight=qwk_weight)
        if val > best_val:
            best_val = val
            best_th = (float(t0), float(t1), float(t2), float(t3))

    return best_th


def evaluate_predictions(
    y_true: np.ndarray,
    oof_probs: np.ndarray,
    oof_pred: np.ndarray,
    folds: np.ndarray,
    thresholds_per_fold: dict[str, list[float]],
    metric: str,
    qwk_weight: float,
    min_attempt_preds: int,
) -> dict[str, Any]:
    fold_macro_f1: list[float] = []
    fold_qwk: list[float] = []
    for f in sorted(np.unique(folds).tolist()):
        m = folds == f
        fold_macro_f1.append(float(f1_score(y_true[m], oof_pred[m], average="macro", zero_division=0)))
        fold_qwk.append(float(cohen_kappa_score(y_true[m], oof_pred[m], weights="quadratic")))

    per_class: dict[str, dict[str, Any]] = {}
    for idx, label in enumerate(ORDINAL_LABELS):
        y_bin = (y_true == idx).astype(int)
        p_bin = (oof_pred == idx).astype(int)
        tp = int(((y_bin == 1) & (p_bin == 1)).sum())
        fp = int(((y_bin == 0) & (p_bin == 1)).sum())
        fn = int(((y_bin == 1) & (p_bin == 0)).sum())
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = (2 * prec * rec) / max(prec + rec, 1e-12)
        per_class[label] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support_users": int(y_bin.sum()),
        }

    return {
        "n_users": int(len(y_true)),
        "labels_order": ORDINAL_LABELS,
        "tuning_config": {
            "metric": metric,
            "qwk_weight": qwk_weight,
            "min_attempt_preds_per_fold": min_attempt_preds,
        },
        "thresholds_per_fold": thresholds_per_fold,
        "oof_macro_f1": round(float(f1_score(y_true, oof_pred, average="macro", zero_division=0)), 4),
        "fold_macro_f1_mean": round(float(np.mean(fold_macro_f1)), 4),
        "fold_macro_f1_std": round(float(np.std(fold_macro_f1)), 4),
        "oof_qwk": round(float(cohen_kappa_score(y_true, oof_pred, weights="quadratic")), 4),
        "fold_qwk_mean": round(float(np.mean(fold_qwk)), 4),
        "oof_ordinal_mae": round(float(np.mean(np.abs(y_true - oof_pred))), 4),
        "oof_confusion_matrix": confusion_matrix(y_true, oof_pred, labels=list(range(len(ORDINAL_LABELS)))).tolist(),
        "per_class_metrics": per_class,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Nested fold-wise threshold tuning for ordinal expected scores")
    parser.add_argument("--oof-npz", type=Path, required=True)
    parser.add_argument("--metrics-out", type=Path, required=True)
    parser.add_argument("--metric", type=str, choices=["blended", "macro_f1", "qwk"], default="blended")
    parser.add_argument("--qwk-weight", type=float, default=0.4)
    parser.add_argument("--min-attempt-preds", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = np.load(args.oof_npz)
    oof_probs = data["oof_probs"].astype(np.float64)
    y_true = data["y_true"].astype(int)
    folds = data["folds"].astype(int)

    class_vals = np.arange(oof_probs.shape[1], dtype=np.float64)
    expected_scores = oof_probs @ class_vals
    oof_pred = np.zeros_like(y_true, dtype=int)
    thresholds_per_fold: dict[str, list[float]] = {}

    for f in sorted(np.unique(folds).tolist()):
        va_mask = folds == f
        tr_mask = ~va_mask
        best_th = search_fold_thresholds(
            y_tr=y_true[tr_mask],
            scores_tr=expected_scores[tr_mask],
            metric=args.metric,
            qwk_weight=args.qwk_weight,
            min_attempt_preds=args.min_attempt_preds,
        )
        thresholds_per_fold[str(int(f))] = [round(x, 4) for x in best_th]
        oof_pred[va_mask] = apply_thresholds(expected_scores[va_mask], best_th)

    results = evaluate_predictions(
        y_true=y_true,
        oof_probs=oof_probs,
        oof_pred=oof_pred,
        folds=folds,
        thresholds_per_fold=thresholds_per_fold,
        metric=args.metric,
        qwk_weight=args.qwk_weight,
        min_attempt_preds=args.min_attempt_preds,
    )
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    print("Saved tuned metrics to:", args.metrics_out)
    print(
        f"OOF Macro-F1: {results['oof_macro_f1']} | "
        f"OOF QWK: {results['oof_qwk']} | "
        f"Ordinal MAE: {results['oof_ordinal_mae']}"
    )
    print(
        f"Attempt F1: {results['per_class_metrics']['Attempt']['f1']} | "
        f"Behavior F1: {results['per_class_metrics']['Behavior']['f1']} | "
        f"Supportive F1: {results['per_class_metrics']['Supportive']['f1']}"
    )


if __name__ == "__main__":
    main()