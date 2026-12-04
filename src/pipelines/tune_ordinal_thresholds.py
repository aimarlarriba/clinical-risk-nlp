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


def _search_grid(
    y_tr: np.ndarray,
    scores_tr: np.ndarray,
    grids: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    metric: str,
    qwk_weight: float,
    min_attempt_preds: int,
    init_best_val: float = -1e9,
    init_best_th: tuple[float, float, float, float] = (0.95, 1.75, 2.50, 3.10),
) -> tuple[float, tuple[float, float, float, float]]:
    best_val = init_best_val
    best_th = init_best_th
    g0, g1, g2, g3 = grids

    for t0, t1, t2, t3 in itertools.product(g0, g1, g2, g3):
        if not (t0 < t1 < t2 < t3):
            continue
        th = (float(t0), float(t1), float(t2), float(t3))
        preds = apply_thresholds(scores_tr, th)
        if int((preds == 4).sum()) < min_attempt_preds:
            continue
        val = objective_score(y_tr, preds, metric=metric, qwk_weight=qwk_weight)
        if val > best_val:
            best_val = val
            best_th = th

    return best_val, best_th


def search_fold_thresholds(
    y_tr: np.ndarray,
    scores_tr: np.ndarray,
    metric: str,
    qwk_weight: float,
    min_attempt_preds: int,
    coarse_steps: int = 11,
    fine_radius: float = 0.05,
    fine_step: float = 0.025,
) -> tuple[float, float, float, float]:
    coarse_grids = (
        np.linspace(0.55, 1.35, coarse_steps),
        np.linspace(1.30, 2.15, coarse_steps),
        np.linspace(2.10, 2.90, coarse_steps),
        np.linspace(2.50, 3.40, coarse_steps + 2),
    )

    best_val, best_th = _search_grid(
        y_tr=y_tr,
        scores_tr=scores_tr,
        grids=coarse_grids,
        metric=metric,
        qwk_weight=qwk_weight,
        min_attempt_preds=min_attempt_preds,
    )

    if fine_radius > 0.0 and fine_step > 0.0:
        offsets = np.arange(-fine_radius, fine_radius + 1e-9, fine_step)
        fine_grids = tuple(
            np.clip(np.round(center + offsets, 4), 0.1, 4.5) for center in best_th
        )
        _, best_th = _search_grid(
            y_tr=y_tr,
            scores_tr=scores_tr,
            grids=fine_grids,  # type: ignore[arg-type]
            metric=metric,
            qwk_weight=qwk_weight,
            min_attempt_preds=min_attempt_preds,
            init_best_val=best_val,
            init_best_th=best_th,
        )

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


def run_single_weight(
    y_true: np.ndarray,
    oof_probs: np.ndarray,
    expected_scores: np.ndarray,
    folds: np.ndarray,
    metric: str,
    qwk_weight: float,
    min_attempt_preds: int,
    coarse_steps: int,
    fine_radius: float,
    fine_step: float,
) -> dict[str, Any]:
    oof_pred = np.zeros_like(y_true, dtype=int)
    thresholds_per_fold: dict[str, list[float]] = {}

    for f in sorted(np.unique(folds).tolist()):
        va_mask = folds == f
        tr_mask = ~va_mask
        best_th = search_fold_thresholds(
            y_tr=y_true[tr_mask],
            scores_tr=expected_scores[tr_mask],
            metric=metric,
            qwk_weight=qwk_weight,
            min_attempt_preds=min_attempt_preds,
            coarse_steps=coarse_steps,
            fine_radius=fine_radius,
            fine_step=fine_step,
        )
        thresholds_per_fold[str(int(f))] = [round(x, 4) for x in best_th]
        oof_pred[va_mask] = apply_thresholds(expected_scores[va_mask], best_th)

    return evaluate_predictions(
        y_true=y_true,
        oof_probs=oof_probs,
        oof_pred=oof_pred,
        folds=folds,
        thresholds_per_fold=thresholds_per_fold,
        metric=metric,
        qwk_weight=qwk_weight,
        min_attempt_preds=min_attempt_preds,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Nested fold-wise threshold tuning for ordinal expected scores")
    parser.add_argument("--oof-npz", type=Path, required=True)
    parser.add_argument("--metrics-out", type=Path, required=True)
    parser.add_argument("--metric", type=str, choices=["blended", "macro_f1", "qwk"], default="blended")
    parser.add_argument("--qwk-weight", type=float, default=0.4)
    parser.add_argument("--qwk-weights", type=float, nargs="*", default=None)
    parser.add_argument("--min-attempt-preds", type=int, default=2)
    parser.add_argument("--coarse-steps", type=int, default=11)
    parser.add_argument("--fine-radius", type=float, default=0.05)
    parser.add_argument("--fine-step", type=float, default=0.025)
    return parser.parse_args()


def _weight_suffix_path(base_path: Path, weight: float) -> Path:
    tag = f"qw{str(round(weight, 2)).replace('.', '')}"
    return base_path.with_name(f"{base_path.stem}_{tag}{base_path.suffix}")


def main() -> None:
    args = parse_args()
    data = np.load(args.oof_npz)
    oof_probs = data["oof_probs"].astype(np.float64)
    y_true = data["y_true"].astype(int)
    folds = data["folds"].astype(int)

    class_vals = np.arange(oof_probs.shape[1], dtype=np.float64)
    expected_scores = oof_probs @ class_vals

    weights_to_run = args.qwk_weights if args.qwk_weights else [args.qwk_weight]
    multi_mode = len(weights_to_run) > 1

    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, Any]] = []

    for w in weights_to_run:
        results = run_single_weight(
            y_true=y_true,
            oof_probs=oof_probs,
            expected_scores=expected_scores,
            folds=folds,
            metric=args.metric,
            qwk_weight=float(w),
            min_attempt_preds=args.min_attempt_preds,
            coarse_steps=args.coarse_steps,
            fine_radius=args.fine_radius,
            fine_step=args.fine_step,
        )
        out_path = _weight_suffix_path(args.metrics_out, float(w)) if multi_mode else args.metrics_out
        out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

        summary_rows.append(
            {
                "qwk_weight": float(w),
                "oof_qwk": results["oof_qwk"],
                "oof_macro_f1": results["oof_macro_f1"],
                "oof_ordinal_mae": results["oof_ordinal_mae"],
                "attempt_f1": results["per_class_metrics"]["Attempt"]["f1"],
                "behavior_f1": results["per_class_metrics"]["Behavior"]["f1"],
                "supportive_f1": results["per_class_metrics"]["Supportive"]["f1"],
                "out": str(out_path),
            }
        )

    if multi_mode:
        print(f"{'qw':>5} | {'QWK':>6} | {'MacroF1':>7} | {'MAE':>6} | {'AttemptF1':>9} | {'BehavF1':>7} | {'SuppF1':>7}")
        print("-" * 68)
        for r in summary_rows:
            print(
                f"{r['qwk_weight']:>5.2f} | {r['oof_qwk']:>6.4f} | {r['oof_macro_f1']:>7.4f} | "
                f"{r['oof_ordinal_mae']:>6.4f} | {r['attempt_f1']:>9.4f} | {r['behavior_f1']:>7.4f} | {r['supportive_f1']:>7.4f}"
            )
    else:
        r = summary_rows[0]
        print("Saved tuned metrics to:", r["out"])
        print(
            f"OOF Macro-F1: {r['oof_macro_f1']} | "
            f"OOF QWK: {r['oof_qwk']} | "
            f"Ordinal MAE: {r['oof_ordinal_mae']}"
        )
        print(
            f"Attempt F1: {r['attempt_f1']} | "
            f"Behavior F1: {r['behavior_f1']} | "
            f"Supportive F1: {r['supportive_f1']}"
        )


if __name__ == "__main__":
    main()