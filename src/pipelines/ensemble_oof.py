from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
)

ORDINAL_LABELS: list[str] = [
    "Supportive",
    "Indicator",
    "Ideation",
    "Behavior",
    "Attempt",
]


def evaluate_probs(
    y_true: np.ndarray,
    probs: np.ndarray,
    folds: np.ndarray,
    weight_a: float,
) -> dict[str, Any]:
    expected_scores = probs @ np.arange(probs.shape[1], dtype=np.float64)
    preds = np.rint(expected_scores).astype(int)

    per_class: dict[str, dict[str, Any]] = {}
    pr_aucs: dict[str, float] = {}
    for idx, label in enumerate(ORDINAL_LABELS):
        y_bin = (y_true == idx).astype(int)
        p_bin = (preds == idx).astype(int)
        tp = int(((y_bin == 1) & (p_bin == 1)).sum())
        fp = int(((y_bin == 0) & (p_bin == 1)).sum())
        fn = int(((y_bin == 1) & (p_bin == 0)).sum())
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = (2 * prec * rec) / max(prec + rec, 1e-12)
        ap = float(average_precision_score(y_bin, probs[:, idx]))
        per_class[label] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "pr_auc": round(ap, 4),
            "support_users": int(y_bin.sum()),
        }
        pr_aucs[label] = round(ap, 4)

    pr_aucs["macro_pr_auc"] = round(float(np.mean([v["pr_auc"] for v in per_class.values()])), 4)

    return {
        "n_users": int(len(y_true)),
        "weight_a": round(weight_a, 4),
        "weight_b": round(1.0 - weight_a, 4),
        "oof_macro_f1": round(float(f1_score(y_true, preds, average="macro", zero_division=0)), 4),
        "oof_qwk": round(float(cohen_kappa_score(y_true, preds, weights="quadratic")), 4),
        "oof_ordinal_mae": round(float(np.mean(np.abs(y_true - preds))), 4),
        "oof_pr_auc": pr_aucs,
        "oof_confusion_matrix": confusion_matrix(y_true, preds, labels=list(range(len(ORDINAL_LABELS)))).tolist(),
        "per_class_metrics": per_class,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Blend OOF probability predictions from two models")
    parser.add_argument("--npz-a", type=Path, required=True)
    parser.add_argument("--npz-b", type=Path, required=True)
    parser.add_argument("--weights-a", type=float, nargs="+", default=[0.7, 0.6, 0.5, 0.4])
    parser.add_argument("--save-weight-a", type=float, default=0.6)
    parser.add_argument("--oof-out", type=Path, required=True)
    parser.add_argument("--metrics-out", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    a = np.load(args.npz_a)
    b = np.load(args.npz_b)

    assert np.array_equal(a["users"], b["users"]), "User ordering mismatch"
    assert np.array_equal(a["y_true"], b["y_true"]), "Labels mismatch"
    assert np.array_equal(a["folds"], b["folds"]), "Folds mismatch"

    probs_a = a["oof_probs"].astype(np.float64)
    probs_b = b["oof_probs"].astype(np.float64)
    y_true = a["y_true"].astype(int)
    folds = a["folds"].astype(int)

    print(f"{'w_A':>5} | {'QWK':>6} | {'MacroF1':>7} | {'MAE':>6} | {'MacroPR':>7} | {'BehavPR':>7} | {'AttmpPR':>7}")
    print("-" * 64)

    saved_metrics: dict[str, Any] | None = None
    for w_a in args.weights_a:
        blended = w_a * probs_a + (1.0 - w_a) * probs_b
        res = evaluate_probs(y_true, blended, folds, weight_a=float(w_a))
        print(
            f"{w_a:>5.2f} | {res['oof_qwk']:>6.4f} | {res['oof_macro_f1']:>7.4f} | "
            f"{res['oof_ordinal_mae']:>6.4f} | {res['oof_pr_auc']['macro_pr_auc']:>7.4f} | "
            f"{res['oof_pr_auc']['Behavior']:>7.4f} | {res['oof_pr_auc']['Attempt']:>7.4f}"
        )
        if abs(float(w_a) - args.save_weight_a) < 1e-6:
            saved_metrics = res

    final_probs = args.save_weight_a * probs_a + (1.0 - args.save_weight_a) * probs_b
    if saved_metrics is None:
        saved_metrics = evaluate_probs(y_true, final_probs, folds, weight_a=args.save_weight_a)

    args.oof_out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.oof_out,
        oof_probs=final_probs,
        y_true=y_true,
        folds=folds,
        users=a["users"],
    )
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.write_text(json.dumps(saved_metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nSaved ensemble OOF to:", args.oof_out)


if __name__ == "__main__":
    main()