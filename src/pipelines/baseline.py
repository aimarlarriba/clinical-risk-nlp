# Ejecución en PowerShell desde la raíz del proyecto:
# python -m src.pipelines.baseline `
#   --input-path data\500_Reddit_users_posts_labels.csv `
#   --user-col User `
#   --posts-col Post `
#   --label-col Label `
#   --n-splits 5 `
#   --seed 42 `
#   --interim-out data\interim\posts_folds.parquet `
#   --metrics-out artifacts\runs\step2_tfidf_baseline.json

from __future__ import annotations

import argparse
import ast
import html
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    classification_report,
)
from sklearn.model_selection import StratifiedKFold


def parse_post_list(value: Any) -> tuple[list[str], bool]:
    if isinstance(value, list):
        return [html.unescape(str(x)) for x in value], False
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return [], False
    if not isinstance(value, str):
        return [html.unescape(str(value))], False

    raw = html.unescape(value.strip())
    if not raw:
        return [], False

    looks_truncated = raw.startswith("[") and not raw.endswith("]")
    if raw.startswith("[") and raw.endswith("]"):
        try:
            parsed = ast.literal_eval(raw)
            if isinstance(parsed, list):
                return [html.unescape(str(x)) for x in parsed], False
        except Exception:
            pass

    return [raw], looks_truncated


def normalize_whitespace_keep_signal(text: str) -> str:
    return " ".join(text.strip().split())


def build_post_table(
    df: pd.DataFrame,
    user_col: str,
    posts_col: str,
    label_col: str,
    drop_empty: bool = True,
) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for row_idx, row in df.iterrows():
        user_id = row[user_col]
        label = row[label_col]
        posts, is_truncated = parse_post_list(row[posts_col])
        for post_idx, raw_post in enumerate(posts):
            cleaned = normalize_whitespace_keep_signal(raw_post)
            if drop_empty and not cleaned:
                continue
            records.append(
                {
                    "source_row": int(row_idx),
                    "user_id": str(user_id),
                    "post_idx": int(post_idx),
                    "n_posts_user": int(len(posts)),
                    "is_truncated_row": bool(is_truncated),
                    "label": str(label),
                    "text": cleaned,
                }
            )
    return pd.DataFrame.from_records(records)


def assign_user_folds(
    users: list[str],
    labels: list[str],
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, int]:
    user_df = pd.DataFrame({"user_id": users, "label": labels}).drop_duplicates(subset=["user_id"])
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_map: dict[str, int] = {}
    for fold, (_, val_idx) in enumerate(skf.split(user_df["user_id"], user_df["label"])):
        for uid in user_df.iloc[val_idx]["user_id"]:
            fold_map[str(uid)] = int(fold)
    return fold_map


def compute_oof_pr_auc(y_true_idx: np.ndarray, y_proba: np.ndarray, classes: list[str]) -> dict[str, float]:
    n_classes = len(classes)
    y_onehot = np.eye(n_classes)[y_true_idx]
    per_class: dict[str, float] = {}
    for i, cls in enumerate(classes):
        per_class[cls] = round(float(average_precision_score(y_onehot[:, i], y_proba[:, i])), 4)
    per_class["macro_pr_auc"] = round(float(np.mean(list(per_class.values()))), 4)
    return per_class


def run_cv_baseline(
    posts_df: pd.DataFrame,
    n_splits: int = 5,
    seed: int = 42,
    max_features: int = 30000,
    min_df: int = 2,
    c_val: float = 1.0,
) -> dict[str, Any]:
    classes = sorted(posts_df["label"].unique().tolist())
    label_to_idx = {c: i for i, c in enumerate(classes)}
    y_all = posts_df["label"].map(label_to_idx).to_numpy()
    folds_all = posts_df["fold"].to_numpy()
    texts_all = posts_df["text"].tolist()

    oof_proba = np.zeros((len(posts_df), len(classes)), dtype=np.float64)
    fold_macro_f1: list[float] = []

    for fold in range(n_splits):
        val_mask = folds_all == fold
        train_mask = ~val_mask

        X_train_txt = [texts_all[i] for i in np.where(train_mask)[0]]
        y_train = y_all[train_mask]
        X_val_txt = [texts_all[i] for i in np.where(val_mask)[0]]
        y_val = y_all[val_mask]

        vec = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            max_features=max_features,
            min_df=min_df,
            sublinear_tf=True,
        )
        X_train = vec.fit_transform(X_train_txt)
        X_val = vec.transform(X_val_txt)

        clf = LogisticRegression(
            C=c_val,
            max_iter=1000,
            class_weight="balanced",
            random_state=seed,
        )
        clf.fit(X_train, y_train)

        val_proba = clf.predict_proba(X_val)
        oof_proba[val_mask] = val_proba

        val_pred = np.argmax(val_proba, axis=1)
        fold_macro_f1.append(float(f1_score(y_val, val_pred, average="macro", zero_division=0)))

    oof_pred = np.argmax(oof_proba, axis=1)
    report_dict = classification_report(
        y_all,
        oof_pred,
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_all, oof_pred).tolist()
    pr_auc = compute_oof_pr_auc(y_all, oof_proba, classes)

    return {
        "n_splits": n_splits,
        "seed": seed,
        "n_posts_evaluated": int(len(posts_df)),
        "n_users_evaluated": int(posts_df["user_id"].nunique()),
        "classes": classes,
        "fold_macro_f1": [round(x, 4) for x in fold_macro_f1],
        "oof_macro_f1_mean": round(float(np.mean(fold_macro_f1)), 4),
        "oof_macro_f1_std": round(float(np.std(fold_macro_f1)), 4),
        "oof_weighted_f1": round(float(f1_score(y_all, oof_pred, average="weighted", zero_division=0)), 4),
        "oof_pr_auc": pr_auc,
        "oof_confusion_matrix": cm,
        "per_class_metrics": {
            cls: {
                "precision": round(float(report_dict[cls]["precision"]), 4),
                "recall": round(float(report_dict[cls]["recall"]), 4),
                "f1": round(float(report_dict[cls]["f1-score"]), 4),
                "support_posts": int(report_dict[cls]["support"]),
            }
            for cls in classes
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Step 2: user-grouped CV + TF-IDF post-level baseline")
    parser.add_argument("--input-path", type=Path, required=True)
    parser.add_argument("--interim-out", type=Path, default=Path("data/interim/posts_folds.parquet"))
    parser.add_argument("--metrics-out", type=Path, default=Path("artifacts/runs/step2_tfidf_baseline.json"))
    parser.add_argument("--user-col", type=str, default="User")
    parser.add_argument("--posts-col", type=str, default="Post")
    parser.add_argument("--label-col", type=str, default="Label")
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-features", type=int, default=30000)
    parser.add_argument("--min-df", type=int, default=2)
    parser.add_argument("--c-val", type=float, default=1.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.input_path, low_memory=False)
    for col in (args.user_col, args.posts_col, args.label_col):
        if col not in df.columns:
            raise KeyError(f"Column '{col}' not found. Available: {list(df.columns)}")

    posts_df = build_post_table(
        df=df,
        user_col=args.user_col,
        posts_col=args.posts_col,
        label_col=args.label_col,
        drop_empty=True,
    )
    fold_map = assign_user_folds(
        users=df[args.user_col].astype(str).tolist(),
        labels=df[args.label_col].astype(str).tolist(),
        n_splits=args.n_splits,
        seed=args.seed,
    )
    posts_df["fold"] = posts_df["user_id"].map(fold_map).astype(int)

    args.interim_out.parent.mkdir(parents=True, exist_ok=True)
    posts_df.to_parquet(args.interim_out, index=False)

    results = run_cv_baseline(
        posts_df=posts_df,
        n_splits=args.n_splits,
        seed=args.seed,
        max_features=args.max_features,
        min_df=args.min_df,
        c_val=args.c_val,
    )

    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved interim table to: {args.interim_out}")
    print(f"Saved baseline metrics to: {args.metrics_out}")
    print(
        f"OOF Macro-F1: {results['oof_macro_f1_mean']} +/- {results['oof_macro_f1_std']} | "
        f"Macro PR-AUC: {results['oof_pr_auc']['macro_pr_auc']}"
    )


if __name__ == "__main__":
    main()