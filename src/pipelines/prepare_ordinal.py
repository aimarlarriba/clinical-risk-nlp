from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

ORDINAL_LABELS: list[str] = [
    "Supportive",
    "Indicator",
    "Ideation",
    "Behavior",
    "Attempt",
]
LABEL_TO_ORDINAL: dict[str, int] = {label: idx for idx, label in enumerate(ORDINAL_LABELS)}


def prepare_ordinal_table(df: pd.DataFrame) -> pd.DataFrame:
    required_cols = {"user_id", "label", "fold", "text"}
    missing = required_cols - set(df.columns)
    if missing:
        raise KeyError(f"Missing required columns in parquet: {sorted(missing)}")

    out = df.copy().reset_index(drop=True)
    out["row_id"] = out.index.astype(int)

    if "post_idx" not in out.columns:
        out["post_idx"] = out.groupby("user_id").cumcount().astype(int)
    if "n_posts_user" not in out.columns:
        out["n_posts_user"] = out.groupby("user_id")["text"].transform("count").astype(int)
    if "is_truncated_row" not in out.columns:
        out["is_truncated_row"] = False

    assert out["user_id"].notna().all()
    assert out["label"].isin(ORDINAL_LABELS).all()
    assert out["fold"].notna().all()
    assert out.groupby("user_id")["fold"].nunique().max() == 1
    assert out.groupby("user_id")["label"].nunique().max() == 1

    out["ordinal_label"] = out["label"].map(LABEL_TO_ORDINAL).astype(int)
    texts = out["text"].fillna("").astype(str)
    out["char_len"] = texts.str.len().astype(int)
    out["word_len"] = texts.str.split().str.len().astype(int)
    out["is_truncated_row"] = out["is_truncated_row"].astype(bool)
    out["fold"] = out["fold"].astype(int)

    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare post table with ordinal target and checks")
    parser.add_argument("--input-parquet", type=Path, default=Path("data/interim/posts_folds.parquet"))
    parser.add_argument("--output-parquet", type=Path, default=Path("data/interim/posts_folds_ordinal.parquet"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_parquet(args.input_parquet)
    prepared = prepare_ordinal_table(df)

    args.output_parquet.parent.mkdir(parents=True, exist_ok=True)
    prepared.to_parquet(args.output_parquet, index=False)

    print("Saved:", args.output_parquet)
    print("Posts:", len(prepared), "| Users:", prepared["user_id"].nunique())
    print("Truncated rows:", int(prepared["is_truncated_row"].sum()))
    print(pd.crosstab(prepared["fold"], prepared["ordinal_label"]))


if __name__ == "__main__":
    main()