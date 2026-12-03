# Ejecución en PowerShell desde la raíz del proyecto:
# python -m src.pipelines.baseline `
#   --input-path data\500_Reddit_users_posts_labels.csv `
#   --user-col User `
#   --posts-col Post `
#   --label-col Label `
#   --posts-col Post `
#   --label-col Label `
#   --tokenizer microsoft/deberta-v3-small `
#   --output-json artifacts\runs\step1_audit.json

from __future__ import annotations

import argparse
import ast
import hashlib
import html
import json
import os
import platform
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def get_hardware_summary() -> dict[str, Any]:
    info: dict[str, Any] = {
        "os": platform.system(),
        "os_release": platform.release(),
        "python_version": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "ram_gb": None,
        "gpu_available": False,
        "gpus": [],
    }
    try:
        import psutil

        info["ram_gb"] = round(psutil.virtual_memory().total / (1024**3), 2)
    except ImportError:
        pass

    try:
        import torch

        info["gpu_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            for idx in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(idx)
                info["gpus"].append(
                    {
                        "index": idx,
                        "name": props.name,
                        "vram_gb": round(props.total_memory / (1024**3), 2),
                    }
                )
    except ImportError:
        pass

    return info


def load_dataset(path: Path, has_header: bool = True) -> pd.DataFrame:
    suffix = path.suffix.lower()
    header_arg = 0 if has_header else None
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".csv":
        return pd.read_csv(path, header=header_arg, low_memory=False)
    if suffix in {".jsonl", ".ndjson"}:
        return pd.read_json(path, lines=True)
    if suffix == ".json":
        return pd.read_json(path)
    raise ValueError(f"Unsupported file format: {suffix}")


def parse_post_list(value: Any) -> tuple[list[str], bool, bool]:
    if isinstance(value, list):
        return [html.unescape(str(x)) for x in value], True, False
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return [], True, False
    if not isinstance(value, str):
        return [html.unescape(str(value))], True, False

    raw = html.unescape(value.strip())
    if not raw:
        return [], True, False

    looks_truncated = raw.startswith("[") and not raw.endswith("]")

    if raw.startswith("[") and raw.endswith("]"):
        try:
            parsed = ast.literal_eval(raw)
            if isinstance(parsed, list):
                return [html.unescape(str(x)) for x in parsed], True, False
        except Exception:
            pass

    return [raw], False, looks_truncated


def text_sha256(value: str) -> str | None:
    normalized = " ".join(value.strip().lower().split())
    if not normalized:
        return None
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def audit_dataframe(
    df: pd.DataFrame,
    user_col: str,
    posts_col: str,
    label_col: str,
    tokenizer_name: str | None = None,
    sample_token_posts: int = 50000,
) -> dict[str, Any]:
    for col in (user_col, posts_col, label_col):
        if col not in df.columns:
            raise KeyError(f"Column '{col}' not found. Available columns: {list(df.columns)}")

    parsed_tuples = df[posts_col].map(parse_post_list)
    post_lists = [t[0] for t in parsed_tuples]
    parse_ok_flags = [t[1] for t in parsed_tuples]
    truncated_flags = [t[2] for t in parsed_tuples]

    n_rows = len(df)
    n_unique_users = int(df[user_col].nunique(dropna=True))
    parse_failed_rows = int(sum(not ok for ok in parse_ok_flags))
    truncated_rows = int(sum(truncated_flags))

    posts_per_row = np.array([len(lst) for lst in post_lists], dtype=np.int64)
    user_post_counts = (
        pd.DataFrame({"user": df[user_col], "n_posts": posts_per_row})
        .groupby("user", dropna=True)["n_posts"]
        .sum()
    )

    label_counts = df[label_col].value_counts(dropna=False).to_dict()
    label_pct = (df[label_col].value_counts(dropna=False, normalize=True) * 100).round(3).to_dict()

    user_distinct_labels = df.groupby(user_col, dropna=True)[label_col].nunique(dropna=False)
    users_with_multiple_labels = int((user_distinct_labels > 1).sum())

    all_posts: list[str] = []
    post_to_user: list[Any] = []
    empty_post_lists = 0
    for user_val, lst in zip(df[user_col], post_lists):
        if len(lst) == 0:
            empty_post_lists += 1
        for post_txt in lst:
            all_posts.append(post_txt)
            post_to_user.append(user_val)

    post_series = pd.Series(all_posts, dtype="object").fillna("").astype(str)
    stripped_posts = post_series.str.strip()

    empty_posts_pct = round(float((stripped_posts == "").mean() * 100), 4) if len(stripped_posts) else 0.0
    deleted_removed_pct = (
        round(float(stripped_posts.str.lower().str.match(r"^\[?(deleted|removed)\]?$").mean() * 100), 4)
        if len(stripped_posts)
        else 0.0
    )
    url_pct = (
        round(float(post_series.str.contains(r"https?://|www\.", regex=True).mean() * 100), 4)
        if len(post_series)
        else 0.0
    )
    tired_token_posts_pct = (
        round(float(post_series.str.contains(r"\bTired\b", regex=True).mean() * 100), 4)
        if len(post_series)
        else 0.0
    )

    percentiles = [0, 10, 25, 50, 75, 90, 95, 99, 100]
    if len(stripped_posts) > 0:
        word_counts = stripped_posts.str.split().str.len()
        char_counts = stripped_posts.str.len()
        post_word_stats = {f"p{p}": float(np.percentile(word_counts, p)) for p in percentiles}
        post_char_stats = {f"p{p}": float(np.percentile(char_counts, p)) for p in percentiles}
    else:
        post_word_stats = {}
        post_char_stats = {}

    token_length_stats: dict[str, Any] = {"tokenizer": tokenizer_name, "stats": None}
    if tokenizer_name and len(stripped_posts) > 0:
        try:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(tokenizer_name, use_fast=True)
            subset = stripped_posts.tolist()[:sample_token_posts]
            encoded = tok(
                subset,
                truncation=False,
                padding=False,
                add_special_tokens=True,
                verbose=False,
            )
            tok_lens = [len(ids) for ids in encoded["input_ids"]]
            token_length_stats["sampled_posts"] = len(tok_lens)
            token_length_stats["stats"] = {
                f"p{p}": float(np.percentile(tok_lens, p)) for p in percentiles
            }
            token_length_stats["pct_over_512"] = round(
                float(np.mean([l > 512 for l in tok_lens]) * 100), 4
            )
        except Exception as exc:
            token_length_stats["error"] = str(exc)

    hashes = post_series.map(text_sha256)
    valid_hash_mask = hashes.notna()
    exact_dup_posts = int(hashes[valid_hash_mask].duplicated().sum())
    dup_df = pd.DataFrame(
        {"user": pd.Series(post_to_user)[valid_hash_mask], "hash": hashes[valid_hash_mask]}
    )
    cross_user_dup_hashes = (
        int(dup_df.groupby("hash")["user"].nunique().gt(1).sum()) if not dup_df.empty else 0
    )

    return {
        "rows_total": int(n_rows),
        "unique_users": n_unique_users,
        "total_individual_posts": int(len(stripped_posts)),
        "rows_with_list_parse_fallback": parse_failed_rows,
        "rows_looking_truncated": truncated_rows,
        "rows_with_empty_post_list": int(empty_post_lists),
        "posts_per_row": {
            "min": int(posts_per_row.min()) if len(posts_per_row) else 0,
            "p50": float(np.percentile(posts_per_row, 50)) if len(posts_per_row) else 0.0,
            "p90": float(np.percentile(posts_per_row, 90)) if len(posts_per_row) else 0.0,
            "max": int(posts_per_row.max()) if len(posts_per_row) else 0,
        },
        "posts_per_user": {
            "min": int(user_post_counts.min()) if not user_post_counts.empty else 0,
            "p50": float(np.percentile(user_post_counts, 50)) if not user_post_counts.empty else 0.0,
            "p90": float(np.percentile(user_post_counts, 90)) if not user_post_counts.empty else 0.0,
            "max": int(user_post_counts.max()) if not user_post_counts.empty else 0,
        },
        "label_counts": {str(k): int(v) for k, v in label_counts.items()},
        "label_pct": {str(k): float(v) for k, v in label_pct.items()},
        "users_with_multiple_labels": users_with_multiple_labels,
        "post_noise_indicators": {
            "empty_posts_pct": empty_posts_pct,
            "deleted_or_removed_pct": deleted_removed_pct,
            "contains_url_pct": url_pct,
            "contains_capitalized_Tired_pct": tired_token_posts_pct,
            "duplicate_normalized_posts": exact_dup_posts,
            "duplicate_posts_shared_across_multiple_users": cross_user_dup_hashes,
        },
        "post_word_length_stats": post_word_stats,
        "post_char_length_stats": post_char_stats,
        "token_length_stats": token_length_stats,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Step 1 dataset audit for serialized post lists")
    parser.add_argument("--input-path", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, default=Path("artifacts/runs/step1_audit.json"))
    parser.add_argument("--user-col", type=str, required=True)
    parser.add_argument("--posts-col", type=str, required=True)
    parser.add_argument("--label-col", type=str, required=True)
    parser.add_argument("--no-header", action="store_true")
    parser.add_argument("--tokenizer", type=str, default=None)
    parser.add_argument("--sample-token-posts", type=int, default=50000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = load_dataset(args.input_path, has_header=not args.no_header)
    if args.no_header:
        df.columns = [str(i) for i in range(len(df.columns))]

    report = {
        "hardware": get_hardware_summary(),
        "dataset_audit": audit_dataframe(
            df=df,
            user_col=args.user_col,
            posts_col=args.posts_col,
            label_col=args.label_col,
            tokenizer_name=args.tokenizer,
            sample_token_posts=args.sample_token_posts,
        ),
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Audit report saved to: {args.output_json}")


if __name__ == "__main__":
    main()