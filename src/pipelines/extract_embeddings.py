from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


def extract_post_embeddings(
    df: pd.DataFrame,
    model_name: str,
    max_seq_length: int,
    batch_size: int,
    normalize: bool,
) -> np.ndarray:
    ordered = df.sort_values("row_id").reset_index(drop=True)
    texts = ordered["text"].fillna("").astype(str).tolist()

    model = SentenceTransformer(model_name, device="cpu")
    model.max_seq_length = max_seq_length

    emb = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=normalize,
    ).astype(np.float32)

    assert emb.ndim == 2 and emb.shape[0] == len(ordered)
    assert not np.isnan(emb).any()
    assert not np.isinf(emb).any()
    return emb


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract and cache per-post embeddings on CPU")
    parser.add_argument("--input-parquet", type=Path, default=Path("data/interim/posts_folds_ordinal.parquet"))
    parser.add_argument("--output-npy", type=Path, default=Path("data/interim/post_embeddings_minilm.npy"))
    parser.add_argument("--meta-json", type=Path, default=Path("data/interim/post_embeddings_minilm.json"))
    parser.add_argument("--model-name", type=str, default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--max-seq-length", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--no-normalize", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_parquet(args.input_parquet)
    if "row_id" not in df.columns:
        df = df.reset_index(drop=True)
        df["row_id"] = df.index.astype(int)

    emb = extract_post_embeddings(
        df=df,
        model_name=args.model_name,
        max_seq_length=args.max_seq_length,
        batch_size=args.batch_size,
        normalize=not args.no_normalize,
    )

    args.output_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output_npy, emb)

    meta = {
        "model_name": args.model_name,
        "max_seq_length": args.max_seq_length,
        "batch_size": args.batch_size,
        "normalized": not args.no_normalize,
        "shape": list(emb.shape),
        "dtype": str(emb.dtype),
        "n_users": int(df["user_id"].nunique()),
    }
    args.meta_json.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Saved embeddings to:", args.output_npy, "shape:", emb.shape)


if __name__ == "__main__":
    main()