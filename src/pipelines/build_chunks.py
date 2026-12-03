from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd


def split_words_with_overlap(text: str, chunk_words: int, overlap_words: int) -> list[str]:
    words = str(text).split()
    if len(words) <= chunk_words:
        return [" ".join(words)]
    step = max(chunk_words - overlap_words, 1)
    chunks: list[str] = []
    for start in range(0, len(words), step):
        part = words[start : start + chunk_words]
        if not part:
            break
        chunks.append(" ".join(part))
        if start + chunk_words >= len(words):
            break
    return chunks


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Split long posts into overlapping word chunks")
    parser.add_argument("--input-parquet", type=Path, default=Path("data/interim/posts_folds_ordinal.parquet"))
    parser.add_argument("--output-parquet", type=Path, default=Path("data/interim/posts_chunks_ordinal.parquet"))
    parser.add_argument("--chunk-words", type=int, default=200)
    parser.add_argument("--overlap-words", type=int, default=35)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_parquet(args.input_parquet)
    rows: list[dict[str, object]] = []

    for row in df.itertuples(index=False):
        chunks = split_words_with_overlap(row.text, args.chunk_words, args.overlap_words)
        for chunk_idx, chunk_text in enumerate(chunks):
            rows.append(
                {
                    "user_id": row.user_id,
                    "post_idx": int(row.post_idx),
                    "chunk_idx": int(chunk_idx),
                    "fold": int(row.fold),
                    "ordinal_label": int(row.ordinal_label),
                    "text": chunk_text,
                }
            )

    out_df = pd.DataFrame(rows)
    out_df.insert(0, "row_id", range(len(out_df)))
    args.output_parquet.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(args.output_parquet, index=False)
    print(f"Posts originales: {len(df)} -> Fragmentos generados: {len(out_df)}")


if __name__ == "__main__":
    main()