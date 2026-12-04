from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

ORDINAL_LABELS: list[str] = [
    "Supportive",
    "Indicator",
    "Ideation",
    "Behavior",
    "Attempt",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect OOF score distributions and class error patterns")
    parser.add_argument("--oof-npz", type=Path, required=True)
    parser.add_argument("--input-parquet", type=Path, required=True)
    parser.add_argument("--report-out", type=Path, required=True)
    parser.add_argument("--top-k-errors", type=int, default=15)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = np.load(args.oof_npz, allow_pickle=True)
    oof_probs = data["oof_probs"].astype(np.float64)
    y_true = data["y_true"].astype(int)
    folds = data["folds"].astype(int)
    users = [str(u) for u in data["users"].tolist()]

    class_vals = np.arange(oof_probs.shape[1], dtype=np.float64)
    expected_scores = oof_probs @ class_vals

    df = pd.read_parquet(args.input_parquet)
    df["user_id"] = df["user_id"].astype(str)
    user_meta = (
        df.groupby("user_id", as_index=True)
        .agg(
            n_chunks=("text", "count"),
            n_posts=("post_idx", "nunique") if "post_idx" in df.columns else ("text", "count"),
            avg_words=("text", lambda s: float(np.mean([len(str(x).split()) for x in s]))),
            first_chunk_snippet=("text", lambda s: str(s.iloc[0])[:180].replace("\n", " ")),
        )
    )

    score_summary: dict[str, dict[str, Any]] = {}
    for idx, label in enumerate(ORDINAL_LABELS):
        m = y_true == idx
        sc = expected_scores[m]
        n_ch = user_meta.reindex(np.array(users)[m])["n_chunks"].fillna(0).to_numpy()
        score_summary[label] = {
            "count": int(m.sum()),
            "score_min": round(float(np.min(sc)), 4),
            "score_p25": round(float(np.percentile(sc, 25)), 4),
            "score_median": round(float(np.median(sc)), 4),
            "score_mean": round(float(np.mean(sc)), 4),
            "score_p75": round(float(np.percentile(sc, 75)), 4),
            "score_p90": round(float(np.percentile(sc, 90)), 4),
            "score_max": round(float(np.max(sc)), 4),
            "median_chunks": round(float(np.median(n_ch)), 1),
            "mean_chunks": round(float(np.mean(n_ch)), 1),
        }

    attempt_indices = np.where(y_true == 4)[0]
    attempt_rows: list[dict[str, Any]] = []
    for i in attempt_indices:
        uid = users[i]
        meta_row = user_meta.loc[uid] if uid in user_meta.index else None
        attempt_rows.append(
            {
                "user_id": uid,
                "fold": int(folds[i]),
                "expected_score": round(float(expected_scores[i]), 4),
                "probs": [round(float(p), 4) for p in oof_probs[i].tolist()],
                "n_chunks": int(meta_row["n_chunks"]) if meta_row is not None else -1,
                "n_posts": int(meta_row["n_posts"]) if meta_row is not None else -1,
                "snippet": str(meta_row["first_chunk_snippet"]) if meta_row is not None else "",
            }
        )

    attempt_rows_sorted = sorted(attempt_rows, key=lambda r: r["expected_score"])

    report = {
        "score_distribution_by_true_class": score_summary,
        "attempt_lowest_scores": attempt_rows_sorted[: args.top_k_errors],
        "attempt_highest_scores": list(reversed(attempt_rows_sorted[-args.top_k_errors :])),
    }

    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== DISTRIBUCION DE EXPECTED_SCORES POR CLASE REAL ===")
    header = f"{'Clase':<12} | {'N':>3} | {'P25':>6} | {'Mediana':>7} | {'Media':>6} | {'P75':>6} | {'P90':>6} | {'Max':>6} | {'Chunks(med)':>11}"
    print(header)
    print("-" * len(header))
    for label in ORDINAL_LABELS:
        s = score_summary[label]
        print(
            f"{label:<12} | {s['count']:>3} | {s['score_p25']:>6.3f} | {s['score_median']:>7.3f} | "
            f"{s['score_mean']:>6.3f} | {s['score_p75']:>6.3f} | {s['score_p90']:>6.3f} | {s['score_max']:>6.3f} | {s['median_chunks']:>11.1f}"
        )

    print("\n=== ATTEMPT: 10 USUARIOS CON SCORE MAS BAJO (FALSOS NEGATIVOS DUROS) ===")
    for r in attempt_rows_sorted[:10]:
        print(
            f"user={r['user_id']} | fold={r['fold']} | score={r['expected_score']:.3f} | "
            f"chunks={r['n_chunks']} | probs={r['probs']}"
        )

    print("\n=== ATTEMPT: 10 USUARIOS CON SCORE MAS ALTO ===")
    for r in reversed(attempt_rows_sorted[-10:]):
        print(
            f"user={r['user_id']} | fold={r['fold']} | score={r['expected_score']:.3f} | "
            f"chunks={r['n_chunks']} | probs={r['probs']}"
        )


if __name__ == "__main__":
    main()