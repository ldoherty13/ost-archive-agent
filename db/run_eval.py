"""Score hybrid search against tests/eval_queries.csv.

CSV columns: query, tags, lang, expected_titles
  tags            semicolon-separated tag filters (optional)
  lang            language code filter (optional)
  expected_titles semicolon-separated exact track titles that should rank well

Usage (repo root, venv active):
    python db\\run_eval.py
    python db\\run_eval.py --k 5 --verbose
"""
import argparse
import csv
import sys

from common import REPO_ROOT, get_connection
from search import search_tracks

EVAL_PATH = REPO_ROOT / "tests" / "eval_queries.csv"


def split(s):
    return [x.strip() for x in (s or "").split(";") if x.strip()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--verbose", action="store_true", help="show top results for every query")
    args = ap.parse_args()

    with open(EVAL_PATH, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    conn = get_connection()
    with conn.cursor() as cur:
        cur.execute("SELECT lower(title) FROM tracks")
        known = {r[0] for r in cur.fetchall()}

    hits = 0
    rr_sum = 0.0
    recall_sum = 0.0
    print(f"{len(rows)} queries, k={args.k}\n")
    for row in rows:
        expected = split(row["expected_titles"])
        missing = [t for t in expected if t.lower() not in known]
        if missing:
            print(f"  WARNING: expected title not in DB: {missing}")
        exp_set = {t.lower() for t in expected}
        results = search_tracks(
            row["query"], tags=split(row.get("tags")), language=(row.get("lang") or None),
            limit=max(args.k, 10), conn=conn,
        )
        titles = [r["title"].lower() for r in results]
        ranks = [i + 1 for i, t in enumerate(titles) if t in exp_set]
        first = ranks[0] if ranks else None
        hit = first is not None and first <= args.k
        found_in_k = len([r for r in ranks if r <= args.k])
        hits += hit
        rr_sum += (1 / first) if first else 0
        recall_sum += found_in_k / len(exp_set) if exp_set else 0
        mark = "OK  " if hit else "MISS"
        print(f"{mark} first-rank={first or '-':>3}  {row['query']}")
        if args.verbose or not hit:
            for i, r in enumerate(results[: args.k], 1):
                star = "*" if r["title"].lower() in exp_set else " "
                print(f"        {i}{star} {r['title']}  ({r['score']:.3f})")

    n = len(rows)
    print(f"\nhit@{args.k}:    {hits}/{n} = {hits / n:.0%}")
    print(f"recall@{args.k}: {recall_sum / n:.2f}")
    print(f"MRR:         {rr_sum / n:.2f}")
    conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
