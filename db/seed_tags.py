"""Load data/tags.csv into the tags table. Safe to rerun (upserts by name).

Usage (from the repo root, with the venv active):
    python db/seed_tags.py
"""

import csv
import re
import sys
from collections import Counter
from pathlib import Path

from common import REPO_ROOT, get_connection

TAGS_CSV = REPO_ROOT / "data" / "tags.csv"
ALLOWED_CATEGORIES = {"genre", "mood", "era", "other"}  # must match the tags table CHECK
NAME_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")  # lowercase, hyphen-separated


def read_tags(path: Path) -> tuple[list[tuple[str, str]], list[str]]:
    """Return (rows, errors). Each row is (name, category)."""
    rows: list[tuple[str, str]] = []
    errors: list[str] = []
    seen: set[str] = set()

    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or {"name", "category"} - set(reader.fieldnames):
            raise SystemExit("tags.csv must have the header: name,category")

        for line_no, row in enumerate(reader, start=2):
            name = (row.get("name") or "").strip()
            category = (row.get("category") or "").strip()

            if not name:
                errors.append(f"line {line_no}: empty tag name")
                continue
            if not NAME_RE.match(name):
                errors.append(
                    f"line {line_no}: '{name}' must be lowercase letters/digits "
                    "separated by single hyphens"
                )
            if category not in ALLOWED_CATEGORIES:
                errors.append(
                    f"line {line_no}: '{name}' has invalid category '{category}' "
                    f"(allowed: {', '.join(sorted(ALLOWED_CATEGORIES))})"
                )
            if name in seen:
                errors.append(f"line {line_no}: duplicate tag '{name}'")
            seen.add(name)
            rows.append((name, category))

    return rows, errors


def main() -> int:
    rows, errors = read_tags(TAGS_CSV)
    if errors:
        print("Tag file has problems:")
        for e in errors:
            print(f"  - {e}")
        return 1

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO tags (name, category)
                VALUES (%s, %s)
                ON CONFLICT (name) DO UPDATE SET category = EXCLUDED.category
                """,
                rows,
            )
        conn.commit()

    counts = Counter(category for _, category in rows)
    summary = ", ".join(f"{n} {c}" for c, n in sorted(counts.items()))
    print(f"Seeded {len(rows)} tags ({summary}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
