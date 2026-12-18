"""Validate data/tracks.csv and load it into the database.

All rows are validated first. If ANY row has a problem, nothing is loaded and
every problem is printed with its CSV line number. Rerunning is safe: tracks
that already exist (same title + work + first artist) are skipped.

Usage (from the repo root, with the venv active):
    python db/ingest_tracks.py --dry-run     # validate only
    python db/ingest_tracks.py               # validate and load
    python db/ingest_tracks.py path/to/other.csv
"""

import argparse
import csv
import re
import sys
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, ValidationError, field_validator, model_validator

from common import REPO_ROOT, get_connection

DEFAULT_CSV = REPO_ROOT / "data" / "tracks.csv"

# These must match the CHECK constraints in db/schema.sql.
WORK_TYPES = {"anime", "game", "album", "single", "other"}
TRACK_ROLES = {"opening", "ending", "ost", "insert", "single"}
ARTIST_ROLES = {"performer", "producer", "vocalist", "composer"}
LANG_RE = re.compile(r"^[a-z]{2,3}$")

PLACEHOLDER_TEXT = "placeholder"  # descriptions equal to this (any case) are rejected
WRAPPING_QUOTES = {'"', "\u201c", "\u201d"}  # straight and curly double quotes

REQUIRED_COLUMNS = {"title", "artists", "tags", "description"}
KNOWN_COLUMNS = REQUIRED_COLUMNS | {
    "work_title",
    "work_type",
    "work_year",
    "track_role",
    "languages",
    "bpm",
    "listen_url",
}


# --------------------------------------------------------------------------
# Validation models
# --------------------------------------------------------------------------


class ArtistCredit(BaseModel):
    name: str
    role: str

    @field_validator("role")
    @classmethod
    def check_role(cls, v: str) -> str:
        if v not in ARTIST_ROLES:
            raise ValueError(f"artist role '{v}' must be one of {sorted(ARTIST_ROLES)}")
        return v


class TrackRow(BaseModel):
    title: str
    work_title: Optional[str] = None
    work_type: Optional[str] = None
    work_year: Optional[int] = None
    track_role: Optional[str] = None
    artists: list[ArtistCredit]
    tags: list[str]
    languages: list[str] = []
    bpm: Optional[int] = None
    description: str
    listen_url: Optional[str] = None

    @field_validator("title", "description")
    @classmethod
    def not_blank(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("must not be blank")
        return v

    @field_validator("work_type")
    @classmethod
    def check_work_type(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and v not in WORK_TYPES:
            raise ValueError(f"'{v}' must be one of {sorted(WORK_TYPES)}")
        return v

    @field_validator("track_role")
    @classmethod
    def check_track_role(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and v not in TRACK_ROLES:
            raise ValueError(f"'{v}' must be one of {sorted(TRACK_ROLES)}")
        return v

    @field_validator("work_year")
    @classmethod
    def check_year(cls, v: Optional[int]) -> Optional[int]:
        if v is not None and not 1900 <= v <= 2100:
            raise ValueError("must be between 1900 and 2100")
        return v

    @field_validator("bpm")
    @classmethod
    def check_bpm(cls, v: Optional[int]) -> Optional[int]:
        if v is not None and not 30 <= v <= 300:
            raise ValueError("must be between 30 and 300")
        return v

    @field_validator("artists")
    @classmethod
    def need_artist(cls, v: list[ArtistCredit]) -> list[ArtistCredit]:
        if not v:
            raise ValueError("at least one artist is required")
        return v

    @field_validator("tags")
    @classmethod
    def need_tag(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("at least one tag is required")
        return list(dict.fromkeys(v))  # drop duplicates, keep order

    @field_validator("languages")
    @classmethod
    def check_languages(cls, v: list[str]) -> list[str]:
        for code in v:
            if not LANG_RE.match(code):
                raise ValueError(
                    f"language code '{code}' must be 2-3 lowercase letters (e.g. ja, en)"
                )
        return list(dict.fromkeys(v))

    @model_validator(mode="after")
    def check_work_fields(self) -> "TrackRow":
        if self.work_title and not self.work_type:
            raise ValueError("work_type is required when work_title is set")
        if self.work_type and not self.work_title:
            raise ValueError("work_title is required when work_type is set")
        if self.work_year and not self.work_title:
            raise ValueError("work_year needs a work_title")
        return self


# --------------------------------------------------------------------------
# CSV parsing
# --------------------------------------------------------------------------


def split_list(value: str) -> list[str]:
    return [part.strip() for part in value.split(";") if part.strip()]


def parse_artists(value: str) -> list[dict]:
    credits = []
    for entry in split_list(value):
        if entry.count("|") != 1:
            raise ValueError(f"artist entry '{entry}' must look like Name|role")
        name, role = (p.strip() for p in entry.split("|"))
        if not name:
            raise ValueError(f"artist entry '{entry}' has an empty name")
        credits.append({"name": name, "role": role})
    return credits


def strip_wrapping_quotes(value: str) -> str:
    """Remove quote characters that wrap the whole text, e.g. "text" -> text.

    Only strips when the text both starts AND ends with a quote, so a quote
    inside a description (or at just one end) is left alone.
    """
    value = value.strip()
    while len(value) >= 2 and value[0] in WRAPPING_QUOTES and value[-1] in WRAPPING_QUOTES:
        value = value[1:-1].strip()
    return value


def blank_to_none(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    value = value.strip()
    return value or None


def parse_row(raw: dict[str, str]) -> TrackRow:
    """Turn one CSV row into a validated TrackRow. Raises ValueError/ValidationError."""
    return TrackRow(
        title=raw.get("title") or "",
        work_title=blank_to_none(raw.get("work_title")),
        work_type=blank_to_none(raw.get("work_type")),
        work_year=blank_to_none(raw.get("work_year")),
        track_role=blank_to_none(raw.get("track_role")),
        artists=parse_artists(raw.get("artists") or ""),
        tags=split_list(raw.get("tags") or ""),
        languages=split_list(raw.get("languages") or ""),
        bpm=blank_to_none(raw.get("bpm")),
        description=strip_wrapping_quotes(raw.get("description") or ""),
        listen_url=blank_to_none(raw.get("listen_url")),
    )


def format_validation_error(err: ValidationError) -> str:
    parts = []
    for e in err.errors():
        field = ".".join(str(p) for p in e["loc"]) or "row"
        msg = e["msg"].removeprefix("Value error, ")
        parts.append(f"{field}: {msg}")
    return "; ".join(parts)


def read_and_validate(path: Path) -> tuple[list[tuple[int, TrackRow]], list[str]]:
    """Return ([(line_no, TrackRow)], errors)."""
    valid: list[tuple[int, TrackRow]] = []
    errors: list[str] = []

    with open(path, newline="", encoding="utf-8-sig") as f:  # utf-8-sig strips Excel's BOM
        reader = csv.DictReader(f)
        columns = set(reader.fieldnames or [])
        missing = REQUIRED_COLUMNS - columns
        if missing:
            raise SystemExit(f"CSV is missing required columns: {sorted(missing)}")
        unknown = columns - KNOWN_COLUMNS
        if unknown:
            print(f"Warning: ignoring unknown columns: {sorted(unknown)}")

        for line_no, raw in enumerate(reader, start=2):  # line 1 is the header
            if not any((v or "").strip() for v in raw.values()):
                continue  # skip fully blank lines
            try:
                valid.append((line_no, parse_row(raw)))
            except ValidationError as err:
                errors.append(f"line {line_no}: {format_validation_error(err)}")
            except ValueError as err:
                errors.append(f"line {line_no}: {err}")

    return valid, errors


# --------------------------------------------------------------------------
# Database operations
# --------------------------------------------------------------------------


def fetch_valid_tags(cur) -> set[str]:
    cur.execute("SELECT name FROM tags")
    return {row[0] for row in cur.fetchall()}


def check_tags_exist(
    rows: list[tuple[int, TrackRow]], valid_tags: set[str]
) -> list[str]:
    errors = []
    for line_no, row in rows:
        unknown = [t for t in row.tags if t not in valid_tags]
        if unknown:
            errors.append(
                f"line {line_no}: unknown tag(s) {unknown} "
                "(add to data/tags.csv and run seed_tags.py, or fix the typo)"
            )
    return errors


def check_no_placeholders(rows: list[tuple[int, TrackRow]]) -> list[str]:
    """Flag rows whose description is still the PLACEHOLDER stand-in."""
    return [
        f"line {line_no}: description is still PLACEHOLDER (write a real description, "
        "or pass --allow-placeholder for testing only)"
        for line_no, row in rows
        if row.description.strip().lower() == PLACEHOLDER_TEXT
    ]


def upsert_work(cur, title: str, work_type: str, year: Optional[int]) -> int:
    cur.execute(
        """
        INSERT INTO works (title, work_type, year)
        VALUES (%s, %s, %s)
        ON CONFLICT (title, work_type)
        DO UPDATE SET year = COALESCE(works.year, EXCLUDED.year)
        RETURNING work_id
        """,
        (title, work_type, year),
    )
    return cur.fetchone()[0]


def get_or_create_artist(cur, name: str) -> int:
    """Match an existing artist by name (case-insensitive) or create one.

    Limitation: two different artists with the same name will be merged into
    one row. Fixing that is part of the entity-resolution work in Assignment 4.
    """
    cur.execute(
        "SELECT artist_id FROM artists WHERE lower(name) = lower(%s) "
        "ORDER BY artist_id LIMIT 1",
        (name,),
    )
    found = cur.fetchone()
    if found:
        return found[0]
    cur.execute("INSERT INTO artists (name) VALUES (%s) RETURNING artist_id", (name,))
    return cur.fetchone()[0]


def track_exists(cur, title: str, work_id: Optional[int], first_artist_id: int) -> bool:
    cur.execute(
        """
        SELECT 1
        FROM tracks t
        JOIN track_artists ta ON ta.track_id = t.track_id
        WHERE lower(t.title) = lower(%s)
          AND t.work_id IS NOT DISTINCT FROM %s
          AND ta.artist_id = %s
        LIMIT 1
        """,
        (title, work_id, first_artist_id),
    )
    return cur.fetchone() is not None


def insert_track(cur, row: TrackRow) -> bool:
    """Insert one track and its links. Returns False if it already existed."""
    work_id = None
    if row.work_title:
        work_id = upsert_work(cur, row.work_title, row.work_type, row.work_year)

    artist_ids = [(get_or_create_artist(cur, c.name), c.role) for c in row.artists]

    if track_exists(cur, row.title, work_id, artist_ids[0][0]):
        return False

    cur.execute(
        """
        INSERT INTO tracks (title, work_id, track_role, bpm, description, listen_url)
        VALUES (%s, %s, %s, %s, %s, %s)
        RETURNING track_id
        """,
        (row.title, work_id, row.track_role, row.bpm, row.description, row.listen_url),
    )
    track_id = cur.fetchone()[0]

    cur.executemany(
        "INSERT INTO track_artists (track_id, artist_id, role) VALUES (%s, %s, %s) "
        "ON CONFLICT DO NOTHING",
        [(track_id, artist_id, role) for artist_id, role in artist_ids],
    )
    cur.execute(
        "INSERT INTO track_tags (track_id, tag_id) "
        "SELECT %s, tag_id FROM tags WHERE name = ANY(%s) ON CONFLICT DO NOTHING",
        (track_id, row.tags),
    )
    if row.languages:
        cur.executemany(
            "INSERT INTO track_languages (track_id, language_code) VALUES (%s, %s) "
            "ON CONFLICT DO NOTHING",
            [(track_id, code) for code in row.languages],
        )
    return True


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate and load tracks.csv")
    parser.add_argument("csv_path", nargs="?", type=Path, default=DEFAULT_CSV)
    parser.add_argument(
        "--dry-run", action="store_true", help="validate only; do not write to the database"
    )
    parser.add_argument(
        "--allow-placeholder",
        action="store_true",
        help="testing only: allow rows whose description is still PLACEHOLDER",
    )
    args = parser.parse_args()

    if not args.csv_path.exists():
        print(f"File not found: {args.csv_path}")
        return 1

    rows, errors = read_and_validate(args.csv_path)
    if not args.allow_placeholder:
        errors += check_no_placeholders(rows)

    with get_connection() as conn:
        with conn.cursor() as cur:
            errors += check_tags_exist(rows, fetch_valid_tags(cur))

            if errors:
                print(f"Found {len(errors)} problem(s). Nothing was loaded:")
                for e in sorted(errors, key=lambda s: int(s.split(":")[0].split()[1])):
                    print(f"  - {e}")
                return 1

            if args.dry_run:
                print(f"OK: {len(rows)} row(s) are valid. (dry run, nothing loaded)")
                return 0

            inserted = skipped = 0
            for _, row in rows:
                if insert_track(cur, row):
                    inserted += 1
                else:
                    skipped += 1
        conn.commit()  # all-or-nothing: any exception above rolls everything back

    print(f"Loaded {inserted} new track(s); skipped {skipped} already present.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
