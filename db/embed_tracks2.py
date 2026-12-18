"""Embed every track into track_embeddings using Vertex AI gemini-embedding-001 (768 dims).

Usage (from repo root, venv active):
    python db\\embed_tracks.py --show 3      # print 3 document texts, no API calls, no writes
    python db\\embed_tracks.py --limit 5     # embed only 5 tracks (smoke test)
    python db\\embed_tracks.py               # embed everything missing or out of date
    python db\\embed_tracks.py --force       # re-embed everything

Resumable: a track is skipped if it already has an embedding for this model
whose doc_text matches the current text. Each track is committed on its own.
"""
import argparse
import math
import os
import sys
import time

from google import genai
from google.genai.types import EmbedContentConfig

from common import get_connection

MODEL = "gemini-embedding-001"
DIMS = 768
MAX_RETRIES = 5

LANG_NAMES = {
    "en": "English", "ja": "Japanese", "ko": "Korean", "fr": "French",
    "es": "Spanish", "pt": "Portuguese", "de": "German", "zh": "Chinese",
    "it": "Italian", "ru": "Russian",
}

TRACKS_SQL = """
SELECT
  t.track_id,
  t.title,
  t.track_role,
  t.bpm,
  t.description,
  w.title      AS work_title,
  w.work_type  AS work_type,
  w.year       AS work_year,
  (SELECT string_agg(a.name || ' (' || ta.role || ')', '; ' ORDER BY ta.role, a.name)
     FROM track_artists ta JOIN artists a USING (artist_id)
    WHERE ta.track_id = t.track_id) AS artists,
  (SELECT string_agg(g.name, ', ' ORDER BY g.name)
     FROM track_tags tt JOIN tags g USING (tag_id)
    WHERE tt.track_id = t.track_id AND g.category = 'genre') AS genres,
  (SELECT string_agg(g.name, ', ' ORDER BY g.name)
     FROM track_tags tt JOIN tags g USING (tag_id)
    WHERE tt.track_id = t.track_id AND g.category = 'mood') AS moods,
  (SELECT string_agg(g.name, ', ' ORDER BY g.name)
     FROM track_tags tt JOIN tags g USING (tag_id)
    WHERE tt.track_id = t.track_id AND g.category NOT IN ('genre', 'mood')) AS other_tags,
  (SELECT string_agg(l.language_code, ',' ORDER BY l.language_code)
     FROM track_languages l WHERE l.track_id = t.track_id) AS languages,
  e.doc_text   AS existing_doc_text,
  e.model      AS existing_model
FROM tracks t
LEFT JOIN works w USING (work_id)
LEFT JOIN track_embeddings e ON e.track_id = t.track_id
ORDER BY t.track_id
"""


def build_doc_text(r: dict) -> str:
    lines = [f"Title: {r['title']}"]
    if r["artists"]:
        lines.append(f"Artists: {r['artists']}")
    if r["work_title"]:
        bits = [r["work_type"]] if r["work_type"] else []
        if r["work_year"]:
            bits.append(str(r["work_year"]))
        suffix = f" ({', '.join(bits)})" if bits else ""
        lines.append(f"From: {r['work_title']}{suffix}")
    if r["track_role"]:
        lines.append(f"Role: {r['track_role']}")
    if r["genres"]:
        lines.append(f"Genres: {r['genres']}")
    if r["moods"]:
        lines.append(f"Moods: {r['moods']}")
    if r["other_tags"]:
        lines.append(f"Tags: {r['other_tags']}")
    if r["languages"]:
        names = [LANG_NAMES.get(c, c) for c in r["languages"].split(",")]
        lines.append(f"Language: {', '.join(names)}")
    if r["bpm"]:
        lines.append(f"BPM: {r['bpm']}")
    lines.append(f"Description: {r['description']}")
    return "\n".join(lines)


def normalize(vec):
    # Truncated gemini-embedding-001 vectors are not unit length; normalize so
    # cosine / inner-product comparisons behave consistently.
    norm = math.sqrt(sum(x * x for x in vec))
    return [x / norm for x in vec] if norm else vec


def embed(client, text: str):
    for attempt in range(MAX_RETRIES):
        try:
            resp = client.models.embed_content(
                model=MODEL,
                contents=[text],
                config=EmbedContentConfig(
                    task_type="RETRIEVAL_DOCUMENT", output_dimensionality=DIMS
                ),
            )
            return normalize(list(resp.embeddings[0].values))
        except Exception as exc:  # rate limits / transient errors
            code = getattr(exc, "code", None)
            if code in (400, 401, 403, 404):
                # Permission, billing, or bad-request errors will not fix themselves.
                raise SystemExit(
                    f"Stopping: {type(exc).__name__} {code}: {exc}\n"
                    "Fix billing / credentials / model access, then rerun (it resumes)."
                )
            if attempt == MAX_RETRIES - 1:
                raise
            wait = 2 ** attempt
            print(f"  retry {attempt + 1}/{MAX_RETRIES} in {wait}s ({type(exc).__name__}: {exc})")
            time.sleep(wait)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", type=int, metavar="N", help="print N document texts and exit")
    ap.add_argument("--limit", type=int, help="embed at most N tracks")
    ap.add_argument("--force", action="store_true", help="re-embed even if up to date")
    args = ap.parse_args()

    conn = get_connection()
    with conn.cursor() as cur:
        cur.execute(TRACKS_SQL)
        cols = [d.name for d in cur.description]
        rows = [dict(zip(cols, row)) for row in cur.fetchall()]

    if args.show:
        for r in rows[: args.show]:
            print(f"--- track {r['track_id']} ---")
            print(build_doc_text(r))
            print()
        return 0

    todo = []
    for r in rows:
        text = build_doc_text(r)
        up_to_date = r["existing_model"] == MODEL and r["existing_doc_text"] == text
        if args.force or not up_to_date:
            todo.append((r["track_id"], r["title"], text))
    if args.limit:
        todo = todo[: args.limit]

    print(f"{len(rows)} tracks total, {len(todo)} to embed with {MODEL} ({DIMS} dims).")
    if not todo:
        return 0

    api_key = os.environ.get("GEMINI_API_KEY")
    if api_key:
        print("Using Gemini API key (GEMINI_API_KEY).")
        client = genai.Client(api_key=api_key)
    else:
        print("Using Vertex AI (application default credentials).")
        client = genai.Client(
            vertexai=True,
            project=os.environ["GOOGLE_CLOUD_PROJECT"],
            location=os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1"),
        )

    done = 0
    for track_id, title, text in todo:
        vec = embed(client, text)
        literal = "[" + ",".join(f"{x:.8f}" for x in vec) + "]"
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO track_embeddings (track_id, embedding, model, doc_text)
                VALUES (%s, %s::vector, %s, %s)
                ON CONFLICT (track_id) DO UPDATE
                  SET embedding = EXCLUDED.embedding,
                      model = EXCLUDED.model,
                      doc_text = EXCLUDED.doc_text
                """,
                (track_id, literal, MODEL, text),
            )
        conn.commit()
        done += 1
        print(f"[{done}/{len(todo)}] {title}")

    print(f"Done. Embedded {done} tracks.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
