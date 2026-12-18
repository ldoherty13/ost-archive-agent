"""Hybrid search: semantic similarity (pgvector) + hard SQL filters.

CLI (from repo root, venv active):
    python db\\search.py "late night drive music"
    python db\\search.py "chaotic and fun" --tag hyperpop --lang en
    python db\\search.py "calm background" --tag instrumental --tag calm --limit 5

Import:
    from search import search_tracks
"""
import argparse
import math
import os
import sys

from google import genai
from google.genai.types import EmbedContentConfig

from common import get_connection

MODEL = "gemini-embedding-001"
DIMS = 768

_client = None


def _get_client():
    global _client
    if _client is None:
        api_key = os.environ.get("GEMINI_API_KEY")
        if api_key:
            _client = genai.Client(api_key=api_key)
        else:
            _client = genai.Client(
                vertexai=True,
                project=os.environ["GOOGLE_CLOUD_PROJECT"],
                location=os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1"),
            )
    return _client


def embed_query(text: str):
    resp = _get_client().models.embed_content(
        model=MODEL,
        contents=[text],
        config=EmbedContentConfig(task_type="RETRIEVAL_QUERY", output_dimensionality=DIMS),
    )
    vec = list(resp.embeddings[0].values)
    norm = math.sqrt(sum(x * x for x in vec))
    return [x / norm for x in vec] if norm else vec


SQL = """
SELECT
  t.track_id,
  t.title,
  (SELECT string_agg(DISTINCT a.name, ', ')
     FROM track_artists ta JOIN artists a USING (artist_id)
    WHERE ta.track_id = t.track_id) AS artists,
  w.title AS work_title,
  (SELECT string_agg(g.name, ', ' ORDER BY g.name)
     FROM track_tags tt JOIN tags g USING (tag_id)
    WHERE tt.track_id = t.track_id) AS tags,
  1 - (e.embedding <=> %(q)s::vector) AS score
FROM track_embeddings e
JOIN tracks t USING (track_id)
LEFT JOIN works w USING (work_id)
WHERE
  -- must have ALL requested tags (skipped when no tags given)
  ( %(ntags)s = 0 OR (
      SELECT count(DISTINCT g.name)
        FROM track_tags tt JOIN tags g USING (tag_id)
       WHERE tt.track_id = t.track_id AND g.name = ANY(%(tags)s)
    ) = %(ntags)s )
  AND ( %(lang)s::text IS NULL OR EXISTS (
      SELECT 1 FROM track_languages l
       WHERE l.track_id = t.track_id AND l.language_code = %(lang)s::text ) )
  AND ( %(work_type)s::text IS NULL OR w.work_type = %(work_type)s::text )
ORDER BY e.embedding <=> %(q)s::vector
LIMIT %(limit)s
"""


def search_tracks(query, tags=None, language=None, work_type=None, limit=10, conn=None):
    """Return a list of dicts ranked by cosine similarity, after applying filters."""
    tags = list(dict.fromkeys(tags or []))
    vec = embed_query(query)
    literal = "[" + ",".join(f"{x:.8f}" for x in vec) + "]"
    own = conn is None
    conn = conn or get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(SQL, {
                "q": literal, "tags": tags, "ntags": len(tags),
                "lang": language, "work_type": work_type, "limit": limit,
            })
            cols = [d.name for d in cur.description]
            return [dict(zip(cols, r)) for r in cur.fetchall()]
    finally:
        if own:
            conn.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--tag", action="append", default=[], help="require this tag (repeatable)")
    ap.add_argument("--lang", help="require this language code, e.g. ja")
    ap.add_argument("--work-type", help="anime/game/album/single/other")
    ap.add_argument("--limit", type=int, default=10)
    args = ap.parse_args()

    results = search_tracks(args.query, args.tag, args.lang, args.work_type, args.limit)
    if not results:
        print("No results (filters may be too strict).")
        return 0
    for i, r in enumerate(results, 1):
        print(f"{i:>2}. {r['score']:.3f}  {r['title']}  --  {r['artists'] or '?'}")
        print(f"      {r['work_title'] or '-'} | {r['tags'] or '-'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
