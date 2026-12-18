"""MCP server #1: the OST catalog.

Exposes the catalog database and hybrid search as tools an agent can call.
Transport: stdio (default). IMPORTANT: never print() to stdout in this file,
because stdout carries the MCP protocol. Log to stderr instead.

Run the Inspector (repo root, venv active):
    npx @modelcontextprotocol/inspector python mcp_servers/catalog_server.py
"""
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "db"))

try:  # mcp >= 2
    from mcp.server.mcpserver import MCPServer  # noqa: E402
    from mcp.server.mcpserver.exceptions import ToolError  # noqa: E402
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as MCPServer  # noqa: E402
    from mcp.server.fastmcp.exceptions import ToolError  # noqa: E402
from psycopg.rows import dict_row  # noqa: E402

from common import get_connection  # noqa: E402
from search import search_tracks as _search_tracks  # noqa: E402

logging.basicConfig(level=logging.INFO, stream=sys.stderr)
log = logging.getLogger("catalog_server")

mcp = MCPServer("ost-catalog")

MAX_LIMIT = 25


def _clamp(limit: int) -> int:
    return max(1, min(int(limit), MAX_LIMIT))


def _valid_tags(conn) -> dict:
    with conn.cursor() as cur:
        cur.execute("SELECT name, category FROM tags ORDER BY category, name")
        return {name: cat for name, cat in cur.fetchall()}


@mcp.tool()
def search_tracks(
    query: str,
    tags: list[str] | None = None,
    language: str | None = None,
    work_type: str | None = None,
    limit: int = 10,
) -> list[dict]:
    """Semantic search over the music catalog, with optional hard filters.

    Use this for vibe or description queries such as "chaotic hyperpop" or
    "calm music for late-night work". Results are ranked by meaning.

    Args:
        query: Natural-language description of the music wanted.
        tags: Only return tracks that have ALL of these tags. Use list_tags to
            see valid names (e.g. "hyperpop", "dreamy", "instrumental").
        language: Two or three letter language code of the lyrics, e.g. "ja", "en", "ko".
        work_type: One of anime, game, album, single, other.
        limit: Number of results, 1 to 25 (default 10).
    """
    if not query or not query.strip():
        raise ToolError("query must not be empty")
    if work_type and work_type not in {"anime", "game", "album", "single", "other"}:
        raise ToolError("work_type must be one of: anime, game, album, single, other")
    conn = get_connection()
    try:
        if tags:
            valid = _valid_tags(conn)
            unknown = [t for t in tags if t not in valid]
            if unknown:
                raise ToolError(
                    f"Unknown tags: {unknown}. Call list_tags to see valid tag names."
                )
        results = _search_tracks(
            query.strip(), tags=tags, language=language, work_type=work_type,
            limit=_clamp(limit), conn=conn,
        )
    finally:
        conn.close()
    for r in results:
        r["score"] = round(float(r["score"]), 4)
    return results


@mcp.tool()
def get_track(track_id: int) -> dict:
    """Get full details for one track: artists with roles, work, tags, languages,
    BPM, description and listen link. Use a track_id returned by search_tracks."""
    conn = get_connection()
    try:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                SELECT t.track_id, t.title, t.track_role, t.bpm, t.description, t.listen_url,
                       w.title AS work_title, w.work_type, w.year AS work_year
                FROM tracks t LEFT JOIN works w USING (work_id)
                WHERE t.track_id = %s
                """,
                (track_id,),
            )
            track = cur.fetchone()
            if not track:
                raise ToolError(f"No track with track_id={track_id}")
            cur.execute(
                """
                SELECT a.name, ta.role FROM track_artists ta
                JOIN artists a USING (artist_id)
                WHERE ta.track_id = %s ORDER BY ta.role, a.name
                """,
                (track_id,),
            )
            track["artists"] = list(cur.fetchall())
            cur.execute(
                """
                SELECT g.name, g.category FROM track_tags tt
                JOIN tags g USING (tag_id)
                WHERE tt.track_id = %s ORDER BY g.category, g.name
                """,
                (track_id,),
            )
            track["tags"] = list(cur.fetchall())
            cur.execute(
                "SELECT language_code FROM track_languages WHERE track_id = %s ORDER BY 1",
                (track_id,),
            )
            track["languages"] = [r["language_code"] for r in cur.fetchall()]
            return track
    finally:
        conn.close()


@mcp.tool()
def find_similar_tracks(track_id: int, limit: int = 5) -> list[dict]:
    """Find tracks most similar in meaning to a given track, using stored embeddings.
    Good for "more like this". The input track itself is excluded."""
    conn = get_connection()
    try:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                SELECT t.track_id, t.title,
                       (SELECT string_agg(DISTINCT a.name, ', ')
                          FROM track_artists ta JOIN artists a USING (artist_id)
                         WHERE ta.track_id = t.track_id) AS artists,
                       1 - (e.embedding <=> src.embedding) AS score
                FROM track_embeddings e
                JOIN tracks t USING (track_id)
                CROSS JOIN (SELECT embedding FROM track_embeddings WHERE track_id = %s) src
                WHERE e.track_id <> %s
                ORDER BY e.embedding <=> src.embedding
                LIMIT %s
                """,
                (track_id, track_id, _clamp(limit)),
            )
            rows = list(cur.fetchall())
            if not rows:
                raise ToolError(
                    f"No similar tracks: track_id={track_id} may not exist or has no embedding"
                )
            for r in rows:
                r["score"] = round(float(r["score"]), 4)
            return rows
    finally:
        conn.close()


@mcp.tool()
def list_tags(category: str | None = None) -> list[dict]:
    """List valid tags with how many tracks use each. Call this before filtering
    by tags. category is optional: genre, mood, era or other."""
    conn = get_connection()
    try:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                SELECT g.name, g.category, count(tt.track_id) AS tracks
                FROM tags g LEFT JOIN track_tags tt USING (tag_id)
                WHERE (%s::text IS NULL OR g.category = %s::text)
                GROUP BY g.name, g.category
                ORDER BY g.category, tracks DESC, g.name
                """,
                (category, category),
            )
            return list(cur.fetchall())
    finally:
        conn.close()


if __name__ == "__main__":
    log.info("Starting ost-catalog MCP server (stdio)")
    mcp.run()
