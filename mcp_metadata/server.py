"""MCP server #2: external music metadata (MusicBrainz) + data mapping + entity resolution.

Tools:
  lookup_artist       search MusicBrainz for an artist
  lookup_recording    search MusicBrainz for a recording (song)
  suggest_catalog_row map a MusicBrainz recording onto this project's catalog fields
  resolve_artist      match a name against artists already in the local DB + MusicBrainz

Rules of the MusicBrainz API that this file enforces:
  * at most ~1 request per second (global throttle below)
  * a meaningful User-Agent with contact info (set MUSICBRAINZ_USER_AGENT in .env)

stdio transport: never print() to stdout. Log to stderr.

Run the Inspector (repo root, venv active):
    npx @modelcontextprotocol/inspector python mcp_metadata/server.py
"""
import difflib
import logging
import os
import re
import sys
import threading
import time
import unicodedata
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "db"))

import httpx  # noqa: E402

try:  # mcp >= 2
    from mcp.server.mcpserver import MCPServer  # noqa: E402
    from mcp.server.mcpserver.exceptions import ToolError  # noqa: E402
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as MCPServer  # noqa: E402
    from mcp.server.fastmcp.exceptions import ToolError  # noqa: E402

from common import get_connection  # noqa: E402  (also loads .env)

logging.basicConfig(level=logging.INFO, stream=sys.stderr)
log = logging.getLogger("metadata_server")

mcp = MCPServer("ost-metadata")

BASE_URL = "https://musicbrainz.org/ws/2"
MIN_INTERVAL = 1.2  # seconds between requests; MusicBrainz asks for <= 1 per second
MAX_ATTEMPTS = 4
TIMEOUT = 15.0

_lock = threading.Lock()
_last_call = 0.0
_cache: dict = {}


def _user_agent() -> str:
    ua = os.environ.get("MUSICBRAINZ_USER_AGENT", "").strip()
    if not ua or "example.com" in ua:
        raise ToolError(
            "Set MUSICBRAINZ_USER_AGENT in .env to something like "
            "'OSTArchiveAgent/0.1 ( your-email@domain.com )'. "
            "MusicBrainz requires a real contact in the User-Agent."
        )
    return ua


def _mb_get(path: str, params: dict) -> dict:
    """Throttled, cached GET against the MusicBrainz web service."""
    global _last_call
    params = {**params, "fmt": "json"}
    key = (path, tuple(sorted(params.items())))
    if key in _cache:
        return _cache[key]
    headers = {"User-Agent": _user_agent(), "Accept": "application/json"}
    resp = None
    with _lock:
        for attempt in range(MAX_ATTEMPTS):
            wait = MIN_INTERVAL - (time.monotonic() - _last_call)
            if wait > 0:
                time.sleep(wait)
            try:
                resp = httpx.get(
                    f"{BASE_URL}/{path}", params=params, headers=headers, timeout=TIMEOUT
                )
            except httpx.HTTPError as exc:
                raise ToolError(f"Could not reach MusicBrainz: {type(exc).__name__}") from exc
            finally:
                _last_call = time.monotonic()
            if resp.status_code != 503:
                break
            # Rate limited: back off (honour Retry-After if given) and try again.
            retry_after = resp.headers.get("Retry-After", "")
            suggested = float(retry_after) if retry_after.replace(".", "", 1).isdigit() else 0.0
            delay = max(suggested, 2.0 * (attempt + 1))
            delay = min(delay, 10.0)
            log.warning("MusicBrainz 503 (attempt %d/%d), backing off %.1fs", attempt + 1, MAX_ATTEMPTS, delay)
            if attempt < MAX_ATTEMPTS - 1:
                time.sleep(delay)
    if resp.status_code == 503:
        raise ToolError(
            "MusicBrainz returned 503 even after retries "
            f"(server said: {resp.text[:100]!r}). This is usually MusicBrainz being busy; "
            "wait a few minutes and retry. If it persists, check MUSICBRAINZ_USER_AGENT."
        )
    if resp.status_code >= 400:
        raise ToolError(f"MusicBrainz returned HTTP {resp.status_code}")
    try:
        data = resp.json()
    except ValueError as exc:
        raise ToolError(f"MusicBrainz returned a non-JSON response: {resp.text[:120]!r}") from exc
    _cache[key] = data
    return data


def _q(s: str) -> str:
    """Quote a value for a Lucene phrase query."""
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def normalize_name(name: str) -> str:
    """Canonical form for comparing artist names across spellings.

    Case-folds, drops punctuation/spaces, and removes accents from Latin letters
    (so 'Kōsaki' == 'Kosaki'). Accents on non-Latin scripts are kept, because for
    Japanese kana the combining marks (dakuten) change the letter itself.
    """
    s = unicodedata.normalize("NFKD", name).casefold()
    kept = []
    for ch in s:
        if unicodedata.combining(ch) and kept and ord(kept[-1]) < 0x250:
            continue  # accent on a Latin letter: drop it
        kept.append(ch)
    s = unicodedata.normalize("NFKC", "".join(kept))
    return re.sub(r"[\s\-_.,'’!?/\\()\[\]]+", "", s)


def _clamp(n: int, hi: int = 10) -> int:
    return max(1, min(int(n), hi))


@mcp.tool()
def lookup_artist(name: str, limit: int = 5) -> list[dict]:
    """Search MusicBrainz for an artist by name. Returns candidate matches with a
    0-100 match score, MusicBrainz ID (mbid), country, type, and aliases.
    match_quality says how the name matched: exact_name, exact_alias, or partial.
    Treat 'partial' matches with suspicion: they may be a different artist (for
    example a tribute project). Use disambiguation and aliases to tell artists apart."""
    if not name.strip():
        raise ToolError("name must not be empty")
    n = name.strip()
    attempts = [
        ("name", f"artist:{_q(n)}"),
        ("alias or sort name", f"alias:{_q(n)} OR sortname:{_q(n)}"),
        ("any words", " AND ".join(re.findall(r"\w+", n)) or _q(n)),
    ]
    data, matched_by = {}, None
    for label, query in attempts:
        data = _mb_get("artist", {"query": query, "limit": _clamp(limit)})
        if data.get("artists"):
            matched_by = label
            break
    out = []
    target = normalize_name(n)
    for a in data.get("artists", []):
        alias_names = [x.get("name") or "" for x in a.get("aliases", [])]
        if normalize_name(a.get("name") or "") == target:
            quality = "exact_name"
        elif any(normalize_name(x) == target for x in alias_names):
            quality = "exact_alias"
        else:
            quality = "partial"
        out.append({
            "match_quality": quality,
            "mbid": a.get("id"),
            "name": a.get("name"),
            "sort_name": a.get("sort-name"),
            "type": a.get("type"),
            "country": a.get("country"),
            "disambiguation": a.get("disambiguation"),
            "aliases": [x.get("name") for x in a.get("aliases", [])][:8],
            "score": a.get("score"),
            "matched_by": matched_by,
        })
    rank = {"exact_name": 0, "exact_alias": 1, "partial": 2}
    out.sort(key=lambda x: (rank[x["match_quality"]], -(x.get("score") or 0)))
    return out


_UUID = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")


def _recordings(title: str, artist: str | None, artist_mbid: str | None, limit: int) -> list[dict]:
    """Recording search with progressively looser queries. Each result says which
    query found it (matched_by); 'title only' results may be another artist's song."""
    base = f"recording:{_q(title.strip())}"
    attempts = []
    if artist_mbid and _UUID.match(artist_mbid):
        attempts.append(("title and artist id", base + f" AND arid:{artist_mbid}"))
    if artist and artist.strip():
        attempts.append(("title and artist name", base + f" AND artist:{_q(artist.strip())}"))
    attempts.append(("title only", base))
    data, matched_by = {}, None
    for label, query in attempts:
        data = _mb_get("recording", {"query": query, "limit": _clamp(limit, 25)})
        if data.get("recordings"):
            matched_by = label
            break
    out = []
    for r in data.get("recordings", []):
        out.append({
            "mbid": r.get("id"),
            "title": r.get("title"),
            "artists": [c.get("name") for c in r.get("artist-credit", []) if isinstance(c, dict)],
            "length_seconds": round(r["length"] / 1000) if r.get("length") else None,
            "first_release_date": r.get("first-release-date"),
            "releases": [
                {
                    "title": rel.get("title"),
                    "date": rel.get("date"),
                    "type": (rel.get("release-group") or {}).get("primary-type"),
                }
                for rel in r.get("releases", [])[:5]
            ],
            "score": r.get("score"),
            "matched_by": matched_by,
        })
    return out


@mcp.tool()
def lookup_recording(title: str, artist: str | None = None, limit: int = 5) -> list[dict]:
    """Search MusicBrainz for a recording (song) by title, optionally narrowed by
    artist name. Returns mbid, credited artists, length, first release date and
    the releases it appears on. WARNING: if matched_by is 'title only', the
    artist filter found nothing and the results may be a different artist's song
    with a similar title. Prefer suggest_catalog_row, which verifies the artist."""
    if not title.strip():
        raise ToolError("title must not be empty")
    return _recordings(title, artist, None, _clamp(limit))


@mcp.tool()
def suggest_catalog_row(title: str, artist: str | None = None) -> dict:
    """Map the best VERIFIED MusicBrainz match for a song onto this catalog's
    fields (title, work_title, work_type, work_year, artists with roles).

    A match is only suggested if the title matches exactly (ignoring case and
    punctuation) and, when an artist is given, one credited artist matches that
    artist's name or a known alias (so a Japanese-script credit still counts).
    Otherwise found=false and the closest unverified results are listed.

    This is a SUGGESTION: tags, description, language and credit roles beyond
    'performer' are not available from MusicBrainz and must come from the user."""
    if not title.strip():
        raise ToolError("title must not be empty")

    names, mbid = set(), None
    if artist and artist.strip():
        names.add(normalize_name(artist))
        try:
            candidates = lookup_artist(artist, limit=3)
        except ToolError:
            candidates = []
        for c in candidates:
            if c["match_quality"] in ("exact_name", "exact_alias"):
                mbid = mbid or c["mbid"]
                names.add(normalize_name(c["name"] or ""))
                names.update(normalize_name(x) for x in c["aliases"] if x)

    matches = _recordings(title, artist, mbid, limit=10)
    want = normalize_name(title)
    verified = []
    for m in matches:
        title_ok = normalize_name(m["title"] or "") == want
        artist_ok = not names or any(normalize_name(a) in names for a in m["artists"])
        if title_ok and artist_ok:
            verified.append(m)

    if not verified:
        return {
            "found": False,
            "message": "No match with the same title and artist. Fill this row manually.",
            "closest_unverified": [
                {"title": m["title"], "artists": m["artists"], "score": m["score"]}
                for m in matches[:3]
            ],
        }

    best = verified[0]
    # Reissues are common, so use the EARLIEST known year, and prefer a release from that year.
    dated = []
    for rel in best["releases"]:
        d = rel.get("date") or ""
        if d[:4].isdigit():
            dated.append((int(d[:4]), rel))
    first = best.get("first_release_date") or ""
    years = [y for y, _ in dated] + ([int(first[:4])] if first[:4].isdigit() else [])
    year = min(years) if years else None
    in_year = [rel for y, rel in dated if y == year]
    release = (in_year or best["releases"] or [{}])[0]
    kind = (release.get("type") or "").lower()
    work_type = {"album": "album", "single": "single"}.get(kind, "other")
    return {
        "found": True,
        "verified": ["title"] + (["artist"] if names else []),
        "confidence": round((best.get("score") or 0) / 100, 2),
        "source_mbid": best["mbid"],
        "suggested": {
            "title": best["title"],
            "work_title": release.get("title"),
            "work_type": work_type,
            "work_year": year,
            "artists": [{"name": n, "role": "performer"} for n in best["artists"]],
        },
        "needs_human": ["tags", "description", "languages", "roles other than performer"],
        "other_verified_matches": [
            {"title": m["title"], "artists": m["artists"], "score": m["score"]} for m in verified[1:3]
        ],
    }


@mcp.tool()
def resolve_artist(name: str, threshold: float = 0.85) -> dict:
    """Entity resolution for an artist name. Compares it with artists already in
    the local catalog (exact after normalization, or similar spelling) and with
    MusicBrainz candidates. Use this before adding an artist, to avoid creating a
    duplicate such as 'Satoru Kosaki' vs 'Satoru Kōsaki'."""
    target = normalize_name(name)
    if not target:
        raise ToolError("name must contain letters or digits")
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT artist_id, name FROM artists")
            local = cur.fetchall()
    finally:
        conn.close()

    exact, similar = [], []
    for artist_id, existing in local:
        norm = normalize_name(existing)
        if norm == target:
            exact.append({"artist_id": artist_id, "name": existing})
        else:
            ratio = difflib.SequenceMatcher(None, target, norm).ratio()
            if ratio >= threshold:
                similar.append({"artist_id": artist_id, "name": existing, "similarity": round(ratio, 3)})
    similar.sort(key=lambda x: -x["similarity"])

    try:
        external = lookup_artist(name, limit=3)
        external_error = None
    except ToolError as exc:
        external, external_error = [], str(exc)

    if exact:
        verdict = "exists_locally"
    elif similar:
        verdict = "possible_duplicate"
    else:
        verdict = "new_artist"
    result = {
        "verdict": verdict,
        "local_exact": exact,
        "local_similar": similar[:5],
        "musicbrainz_candidates": external,
    }
    if external_error:
        result["musicbrainz_error"] = external_error
    return result


if __name__ == "__main__":
    log.info("Starting ost-metadata MCP server (stdio)")
    mcp.run()
