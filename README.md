# Music OST Archive Agent

A semantic music catalog and (soon) an AI agent for exploring anime, game, vocaloid, and hyperpop soundtracks. Ask for "chaotic hyperpop with rap verses" or "something dreamy to fall asleep to" and get ranked tracks, filtered by tag, language, or work.

**Status:** in progress. Catalog, embeddings, hybrid search, and an evaluation harness are done. MCP servers, the agent, the web UI, and deployment are next.

## What it does today

- Stores a hand-curated catalog of tracks with artists (and their roles), works, tags, and languages in PostgreSQL.
- Embeds each track's description and metadata with Google's `gemini-embedding-001` (768 dimensions) and stores the vectors with pgvector.
- Answers natural-language queries with **hybrid search**: semantic similarity over embeddings combined with hard SQL filters (tags, language, work type).
- Includes an evaluation harness that scores retrieval quality on a set of labeled queries.

## Architecture (so far)

```
data/tracks.csv ──► db/ingest_tracks.py ──► PostgreSQL (+ pgvector)
                      (Pydantic validation,        │
                       all-or-nothing load)        ▼
                                          db/embed_tracks.py ──► Vertex AI embeddings
                                                   │
                                                   ▼
        natural-language query ──► db/search.py ──► ranked tracks
                                    (vector similarity + SQL filters)
```

Planned: two MCP servers (catalog search and music-metadata lookup), a Google ADK agent with a human-in-the-loop playlist approval step, a React streaming front end, and deployment to Cloud Run with CI/CD and tracing.

## Data model

Nine tables: `artists`, `works`, `tracks`, `track_artists` (many-to-many with a role), `tags`, `track_tags`, `track_languages`, `track_embeddings`, `playlists`, `playlist_items`. See `db/schema.sql`.

Design decisions:
- **Surrogate integer keys** on entities, **composite keys** on link tables.
- **Roles live on the link table** (`performer`, `producer`, `vocalist`, `composer`), because one artist can hold different roles on different tracks.
- **Languages are a separate table** keyed by ISO code, not tags, so a track can have several and filtering stays exact.
- **Tags have a category** (genre, mood, other), enforced with a CHECK constraint. The taxonomy is 58 tags drawn from music-database genre references across the artists I wanted to cover.
- **Moods are tags, not a column.** An early `mood` column on `tracks` was dropped, since a track can carry more than one.
- **Embeddings are stored with the model name and the source text**, so a change to a description or a model switch triggers re-embedding.

## Ingestion

`db/ingest_tracks.py` validates the whole CSV with Pydantic before writing anything. One bad row blocks the load and the error reports the CSV line number. It is idempotent: rerunning skips tracks that already exist. It also rejects placeholder descriptions and strips stray wrapping quotes (a Google Sheets CSV-export quirk I hit).

## Search

`db/search.py` embeds the query with the `RETRIEVAL_QUERY` task type (documents use `RETRIEVAL_DOCUMENT`), then orders by cosine distance after applying filters:

```
python db\search.py "dreamy and calm" --tag dream-pop
python db\search.py "boss fight" --work-type game
python db\search.py "upbeat and fun" --tag hyperpop --lang en
```

An HNSW index (`db/003_hnsw.sql`) is in place. At this catalog size an exact scan would also be fast.

**Why `gemini-embedding-001` at 768 dimensions:** the catalog is multilingual (Japanese, Korean, English), the model supports truncated output, and 768 dimensions keeps index size small. Vectors are L2-normalized after truncation.

## Evaluation

`db/run_eval.py` runs the queries in `tests/eval_queries.csv` and reports hit@5, recall@5, and MRR.

| Run | Catalog | Descriptions | Queries | hit@5 | recall@5 | MRR |
|---|---|---|---|---|---|---|
| Baseline | 59 tracks | placeholders | 15 (easy, tag-like) | 100% | 0.91 | 0.81 |
| _TODO_ | _TODO_ | real descriptions | _TODO_ (harder set) | _TODO_ | _TODO_ | _TODO_ |

The baseline queries were written by me and reuse tag vocabulary, so they flatter the search. I'm adding harder queries and rerunning after writing real descriptions.

## Setup

Requirements: Python 3.11+, Docker, a Google Cloud project with Vertex AI enabled (or a Gemini API key).

```
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# PostgreSQL with pgvector
docker compose up -d
Get-Content db\schema.sql | docker exec -i ost-db psql -U postgres -d ost

cp .env.example .env     # then fill in values

python db\seed_tags.py
python db\ingest_tracks.py --dry-run
python db\ingest_tracks.py
python db\embed_tracks.py
```

## Roadmap

- [x] Assignment 0: environment, GCP project, budget alert, Docker, repo
- [x] Assignment 1: schema, tag taxonomy, validated ingestion, 59-track catalog
- [x] Assignment 2: embeddings, HNSW index, hybrid search, eval harness
- [x] Assignment 3: MCP server for catalog search
- [x] Assignment 4: MCP server for external music metadata, entity resolution
- [ ] Assignment 5: ADK agent with human-in-the-loop playlist approval
- [ ] Assignment 6: React front end with streaming responses
- [ ] Assignment 7: Cloud Run deployment, CI/CD, tracing
- [ ] Assignment 8: documentation and write-up

## Known limitations

- Artist matching in ingestion is by case-insensitive name, so same-name artists merge and spelling variants split. Proper entity resolution is planned in Assignment 4.
- Genre and mood tags were assigned from public descriptions and my own judgment, not from audio analysis.
- Public credits are incomplete for many tracks, so some artist roles are missing.
