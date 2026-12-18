-- Approximate nearest-neighbour index for cosine distance.
-- Vectors are L2-normalized by embed_tracks.py, so cosine ops are the right fit.
CREATE INDEX IF NOT EXISTS idx_track_embeddings_hnsw
  ON track_embeddings USING hnsw (embedding vector_cosine_ops);
