CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE artists (
  artist_id        BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  name             TEXT NOT NULL,
  name_romanized   TEXT,
  external_id      TEXT UNIQUE,          -- e.g., a MusicBrainz ID, filled in during Assignment 4
  created_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE works (
  work_id     BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  title       TEXT NOT NULL,
  work_type   TEXT NOT NULL CHECK (work_type IN ('anime','game','album','single','other')),
  year        INT,
  UNIQUE (title, work_type)
);

CREATE TABLE tracks (
  track_id     BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  title        TEXT NOT NULL,
  work_id      BIGINT REFERENCES works(work_id) ON DELETE SET NULL,
  track_role   TEXT CHECK (track_role IN ('opening','ending','ost','insert','single')),
  bpm          INT CHECK (bpm BETWEEN 30 AND 300),
  mood         TEXT,
  description  TEXT NOT NULL,            -- your own one-sentence description
  listen_url   TEXT,
  created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE track_artists (
  track_id   BIGINT NOT NULL REFERENCES tracks(track_id)   ON DELETE CASCADE,
  artist_id  BIGINT NOT NULL REFERENCES artists(artist_id) ON DELETE CASCADE,
  role       TEXT NOT NULL CHECK (role IN ('performer','producer','vocalist','composer')),
  PRIMARY KEY (track_id, artist_id, role)
);

CREATE TABLE tags (
  tag_id    BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  name      TEXT NOT NULL UNIQUE,
  category  TEXT NOT NULL CHECK (category IN ('genre','mood','era','other'))
);

CREATE TABLE track_tags (
  track_id  BIGINT NOT NULL REFERENCES tracks(track_id) ON DELETE CASCADE,
  tag_id    BIGINT NOT NULL REFERENCES tags(tag_id)     ON DELETE CASCADE,
  PRIMARY KEY (track_id, tag_id)
);

CREATE TABLE track_embeddings (
  track_id    BIGINT PRIMARY KEY REFERENCES tracks(track_id) ON DELETE CASCADE,
  embedding   vector(768) NOT NULL,      -- dimension must match your embedding model; set when you choose it
  model       TEXT NOT NULL,
  doc_text    TEXT NOT NULL,             -- the exact text that was embedded
  updated_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE playlists (
  playlist_id  BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  name         TEXT NOT NULL,
  status       TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending','approved','rejected')),
  created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE playlist_items (
  playlist_id  BIGINT NOT NULL REFERENCES playlists(playlist_id) ON DELETE CASCADE,
  track_id     BIGINT NOT NULL REFERENCES tracks(track_id)       ON DELETE CASCADE,
  position     INT NOT NULL,
  PRIMARY KEY (playlist_id, track_id),
  UNIQUE (playlist_id, position)
);

CREATE TABLE track_languages (
  track_id       BIGINT NOT NULL REFERENCES tracks(track_id) ON DELETE CASCADE,
  language_code  TEXT   NOT NULL CHECK (language_code ~ '^[a-z]{2,3}$'),
  PRIMARY KEY (track_id, language_code)
);

-- Postgres does not index foreign keys automatically
CREATE INDEX idx_tracks_work       ON tracks(work_id);
CREATE INDEX idx_tracks_bpm        ON tracks(bpm);
CREATE INDEX idx_track_artists_art ON track_artists(artist_id);
CREATE INDEX idx_track_tags_tag    ON track_tags(tag_id);
CREATE INDEX idx_track_languages_code ON track_languages(language_code);