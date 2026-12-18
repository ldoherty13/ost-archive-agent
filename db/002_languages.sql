CREATE TABLE track_languages (
  track_id       BIGINT NOT NULL REFERENCES tracks(track_id) ON DELETE CASCADE,
  language_code  TEXT   NOT NULL CHECK (language_code ~ '^[a-z]{2,3}$'),
  PRIMARY KEY (track_id, language_code)
);

CREATE INDEX idx_track_languages_code ON track_languages(language_code);