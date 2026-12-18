"""Shared helpers for the database scripts."""

import os
from pathlib import Path

import psycopg
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(REPO_ROOT / ".env")


def get_connection() -> psycopg.Connection:
    """Open a connection using DATABASE_URL from the environment or .env."""
    url = os.environ.get("DATABASE_URL")
    if not url:
        raise SystemExit(
            "DATABASE_URL is not set. Add it to your .env file (see .env.example)."
        )
    return psycopg.connect(url)
