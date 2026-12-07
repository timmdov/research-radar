"""SQLite persistence with idempotent writes and transactional checkpoints.

The database is created lazily on first connection and is never written on import.
All writes happen inside a single transaction per :func:`connect` block so an
interrupted run leaves no partial window. Papers are keyed by canonical arXiv ID,
so replaying identical input does not create duplicates; a newer submission
version replaces an older stored record, and an older version never overwrites a
newer one.
"""

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from research_radar.data.ingestion import Paper

SCHEMA_VERSION = 1


def now() -> str:
    """Return a timezone-aware UTC timestamp string for provenance fields."""
    return datetime.now(UTC).isoformat()


@contextmanager
def connect(path: Path) -> Iterator[sqlite3.Connection]:
    """Open the database, ensure the schema, and commit or roll back atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=30)
    db.row_factory = sqlite3.Row
    try:
        db.execute("PRAGMA foreign_keys=ON")
        db.executescript(
            """
            CREATE TABLE IF NOT EXISTS papers (
                paper_id TEXT PRIMARY KEY,
                version INTEGER NOT NULL,
                published TEXT NOT NULL,
                record TEXT NOT NULL,
                stored_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS enrichment (
                paper_id TEXT PRIMARY KEY REFERENCES papers(paper_id),
                status TEXT NOT NULL,
                payload TEXT NOT NULL,
                fetched_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS windows (
                window_key TEXT PRIMARY KEY,
                week TEXT NOT NULL,
                category TEXT NOT NULL,
                payload TEXT NOT NULL,
                completed_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS analyses (
                analysis_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                payload TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS digests (
                digest_id TEXT PRIMARY KEY,
                analysis_id TEXT NOT NULL,
                week TEXT NOT NULL,
                created_at TEXT NOT NULL,
                payload TEXT NOT NULL
            );
            """
        )
        db.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def put_papers(db: sqlite3.Connection, papers: list[Paper]) -> int:
    """Upsert papers by canonical ID; keep the newest submission version.

    Returns the number of rows inserted or updated. Older versions are skipped so
    a late backfill of a superseded record cannot clobber a newer one.
    """
    written = 0
    for paper in papers:
        existing = db.execute(
            "SELECT version FROM papers WHERE paper_id=?", (paper.paper_id,)
        ).fetchone()
        if existing is not None and int(existing["version"]) > paper.version:
            continue
        db.execute(
            "INSERT INTO papers (paper_id, version, published, record, stored_at) "
            "VALUES (?, ?, ?, ?, ?) ON CONFLICT(paper_id) DO UPDATE SET "
            "version=excluded.version, published=excluded.published, "
            "record=excluded.record, stored_at=excluded.stored_at",
            (
                paper.paper_id,
                paper.version,
                paper.published,
                json.dumps(asdict(paper)),
                now(),
            ),
        )
        written += 1
    return written


def save_papers(path: Path, papers: list[Paper]) -> int:
    """Convenience wrapper that opens a connection and upserts papers."""
    with connect(path) as db:
        return put_papers(db, papers)


def list_papers(path: Path) -> list[Paper]:
    """Return all stored papers ordered by publication date then ID."""
    with connect(path) as db:
        return [
            Paper(**json.loads(row["record"]))
            for row in db.execute(
                "SELECT record FROM papers ORDER BY published, paper_id"
            )
        ]


def count_papers(path: Path) -> int:
    """Return the number of stored unique papers."""
    with connect(path) as db:
        return int(db.execute("SELECT COUNT(*) FROM papers").fetchone()[0])


def enrichments(path: Path) -> dict[str, dict]:
    """Return the latest enrichment payload per paper ID."""
    with connect(path) as db:
        return {
            row["paper_id"]: json.loads(row["payload"])
            for row in db.execute("SELECT paper_id, payload FROM enrichment")
        }


def save_enrichment(db: sqlite3.Connection, paper_id: str, result: dict) -> None:
    """Record an enrichment result, overwriting any earlier attempt for this ID."""
    db.execute(
        "INSERT OR REPLACE INTO enrichment (paper_id, status, payload, fetched_at) "
        "VALUES (?, ?, ?, ?)",
        (paper_id, result["status"], json.dumps(result), now()),
    )


def save_analysis(path: Path, result: dict) -> None:
    """Persist a versioned historical analysis keyed by its analysis ID."""
    with connect(path) as db:
        db.execute(
            "INSERT OR REPLACE INTO analyses (analysis_id, created_at, payload) "
            "VALUES (?, ?, ?)",
            (result["analysis_id"], now(), json.dumps(result)),
        )


def list_analyses(path: Path) -> list[dict]:
    """Return compact metadata for stored analyses, newest first."""
    with connect(path) as db:
        rows = db.execute(
            "SELECT analysis_id, created_at FROM analyses ORDER BY created_at DESC"
        ).fetchall()
    return [
        {"analysis_id": r["analysis_id"], "created_at": r["created_at"]} for r in rows
    ]


def get_analysis(path: Path, analysis_id: str | None = None) -> dict:
    """Return one analysis payload; the most recent one when no ID is given."""
    with connect(path) as db:
        if analysis_id:
            row = db.execute(
                "SELECT payload FROM analyses WHERE analysis_id=?", (analysis_id,)
            ).fetchone()
        else:
            row = db.execute(
                "SELECT payload FROM analyses ORDER BY created_at DESC LIMIT 1"
            ).fetchone()
    if not row:
        raise ValueError(
            "No analysis found. Collect historical papers and run Analyze first."
        )
    return json.loads(row["payload"])


def save_digest(path: Path, digest: dict) -> None:
    """Persist a generated weekly digest with its provenance."""
    with connect(path) as db:
        db.execute(
            "INSERT OR REPLACE INTO digests "
            "(digest_id, analysis_id, week, created_at, payload) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                digest["digest_id"],
                digest["analysis_id"],
                digest["week"],
                now(),
                json.dumps(digest),
            ),
        )


def list_digests(path: Path, analysis_id: str) -> list[dict]:
    """Return digests for one analysis, newest first."""
    with connect(path) as db:
        return [
            json.loads(row["payload"])
            for row in db.execute(
                "SELECT payload FROM digests WHERE analysis_id=? "
                "ORDER BY created_at DESC",
                (analysis_id,),
            )
        ]
