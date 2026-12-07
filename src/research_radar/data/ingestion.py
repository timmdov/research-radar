"""Normalize a bounded sample and save JSON snapshots; no database is used."""

import json
import re
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from itertools import zip_longest
from pathlib import Path

import arxiv

from research_radar.config import CATEGORIES, Settings


@dataclass(frozen=True)
class Paper:
    """A normalized arXiv paper, identified independently of submission version.

    ``version`` and ``doi`` are optional so that snapshots written by Increment 1
    (which lack these keys) still load unchanged. ``version`` defaults to 1 and
    ``doi`` to ``None`` (DOI unknown, not absent). Increment 2 enrichment uses the
    DOI when arXiv exposes one and otherwise falls back to conservative matching.
    """

    paper_id: str
    title: str
    abstract: str
    authors: list[str]
    published: str
    categories: list[str]
    url: str
    version: int = 1
    doi: str | None = None

    def __post_init__(self) -> None:
        fields = (self.paper_id, self.title, self.abstract, self.published, self.url)
        if not all(isinstance(value, str) and value.strip() for value in fields):
            raise ValueError("Paper text, identifier, date, and URL must be nonempty.")
        if not re.fullmatch(r"(?:\d{4}\.\d{4,5}|[a-zA-Z.-]+/\d{7})", self.paper_id):
            raise ValueError("Invalid canonical arXiv identifier.")
        if self.url != f"https://arxiv.org/abs/{self.paper_id}":
            raise ValueError("Paper URL must match its canonical arXiv ID.")
        if not isinstance(self.authors, list) or not self.authors:
            raise ValueError("Paper must have authors.")
        if not isinstance(self.categories, list) or not self.categories:
            raise ValueError("Paper must have categories.")
        if not all(
            isinstance(x, str) and x.strip() for x in self.authors + self.categories
        ):
            raise ValueError("Author and category values must be nonempty strings.")
        if not set(self.categories).intersection(CATEGORIES):
            raise ValueError("Paper is outside the requested categories.")
        if datetime.fromisoformat(self.published).tzinfo is None:
            raise ValueError("Publication date must include a timezone.")
        if not isinstance(self.version, int) or self.version < 1:
            raise ValueError("Paper version must be a positive integer.")
        if self.doi is not None and (
            not isinstance(self.doi, str) or not self.doi.strip()
        ):
            raise ValueError("DOI must be a nonempty string when provided.")


def normalize(result: arxiv.Result) -> Paper:
    """Collapse whitespace and canonicalize arXiv IDs and links."""

    def clean(value: str) -> str:
        return " ".join(value.split())

    if result.published.tzinfo is None:
        raise ValueError("Publication date must include a timezone.")
    short_id = result.get_short_id()
    paper_id = re.sub(r"v\d+$", "", short_id)
    version_match = re.search(r"v(\d+)$", short_id)
    version = int(version_match.group(1)) if version_match else 1
    raw_doi = getattr(result, "doi", None)
    doi = clean(raw_doi) if isinstance(raw_doi, str) and raw_doi.strip() else None
    return Paper(
        paper_id=paper_id,
        title=clean(result.title),
        abstract=clean(result.summary),
        authors=[clean(author.name) for author in result.authors],
        published=result.published.astimezone(UTC).isoformat(),
        categories=list(dict.fromkeys(result.categories)),
        url=f"https://arxiv.org/abs/{paper_id}",
        version=version,
        doi=doi,
    )


def select_sample(
    candidates: dict[str, list[arxiv.Result]], count: int
) -> tuple[list[Paper], dict]:
    """Round-robin category lists, deduplicating cross-listed paper versions."""
    papers: list[Paper] = []
    seen: set[str] = set()
    rejected: list[str] = []
    duplicates = 0
    for row in zip_longest(*(candidates.get(cat, []) for cat in CATEGORIES)):
        for result in row:
            if result is None:
                continue
            try:
                paper = normalize(result)
            except (ValueError, TypeError, AttributeError) as exc:
                rejected.append(f"{result.entry_id}: {exc}")
                continue
            if paper.paper_id in seen:
                duplicates += 1
                continue
            seen.add(paper.paper_id)
            papers.append(paper)
    selected = papers[:count]
    if len(selected) < count:
        raise ValueError(
            f"Only {len(selected)} usable unique papers; requested {count}. "
            f"Rejected {len(rejected)} records and removed {duplicates} duplicates. "
            "Retry later or use a saved sample."
        )
    covered = {cat for paper in selected for cat in paper.categories}
    if not set(CATEGORIES).issubset(covered):
        raise ValueError("Sample does not cover all three categories; retry later.")
    return selected, {
        "candidate_count": sum(map(len, candidates.values())),
        "duplicates_removed": duplicates,
        "rejected_records": rejected,
        "unused_unique_candidates": len(papers) - count,
    }


def save_snapshot(
    path: Path, papers: list[Paper], settings: Settings, retrieval: dict
) -> dict:
    """Save input records and settings before expensive modeling starts."""
    snapshot = {
        "schema_version": 1,
        "retrieved_at": datetime.now(UTC).isoformat(),
        "queries": [f"cat:{cat}" for cat in CATEGORIES],
        "sort": "submittedDate descending",
        "sampling": "category round-robin; canonical IDs; first version encountered",
        "query_date_bounds": None,
        "publication_range": [
            min(p.published for p in papers),
            max(p.published for p in papers),
        ],
        "settings": settings.parameters(),
        "retrieval": retrieval,
        "papers": [asdict(paper) for paper in papers],
    }
    path.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    return snapshot


def load_snapshot(path: Path, data_dir: Path) -> tuple[list[Paper], Settings, dict]:
    """Validate a local JSON sample and recover its recorded modeling settings."""
    try:
        snapshot = json.loads(path.read_text(encoding="utf-8"))
        if snapshot["schema_version"] != 1:
            raise ValueError("Unsupported snapshot version.")
        settings = Settings(**snapshot["settings"], data_dir=data_dir)
        papers = [Paper(**record) for record in snapshot["papers"]]
        if len(papers) != settings.sample_size:
            raise ValueError("Snapshot count does not match the recorded sample size.")
        if len({p.paper_id for p in papers}) != len(papers):
            raise ValueError("Snapshot contains duplicate IDs.")
        if not set(CATEGORIES).issubset({c for p in papers for c in p.categories}):
            raise ValueError("Snapshot is missing a target category.")
        return papers, settings, snapshot
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise ValueError(f"Cannot replay snapshot {path}: {exc}") from exc
