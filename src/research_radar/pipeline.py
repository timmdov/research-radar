"""One explicit demo run, shared by the CLI and dashboard."""

import hashlib
import json
import platform
import time
from collections import Counter
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from uuid import uuid4

import numpy as np

from research_radar.api.arxiv_client import fetch_candidates
from research_radar.config import Settings, load_llm_settings
from research_radar.data.ingestion import (
    Paper,
    load_snapshot,
    save_snapshot,
    select_sample,
)
from research_radar.modeling.embeddings import encode_abstracts
from research_radar.modeling.topics import discover_topics


def _name_topics(topics: list[dict], papers: list[Paper]) -> None:
    """Attach human topic names best-effort; keyword labels remain the fallback.

    Uses the LLM only when a credential is configured. Any failure leaves the
    keyword labels in place, so naming never breaks a run.
    """
    from research_radar.llm.summarizer import apply_topic_names, name_topics

    papers_by_id = {paper.paper_id: paper for paper in papers}
    names, _status = name_topics(topics, papers_by_id, load_llm_settings())
    apply_topic_names(topics, names)


def run_demo(settings: Settings, snapshot_path: Path | None = None) -> dict:
    """Fetch or replay papers, save inputs, and run the entire AI pipeline once."""
    started = time.perf_counter()
    if snapshot_path is None:
        candidates = fetch_candidates(settings.sample_size)
        papers, retrieval = select_sample(candidates, settings.sample_size)
        snapshot = None
    else:
        papers, settings, snapshot = load_snapshot(snapshot_path, settings.data_dir)
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    run_dir = settings.data_dir / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    saved_snapshot = run_dir / "papers.json"
    if snapshot is None:
        snapshot = save_snapshot(saved_snapshot, papers, settings, retrieval)
    else:
        saved_snapshot.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    try:
        embeddings = encode_abstracts([paper.abstract for paper in papers], settings)
        topic_result = discover_topics(papers, embeddings, settings)
        _name_topics(topic_result["topics"], papers)
        np.save(run_dir / "embeddings.npy", embeddings, allow_pickle=False)
        packages = {}
        for name in (
            "arxiv",
            "sentence-transformers",
            "bertopic",
            "numpy",
            "umap-learn",
            "hdbscan",
            "scikit-learn",
            "torch",
        ):
            try:
                packages[name] = version(name)
            except PackageNotFoundError:
                packages[name] = "not installed"
        result = {
            "schema_version": 1,
            "mode": "live" if snapshot_path is None else "replay",
            "replayed_from": str(snapshot_path) if snapshot_path else None,
            "run_dir": str(run_dir.resolve()),
            "created_at": datetime.now(UTC).isoformat(),
            "elapsed_seconds": round(time.perf_counter() - started, 2),
            "hardware": platform.platform() + " / " + platform.machine() + " / CPU",
            "python": platform.python_version(),
            "packages": packages,
            "settings": settings.parameters(),
            "snapshot_sha256": hashlib.sha256(saved_snapshot.read_bytes()).hexdigest(),
            "embedding_shape": list(embeddings.shape),
            "embedding_parameters": {
                "device": "cpu",
                "batch_size": 16,
                "normalize_embeddings": True,
                "max_seq_length": 256,
            },
            "snapshot": snapshot,
            **topic_result,
        }
        (run_dir / "results.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )
        return result
    except Exception as exc:
        (run_dir / "failure.json").write_text(
            json.dumps(
                {"error": str(exc), "snapshot": str(saved_snapshot.resolve())}, indent=2
            ),
            encoding="utf-8",
        )
        raise RuntimeError(
            f"{exc} Input papers were saved for replay at {saved_snapshot.resolve()}"
        ) from exc


def load_results(path: Path) -> dict:
    """Reject corrupt saved counts and references before displaying a result."""
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
        if result["schema_version"] != 1:
            raise ValueError("Unsupported results version.")
        papers = [Paper(**record) for record in result["snapshot"]["papers"]]
        ids = [paper.paper_id for paper in papers]
        labels = result["assignments"]
        if not 50 <= len(papers) <= 100 or len(set(ids)) != len(ids):
            raise ValueError("Expected 50–100 unique papers.")
        if not isinstance(labels, list) or len(labels) != len(papers):
            raise ValueError("Paper and assignment counts do not match.")
        if any(type(label) is not int or label < -1 for label in labels):
            raise ValueError("Invalid topic assignments.")
        counts = Counter(labels)
        seen = set()
        for topic in result["topics"]:
            topic_id = topic["topic_id"]
            if type(topic_id) is not int or topic_id in seen:
                raise ValueError("Invalid or duplicated topic ID.")
            seen.add(topic_id)
            if topic_id not in counts or topic["count"] != counts[topic_id]:
                raise ValueError("Topic count does not match paper assignments.")
            members = {
                pid for pid, label in zip(ids, labels, strict=True) if label == topic_id
            }
            representatives = topic["representative_ids"]
            if (
                not isinstance(representatives, list)
                or not representatives
                or any(
                    not isinstance(pid, str) or pid not in members
                    for pid in representatives
                )
                or len(set(representatives)) != len(representatives)
            ):
                raise ValueError("A representative is missing or not a topic member.")
            keywords = topic["keywords"]
            if not isinstance(keywords, list) or not all(
                isinstance(k, str) for k in keywords
            ):
                raise ValueError("Invalid topic keywords.")
        if seen != set(counts):
            raise ValueError("Some assigned topics are missing from the results.")
        return result
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise ValueError(f"Cannot load saved results {path}: {exc}") from exc
