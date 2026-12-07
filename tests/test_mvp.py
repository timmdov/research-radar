"""Offline acceptance checks; fixtures are synthetic, never claimed as live data."""

import json
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import Mock

import arxiv
import numpy as np
import pytest
import requests

from research_radar.api.arxiv_client import ArxivFetchError, fetch_candidates
from research_radar.config import CATEGORIES, Settings
from research_radar.data.ingestion import load_snapshot, normalize, select_sample
from research_radar.modeling.embeddings import EmbeddingError, encode_abstracts
from research_radar.modeling.topics import discover_topics
from research_radar.pipeline import load_results, run_demo


def candidates():
    return {
        category: [
            arxiv.Result(
                entry_id=f"http://arxiv.org/abs/2401.{index:05d}v1",
                title=f"  Paper {index}\n title ",
                summary="An abstract with useful text.",
                authors=[arxiv.Result.Author("A. Researcher")],
                published=datetime(2024, 1, 1, tzinfo=UTC),
                categories=[category],
            )
            for index in range(group * 30, group * 30 + 30)
        ]
        for group, category in enumerate(CATEGORIES)
    }


def test_normalization_selection_and_deduplication():
    data = candidates()
    original = data["cs.AI"][0]
    paper = normalize(original)
    assert paper.paper_id == "2401.00000"
    assert paper.title == "Paper 0 title"
    assert paper.url == "https://arxiv.org/abs/2401.00000"
    data["cs.LG"].append(original)
    data["cs.CL"][0].summary = "   "
    papers, counts = select_sample(data, 75)
    assert len(papers) == len({p.paper_id for p in papers}) == 75
    assert counts["duplicates_removed"] == 1
    assert len(counts["rejected_records"]) == 1
    assert set(CATEGORIES) <= {c for p in papers for c in p.categories}


def test_empty_input():
    with pytest.raises(ValueError, match="Only 0 usable"):
        select_sample({}, 75)
    with pytest.raises(ValueError, match="nonempty abstracts"):
        encode_abstracts([], Settings())
    with pytest.raises(ValueError, match="at least 15"):
        discover_topics([], np.zeros((0, 3)), Settings())


def test_arxiv_network_failure(monkeypatch):
    client = Mock()
    client.results.side_effect = requests.ConnectionError("network unavailable")
    monkeypatch.setattr(arxiv, "Client", lambda **kwargs: client)
    with pytest.raises(ArxivFetchError, match="replay"):
        fetch_candidates(75)
    client._session.close.assert_called_once()


def test_arxiv_timeout_and_pacing(monkeypatch):
    def send(adapter, request, **kwargs):
        assert kwargs["timeout"] == (10, 30)
        raise requests.Timeout("timed out")

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", send)
    with pytest.raises(ArxivFetchError):
        fetch_candidates(75)


def test_model_loading_failure(monkeypatch):
    # A lightweight fake module avoids importing ML packages in ordinary tests.
    import sys
    from types import SimpleNamespace

    loader = Mock(side_effect=OSError("weights unavailable"))
    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(SentenceTransformer=loader),
    )
    with pytest.raises(EmbeddingError, match="first model download"):
        encode_abstracts(["A valid abstract"], Settings())


def test_live_and_replay_pipeline_smoke(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "research_radar.pipeline.fetch_candidates", lambda count: candidates()
    )
    monkeypatch.setattr(
        "research_radar.pipeline.encode_abstracts",
        lambda texts, settings: np.ones((len(texts), 3)),
    )

    def topics(papers, embeddings, settings):
        return {
            "assignments": [0] * len(papers),
            "topics": [
                {
                    "topic_id": 0,
                    "count": len(papers),
                    "keywords": ["fixture"],
                    "representative_ids": [papers[0].paper_id],
                }
            ],
            "parameters": {"seed": settings.seed},
        }

    monkeypatch.setattr("research_radar.pipeline.discover_topics", topics)
    live = run_demo(Settings(data_dir=tmp_path))
    snapshot_path = (
        tmp_path / "runs" / next((tmp_path / "runs").iterdir()).name / "papers.json"
    )
    monkeypatch.setattr(
        "research_radar.pipeline.fetch_candidates",
        Mock(side_effect=AssertionError("Replay fetched data")),
    )
    replay = run_demo(Settings(data_dir=tmp_path, seed=99), snapshot_path)
    assert replay["mode"] == "replay"
    assert replay["settings"]["seed"] == 42
    assert replay["snapshot"] == live["snapshot"]
    assert replay["assignments"] == live["assignments"]
    assert replay["embedding_shape"] == [75, 3]
    result_path = Path(replay["run_dir"]) / "results.json"
    assert load_results(result_path)["assignments"] == replay["assignments"]
    from copy import deepcopy

    for corruption in ("count", "reference", "missing_assignment", "missing_topic"):
        broken = deepcopy(replay)
        if corruption == "count":
            broken["topics"][0]["count"] = 1
        elif corruption == "reference":
            broken["topics"][0]["representative_ids"] = ["9999.99999"]
        elif corruption == "missing_assignment":
            broken["assignments"].pop()
        else:
            broken["topics"] = []
        result_path.write_text(json.dumps(broken))
        with pytest.raises(ValueError, match="Cannot load saved results"):
            load_results(result_path)
    assert sum(t["count"] for t in replay["topics"]) == 75
    assert (tmp_path / "runs" / snapshot_path.parent.name / "results.json").exists()
    snapshot = json.loads(snapshot_path.read_text())
    snapshot["papers"][1] = snapshot["papers"][0]
    snapshot_path.write_text(json.dumps(snapshot))
    with pytest.raises(ValueError, match="duplicate IDs"):
        load_snapshot(snapshot_path, tmp_path)


def test_model_failure_preserves_snapshot(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "research_radar.pipeline.fetch_candidates", lambda count: candidates()
    )
    monkeypatch.setattr(
        "research_radar.pipeline.encode_abstracts",
        Mock(side_effect=EmbeddingError("model offline")),
    )
    with pytest.raises(RuntimeError, match="saved for replay"):
        run_demo(Settings(data_dir=tmp_path))
    assert len(list((tmp_path / "runs").glob("*/papers.json"))) == 1
    assert len(list((tmp_path / "runs").glob("*/failure.json"))) == 1


def test_dashboard_renders_empty_states(monkeypatch, tmp_path):
    """With no collected data, the two-tab dashboard renders clean empty states."""
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("RESEARCH_RADAR_DATA_DIR", str(tmp_path))
    app = AppTest.from_file(
        Path("src/research_radar/dashboard/app.py").resolve(), default_timeout=20
    ).run()
    assert not app.exception
    assert not app.error
    labels = [t.label for t in app.get("tab")]
    assert labels == ["Research Radar", "Evaluation"]
    # Each section shows an explicit "nothing yet" info message.
    assert any("No topics yet" in i.value for i in app.get("info"))


def test_dashboard_discovery_no_implicit_run(monkeypatch, tmp_path):
    """Collection/analysis run only on the button press, never on initial render."""
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("RESEARCH_RADAR_DATA_DIR", str(tmp_path))
    collect = Mock(
        return_value={
            "start": "2024-01-01",
            "end": "2024-01-22",
            "per_week": 150,
            "found": 30,
            "stored": 30,
            "unique_papers": 30,
            "per_week_counts": {"2024-01-01": 10, "2024-01-08": 10, "2024-01-15": 10},
            "rejected": [],
            "truncated_weeks": [],
            "capped": False,
            "errors": [],
        }
    )
    analysis = {
        "analysis_id": "AID",
        "paper_count": 30,
        "paper_ids": [],
        "assignments": [],
        "topics": [],
        "coverage": {},
        "weeks": ["2024-01-01"],
        "trends": [],
        "trend_rules": {
            "min_support": 3,
            "threshold_pp": 2.0,
            "comparison": "x",
        },
    }
    run = Mock(return_value=analysis)
    monkeypatch.setattr("research_radar.data.history.collect_range", collect)
    monkeypatch.setattr(
        "research_radar.analysis.history_analysis.run_range_analysis", run
    )
    app = AppTest.from_file(
        Path("src/research_radar/dashboard/app.py").resolve(), default_timeout=20
    ).run()
    # Nothing ran on first render.
    collect.assert_not_called()
    run.assert_not_called()
    app.button(key="rd_run").click().run()
    assert not app.exception
    collect.assert_called_once()
    run.assert_called_once()


@pytest.mark.parametrize("size", [0, 49, 101])
def test_sample_bounds(size):
    with pytest.raises(ValueError, match="between 50 and 100"):
        Settings(sample_size=size)


def test_reject_publication_date_without_timezone():
    record = candidates()["cs.AI"][0]
    record.published = datetime(2024, 1, 1)
    with pytest.raises(ValueError, match="timezone"):
        normalize(record)
