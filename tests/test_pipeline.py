"""Offline tests for Increments 2-5: storage, enrichment, trends, digest, eval.

All fixtures are synthetic and labelled as such. No test performs a live arXiv,
OpenAlex, or LLM request; network boundaries are exercised with mocks.
"""

from datetime import UTC, datetime, timedelta
from unittest.mock import Mock

import httpx
import pytest

from research_radar.analysis.evaluation import (
    audit_digest,
    classification_agreement,
    compare_on_bertopic_members,
)
from research_radar.analysis.trends import monday, week_of, weekly_trends
from research_radar.api.openalex_client import fetch_metadata, match_work
from research_radar.config import LLMSettings, load_llm_settings
from research_radar.data.ingestion import Paper
from research_radar.data.storage import (
    connect,
    count_papers,
    enrichments,
    list_papers,
    put_papers,
    save_enrichment,
)
from research_radar.llm.summarizer import (
    DigestError,
    _parse_response,
    build_evidence,
    generate_digest,
)


def make_paper(index: int, week_start: str, version: int = 1, doi: str | None = None):
    published = datetime.fromisoformat(week_start + "T12:00:00+00:00") + timedelta(
        days=index % 5
    )
    pid = f"2401.{index:05d}"
    return Paper(
        paper_id=pid,
        title=f"Study {index} of neural methods",
        abstract=f"Abstract {index} about learning and language models.",
        authors=[f"A. Researcher{index}", "B. Coauthor"],
        published=published.isoformat(),
        categories=["cs.LG"],
        url=f"https://arxiv.org/abs/{pid}",
        version=version,
        doi=doi,
    )


# --- Increment 2: storage idempotence, versions, missing metadata ---


def test_paper_defaults_keep_old_snapshots_loadable():
    # A record without version/doi (Increment 1 shape) still constructs.
    record = {
        "paper_id": "2401.00001",
        "title": "T",
        "abstract": "A",
        "authors": ["A. B"],
        "published": "2024-01-01T00:00:00+00:00",
        "categories": ["cs.AI"],
        "url": "https://arxiv.org/abs/2401.00001",
    }
    paper = Paper(**record)
    assert paper.version == 1 and paper.doi is None


def test_storage_idempotent_and_version_aware(tmp_path):
    db = tmp_path / "radar.sqlite3"
    papers = [make_paper(i, "2024-01-01") for i in range(3)]
    with connect(db) as conn:
        assert put_papers(conn, papers) == 3
    # Replaying identical input adds no new unique papers.
    with connect(db) as conn:
        put_papers(conn, papers)
    assert count_papers(db) == 3
    # A newer version replaces; an older version does not overwrite.
    newer = make_paper(0, "2024-01-01", version=3)
    older = make_paper(0, "2024-01-01", version=2)
    with connect(db) as conn:
        put_papers(conn, [newer])
        put_papers(conn, [older])
    stored = {p.paper_id: p for p in list_papers(db)}
    assert stored["2401.00000"].version == 3
    assert count_papers(db) == 3


def test_enrichment_persists_and_survives_restart(tmp_path):
    db = tmp_path / "radar.sqlite3"
    paper = make_paper(1, "2024-01-01")
    with connect(db) as conn:
        put_papers(conn, [paper])
        save_enrichment(
            conn,
            paper.paper_id,
            {"status": "matched", "citations": 7, "affiliations": ["MIT"]},
        )
    # A fresh connection (simulated restart) reads the persisted enrichment.
    loaded = enrichments(db)
    assert loaded[paper.paper_id]["citations"] == 7
    assert list_papers(db)[0].paper_id == paper.paper_id


# --- Increment 2: conservative OpenAlex matching and non-destructive errors ---


def test_match_work_requires_strong_evidence():
    paper = make_paper(5, "2024-01-01")
    # Wrong title, right-ish surname only: must not match.
    weak = [{"title": "Totally different", "authors": "", "publication_year": 2024}]
    assert match_work(paper, weak) == (None, "unmatched")
    # Exact title + surname + near year: single confident match.
    strong = [
        {
            "id": "W1",
            "title": paper.title,
            "authors": "",
            "publication_year": 2024,
            "cited_by_count": 4,
            "authorships": [
                {"author": {"display_name": "Alice Researcher5"}, "institutions": []}
            ],
        }
    ]
    work, status = match_work(paper, strong)
    assert status == "matched" and work["id"] == "W1"
    # Two plausible matches are ambiguous, never silently linked.
    ambiguous = strong + [dict(strong[0], id="W2")]
    assert match_work(paper, ambiguous) == (None, "ambiguous")


def test_fetch_metadata_unknown_citation_stays_unknown(monkeypatch):
    paper = make_paper(6, "2024-01-01")

    def handler(request: httpx.Request) -> httpx.Response:
        # Matched work but no citation field: citations must stay None.
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "id": "W9",
                        "title": paper.title,
                        "publication_year": 2024,
                        "authorships": [
                            {
                                "author": {"display_name": "Zed Researcher6"},
                                "institutions": [{"display_name": "ETH"}],
                            }
                        ],
                    }
                ]
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    result = fetch_metadata(paper, client)
    assert result["status"] == "matched"
    assert result["citations"] is None  # unknown, not zero
    assert result["affiliations"] == ["ETH"]


def test_fetch_metadata_error_does_not_raise(monkeypatch):
    paper = make_paper(7, "2024-01-01")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    # Avoid real sleeps during bounded retry.
    monkeypatch.setattr("research_radar.api.openalex_client.time.sleep", lambda s: None)
    result = fetch_metadata(paper, client)
    assert result["status"] == "error"
    assert result["citations"] is None
    assert "HTTP 500" in result["error"]


# --- Increment 2/3: resumable historical collection with interruption recovery ---


def _arxiv_result(index: int, category: str, published: datetime):
    import arxiv

    pid = f"2401.{index:05d}"
    return arxiv.Result(
        entry_id=f"http://arxiv.org/abs/{pid}v1",
        title=f"Paper {index} on learning",
        summary="A synthetic abstract about models and language.",
        authors=[arxiv.Result.Author("A. Researcher")],
        published=published,
        categories=[category],
    )


def test_collect_history_records_errors_and_resumes(tmp_path, monkeypatch):
    import arxiv

    from research_radar.config import CATEGORIES
    from research_radar.data.history import collect_history, window_snapshot

    db = tmp_path / "radar.sqlite3"
    week = "2024-01-01"  # a Monday
    start = datetime.fromisoformat(week + "T10:00:00+00:00")
    calls = {"n": 0}

    class FakeClient:
        def __init__(self, **kwargs):
            self._session = Mock()

        def results(self, search):
            calls["n"] += 1
            # Fail the very first category window once to exercise error recording.
            if calls["n"] == 1:
                raise RuntimeError("simulated transient arXiv failure")
            idx = calls["n"] * 10
            return iter(
                [
                    _arxiv_result(
                        idx + j, _category_for(search), start + timedelta(days=j)
                    )
                    for j in range(6)
                ]
            )

    def _category_for(search):
        for category in CATEGORIES:
            if f"cat:{category}" in search.query:
                return category
        return CATEGORIES[0]

    monkeypatch.setattr(arxiv, "Client", FakeClient)
    report = collect_history(db, [week], per_category=5)
    assert len(report["errors"]) == 1
    assert report["completed"] == len(CATEGORIES) - 1

    # Resume: previously completed windows are skipped, the failed one retried.
    report2 = collect_history(db, [week], per_category=5)
    assert report2["resumed"] == len(CATEGORIES) - 1
    assert report2["completed"] == 1

    coverage, ids = window_snapshot(db, [week], per_category=5)
    assert coverage[week]["observed"] is True
    assert len(ids) == count_papers(db) > 0


# --- Option A: full date-range collection (no cap) ---


def test_min_two_week_range_enforced(tmp_path):
    """Both collection and analysis reject a range under two weeks, at the source."""
    from datetime import date

    from research_radar.analysis.history_analysis import run_range_analysis
    from research_radar.config import Settings
    from research_radar.data.history import collect_range

    db = tmp_path / "radar.sqlite3"
    with pytest.raises(ValueError, match="at least two weeks"):
        collect_range(db, date(2024, 1, 1), date(2024, 1, 10), per_week=50)
    with pytest.raises(ValueError, match="at least two weeks"):
        run_range_analysis(
            db, Settings(data_dir=tmp_path), date(2024, 1, 1), date(2024, 1, 10)
        )


def test_weeks_in_range_only_full_weeks():
    from datetime import date

    from research_radar.data.history import weeks_in_range

    # 2024-01-01 is a Monday. A 3-week span yields 3 Monday week-starts.
    weeks = weeks_in_range(date(2024, 1, 1), date(2024, 1, 22))
    assert weeks == ["2024-01-01", "2024-01-08", "2024-01-15"]
    # A sub-week span has no complete week.
    import pytest as _pytest

    with _pytest.raises(ValueError, match="no complete week"):
        weeks_in_range(date(2024, 1, 1), date(2024, 1, 4))


def test_collect_range_stores_all_weeks(tmp_path, monkeypatch):
    import arxiv

    from research_radar.config import CATEGORIES
    from research_radar.data.history import collect_range
    from research_radar.data.storage import count_papers

    db = tmp_path / "radar.sqlite3"
    # Two weeks: 2024-01-01 and 2024-01-08 (both Mondays).
    w1 = datetime.fromisoformat("2024-01-01T00:00:00+00:00")
    counter = {"i": 0}

    class FakeClient:
        def __init__(self, **kwargs):
            self._session = Mock()

        def results(self, search):
            cat = next(c for c in CATEGORIES if f"cat:{c}" in search.query)
            # 2 papers per category per week window, dated inside that window.
            import re

            m = re.search(r"\[(\d{8})", search.query)
            day = datetime.strptime(m.group(1), "%Y%m%d").replace(tzinfo=UTC)
            out = []
            for j in range(2):
                counter["i"] += 1
                out.append(_arxiv_result(counter["i"], cat, day + timedelta(days=j)))
            return iter(out)

    monkeypatch.setattr(arxiv, "Client", FakeClient)
    report = collect_range(db, w1.date(), w1.date() + timedelta(days=14), per_week=100)
    # Both weeks populated (per-week collection, not global newest-N).
    assert set(report["per_week_counts"]) == {"2024-01-01", "2024-01-08"}
    assert all(n > 0 for n in report["per_week_counts"].values())
    assert report["capped"] is False
    assert count_papers(db) == report["stored"] > 0


def test_collect_range_caps_per_week(tmp_path, monkeypatch):
    import re

    import arxiv

    from research_radar.config import CATEGORIES
    from research_radar.data.history import collect_range

    db = tmp_path / "radar.sqlite3"
    w1 = datetime.fromisoformat("2024-01-01T00:00:00+00:00")

    class FloodClient:
        def __init__(self, **kwargs):
            self._session = Mock()

        def results(self, search):
            cat = next(c for c in CATEGORIES if f"cat:{c}" in search.query)
            m = re.search(r"\[(\d{8})", search.query)
            day = datetime.strptime(m.group(1), "%Y%m%d").replace(tzinfo=UTC)
            base = CATEGORIES.index(cat) * 1000 + day.day * 10
            limit = min(search.max_results, 10)
            return iter(
                _arxiv_result(base + j, cat, day + timedelta(days=j))
                for j in range(limit)
            )

    monkeypatch.setattr(arxiv, "Client", FloodClient)
    # Two weeks, per-week cap of 5 → each week truncated to 5, both populated.
    report = collect_range(db, w1.date(), w1.date() + timedelta(days=14), per_week=5)
    assert report["capped"] is True
    assert set(report["truncated_weeks"]) == {"2024-01-01", "2024-01-08"}
    assert report["per_week_counts"]["2024-01-01"] == 5
    assert report["per_week_counts"]["2024-01-08"] == 5
    assert report["stored"] == 10


def test_range_analysis_on_valid_two_week_range(tmp_path, monkeypatch):
    """Analysis runs on a valid >=2-week range and fits topics over its papers."""
    from datetime import date

    import numpy as np

    from research_radar.analysis import history_analysis
    from research_radar.config import Settings
    from research_radar.data.storage import connect, put_papers

    db = tmp_path / "radar.sqlite3"
    # 18 papers split across two full weeks: 2024-01-01 and 2024-01-08.
    papers = []
    for i in range(9):
        papers.append(
            Paper(
                paper_id=f"2402.{i:05d}",
                title=f"Study {i}",
                abstract=f"Abstract {i} about models.",
                authors=["A. B"],
                published="2024-01-02T09:00:00+00:00",
                categories=["cs.LG"],
                url=f"https://arxiv.org/abs/2402.{i:05d}",
            )
        )
    for i in range(9, 18):
        papers.append(
            Paper(
                paper_id=f"2402.{i:05d}",
                title=f"Study {i}",
                abstract=f"Abstract {i} about models.",
                authors=["A. B"],
                published="2024-01-09T09:00:00+00:00",
                categories=["cs.LG"],
                url=f"https://arxiv.org/abs/2402.{i:05d}",
            )
        )
    with connect(db) as conn:
        put_papers(conn, papers)

    monkeypatch.setattr(
        history_analysis,
        "encode_abstracts",
        lambda texts, settings: np.ones((len(texts), 3)),
    )
    monkeypatch.setattr(
        history_analysis,
        "discover_topics",
        lambda papers, emb, settings: {
            "assignments": [0] * len(papers),
            "topics": [
                {
                    "topic_id": 0,
                    "count": len(papers),
                    "keywords": ["x"],
                    "label": "x",
                    "name": "x",
                    "representative_ids": [papers[0].paper_id],
                }
            ],
            "parameters": {},
        },
    )
    monkeypatch.setattr(history_analysis, "_name_topics", lambda topics, papers: None)

    analysis = history_analysis.run_range_analysis(
        db, Settings(data_dir=tmp_path), date(2024, 1, 1), date(2024, 1, 15)
    )
    assert analysis["paper_count"] == 18
    assert analysis["topics"][0]["topic_id"] == 0
    # Two full weeks are analyzed.
    assert analysis["weeks"] == ["2024-01-01", "2024-01-08"]
    assert len(analysis["trends"]) > 0


# --- Increment 3: hand-calculated trend fixtures ---


def test_weekly_trends_hand_calculated():
    w1, w2 = "2024-01-01", "2024-01-08"
    # Week 1: 4 papers topic 0, 6 papers topic 1 (total 10).
    # Week 2: 8 papers topic 0, 2 papers topic 1 (total 10).
    papers, labels = [], []
    for i in range(4):
        papers.append(make_paper(i, w1))
        labels.append(0)
    for i in range(6):
        papers.append(make_paper(10 + i, w1))
        labels.append(1)
    for i in range(8):
        papers.append(make_paper(20 + i, w2))
        labels.append(0)
    for i in range(2):
        papers.append(make_paper(30 + i, w2))
        labels.append(1)
    coverage = {
        w1: {"observed": True, "partial": False},
        w2: {"observed": True, "partial": False},
    }
    rows = weekly_trends(
        papers, labels, [w1, w2], coverage, min_support=3, threshold_pp=2.0
    )
    by_key = {(r["week"], r["topic_id"]): r for r in rows}
    # Topic 0: 0.4 -> 0.8, +40 pp, emerging.
    t0 = by_key[(w2, 0)]
    assert t0["prevalence"] == pytest.approx(0.8)
    assert t0["change_pp"] == pytest.approx(40.0)
    assert t0["growth_percent"] == pytest.approx(100.0)
    assert t0["status"] == "emerging"
    # Topic 1: 0.6 -> 0.2, -40 pp, fading.
    t1 = by_key[(w2, 1)]
    assert t1["change_pp"] == pytest.approx(-40.0)
    assert t1["status"] == "fading"
    # First week has no prior comparable week.
    assert by_key[(w1, 0)]["status"] == "insufficient evidence"


def test_weekly_trends_missing_week_not_zero():
    w1, w2 = "2024-01-01", "2024-01-08"
    papers = [make_paper(i, w1) for i in range(6)]
    labels = [0] * 6
    # Week 2 not observed (collection gap): must not be compared as a decline.
    coverage = {
        w1: {"observed": True, "partial": False},
        w2: {"observed": False, "partial": False},
    }
    rows = weekly_trends(papers, labels, [w1, w2], coverage)
    week2 = [r for r in rows if r["week"] == w2][0]
    assert week2["prevalence"] is None
    assert week2["change_pp"] is None
    assert week2["status"] == "insufficient evidence"


def test_weekly_trends_zero_baseline_flagged():
    w1, w2 = "2024-01-01", "2024-01-08"
    # Topic 1 absent in week 1, present in week 2: zero baseline, growth undefined.
    papers = [make_paper(i, w1) for i in range(5)] + [
        make_paper(10 + i, w2) for i in range(5)
    ]
    labels = [0] * 5 + [1, 1, 1, 0, 0]
    coverage = {w: {"observed": True, "partial": False} for w in (w1, w2)}
    rows = weekly_trends(papers, labels, [w1, w2], coverage, min_support=3)
    row = [r for r in rows if r["week"] == w2 and r["topic_id"] == 1][0]
    assert row["zero_baseline"] is True
    assert row["growth_percent"] is None
    assert row["change_pp"] is not None


def test_week_boundary_helpers():
    assert (
        monday(datetime.fromisoformat("2024-01-03").date()).isoformat() == "2024-01-01"
    )
    assert week_of("2024-01-04T23:00:00+00:00") == "2024-01-01"


# --- Increment 4: digest grounding, validation, and failure handling ---


def _analysis_fixture():
    w1, w2 = "2024-01-01", "2024-01-08"
    papers = [make_paper(i, w1) for i in range(5)] + [
        make_paper(10 + i, w2) for i in range(5)
    ]
    labels = [0, 0, 0, 1, 1, 0, 0, 1, 1, 1]
    coverage = {
        w: {"observed": True, "partial": False, "collected": 5} for w in (w1, w2)
    }
    trends = weekly_trends(papers, labels, [w1, w2], coverage)
    analysis = {
        "schema_version": 1,
        "analysis_id": "AID",
        "weeks": [w1, w2],
        "paper_ids": [p.paper_id for p in papers],
        "assignments": labels,
        "topics": [
            {
                "topic_id": 0,
                "count": 5,
                "keywords": ["x"],
                "representative_ids": [papers[0].paper_id],
            },
            {
                "topic_id": 1,
                "count": 5,
                "keywords": ["y"],
                "representative_ids": [papers[3].paper_id],
            },
        ],
        "coverage": coverage,
        "trends": trends,
    }
    return analysis, {p.paper_id: p for p in papers}


def test_parse_response_drops_invalid():
    text = (
        '{"summary": "Great week.", '
        '"citations": ["2401.00000", "9999.99999", "2401.00000"]}'
    )
    prose, valid, invalid = _parse_response(text, {"2401.00000"})
    assert prose == "Great week."
    assert valid == ["2401.00000"]  # deduplicated
    assert invalid == ["9999.99999"]


def test_parse_response_rejects_malformed_json():
    with pytest.raises(DigestError, match="malformed JSON"):
        _parse_response("not json at all", {"2401.00000"})


def test_build_evidence_rejects_unknown_week():
    analysis, by_id = _analysis_fixture()
    with pytest.raises(DigestError, match="not part of analysis"):
        build_evidence(analysis, "2024-02-01", by_id)


def test_generate_digest_validates_references(monkeypatch):
    analysis, by_id = _analysis_fixture()
    valid_id = analysis["paper_ids"][0]
    fake_response = (
        '{"summary": "Models advanced this week.", '
        f'"citations": ["{valid_id}", "1234.56789"]}}'
    )
    monkeypatch.setattr(
        "research_radar.llm.summarizer._call_gemini",
        lambda prompt, settings: fake_response,
    )
    settings = LLMSettings(api_key="test-key")
    digest = generate_digest(analysis, "2024-01-01", by_id, settings)
    cited_ids = [c["paper_id"] for c in digest["citations"]]
    assert valid_id in cited_ids
    assert "1234.56789" not in cited_ids
    assert "1234.56789" in digest["dropped_citations"]
    # Numbers are rendered deterministically, not taken from the model.
    assert "collected papers" in digest["metrics_markdown"]
    assert digest["provenance"]["model"] == settings.model


def test_generate_digest_without_credential_raises():
    analysis, by_id = _analysis_fixture()
    settings = LLMSettings(api_key=None)
    with pytest.raises(DigestError, match="No LLM credential"):
        generate_digest(analysis, "2024-01-01", by_id, settings)


def test_generate_digest_provider_error(monkeypatch):
    analysis, by_id = _analysis_fixture()

    def boom(prompt, settings):
        raise DigestError("Gemini returned HTTP 503.")

    monkeypatch.setattr("research_radar.llm.summarizer._call_gemini", boom)
    with pytest.raises(DigestError, match="503"):
        generate_digest(analysis, "2024-01-01", by_id, LLMSettings(api_key="k"))


def test_llm_settings_alias(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("LLM_API_KEY", "alias-key")
    settings = load_llm_settings()
    assert settings.configured and settings.api_key == "alias-key"
    monkeypatch.setenv("GEMINI_API_KEY", "primary")
    assert load_llm_settings().api_key == "primary"


# --- Increment 5: evaluation helpers ---


def test_adjusted_rand_identity_and_permutation():
    a = [0, 0, 1, 1]
    b = [1, 1, 0, 0]  # same partition, relabeled
    assert compare_on_bertopic_members(a, b) == pytest.approx(1.0)


def test_compare_excludes_bertopic_outliers():
    bt = [-1, 0, 0, 1, 1]
    base = [9, 0, 0, 1, 1]  # differs only on the outlier position
    assert compare_on_bertopic_members(bt, base) == pytest.approx(1.0)


def test_classification_agreement():
    a = [{"week": "w", "topic_id": 0, "status": "emerging"}]
    b = [{"week": "w", "topic_id": 0, "status": "fading"}]
    report = classification_agreement(a, b)
    assert report["compared"] == 1 and report["agreements"] == 0
    assert report["changed"][0]["from"] == "emerging"


def test_audit_digest_resolves_citations():
    digest = {
        "digest_id": "D1",
        "week": "2024-01-01",
        "citations": [
            {"paper_id": "2401.00000", "url": "u"},
            {"paper_id": "x", "url": "u"},
        ],
        "dropped_citations": ["bad"],
    }
    report = audit_digest(digest, {"2401.00000"})
    assert report["supported"] == 1 and report["unsupported"] == 1
    assert report["dropped_at_generation"] == ["bad"]
