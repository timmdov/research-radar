"""Orchestrate one versioned analysis over a chosen date range.

Topic discovery works on *any* date range: a single BERTopic model is fit across
every stored paper whose publication date falls in ``[start, end)``, with only a
minimum paper-count floor (BERTopic needs a handful of documents). Week boundaries
are not required for discovery.

Weekly trends are layered on top only where the data supports them: for the full
Monday–Sunday weeks inside the range, the same fit's assignments are bucketed into
weeks and classified emerging/stable/fading. A range with no complete week still
produces topics; its ``trends`` list is simply empty and the dashboard says so.

The result (analysis ID, parameters, coverage, topic summaries, trend rows) is
persisted so the dashboard can show it after a restart without refetching or
retraining.
"""

import time
from datetime import UTC, date, datetime
from pathlib import Path
from uuid import uuid4

from research_radar.analysis.trends import week_of, weekly_trends
from research_radar.config import Settings, load_llm_settings
from research_radar.data.history import MIN_RANGE_DAYS, weeks_touching_range
from research_radar.data.ingestion import Paper
from research_radar.data.storage import list_papers, save_analysis
from research_radar.modeling.embeddings import encode_abstracts
from research_radar.modeling.topics import discover_topics

MIN_PAPERS = 15


def _name_topics(topics: list[dict], papers: list[Paper]) -> str:
    """Attach human topic names best-effort; return the naming status string."""
    from research_radar.llm.summarizer import apply_topic_names, name_topics

    papers_by_id = {paper.paper_id: paper for paper in papers}
    names, status = name_topics(topics, papers_by_id, load_llm_settings())
    apply_topic_names(topics, names)
    return status


def _coverage_from_papers(
    papers: list[Paper], weeks: list[str], start: date, end: date
) -> dict:
    """Build per-week coverage straight from the fit's papers.

    ``collected`` is the number of fit papers whose publication week is that week.
    A week is ``observed`` when it is fully inside the collected range *and* fully
    in the past (a complete, fully-collected week). It is ``partial`` when its span
    reaches beyond the collected end or beyond today, so the week is not finished.
    Deriving these from the papers guarantees the coverage table and the fit never
    disagree.
    """
    from collections import Counter
    from datetime import timedelta

    today = datetime.now(UTC).date()
    counts = Counter(week_of(p.published) for p in papers)
    coverage: dict = {}
    for week in weeks:
        wk_start = date.fromisoformat(week)
        wk_end = wk_start + timedelta(days=7)
        # A week is "observed" (safe to classify for trends) when its full span was
        # inside the collected range and it has already elapsed. It is "partial"
        # only when the collection range clips it (an edge week sticking out of the
        # range) or when it has not finished yet. A complete past week sitting
        # inside the range is observed even if the range's endpoints are mid-week.
        clipped = wk_start < start or wk_end > end
        finished = wk_end <= today
        observed = bool(finished and not clipped)
        coverage[week] = {
            "collected": counts.get(week, 0),
            "observed": observed,
            "partial": not observed,
        }
    return coverage


def run_range_analysis(
    path: Path,
    settings: Settings,
    start: date,
    end: date,
    min_support: int = 3,
    threshold_pp: float = 2.0,
) -> dict:
    """Fit one topic model over all stored papers in ``[start, end)``.

    Requires at least :data:`MIN_PAPERS` papers in the range (a topic-model floor,
    not a week rule). Weekly trends are computed for the full weeks inside the range
    when there are any; otherwise ``trends`` and ``coverage`` are empty.
    """
    if end <= start:
        raise ValueError("End date must be after start date.")
    if (end - start).days < MIN_RANGE_DAYS:
        raise ValueError(
            f"Select a range of at least two weeks ({MIN_RANGE_DAYS} days): the "
            "trends section needs two weeks to compare emerging vs. fading topics."
        )

    stored = list_papers(path)
    papers = [
        p for p in stored if start <= datetime.fromisoformat(p.published).date() < end
    ]
    papers.sort(key=lambda p: (p.published, p.paper_id))
    if len(papers) < MIN_PAPERS:
        raise ValueError(
            f"Only {len(papers)} collected papers in {start}..{end}; need at least "
            f"{MIN_PAPERS} to fit topics. Collect a wider range or raise the cap."
        )

    embeddings = encode_abstracts([p.abstract for p in papers], settings)
    fit_started = time.perf_counter()
    topic_result = discover_topics(papers, embeddings, settings)
    fit_runtime = round(time.perf_counter() - fit_started, 3)
    naming_status = _name_topics(topic_result["topics"], papers)
    labels = topic_result["assignments"]

    # Weekly trends over every week overlapping the range, including the partial
    # current week. Coverage is derived directly from the papers in this fit (not a
    # separate checkpoint table), so counts can never contradict the corpus.
    # Partial/under-collected weeks are flagged and never classified as
    # emerging/fading by weekly_trends. Discovery never depends on this.
    try:
        weeks = weeks_touching_range(start, end)
    except ValueError:
        weeks = []
    if weeks:
        coverage = _coverage_from_papers(papers, weeks, start, end)
        trends = weekly_trends(
            papers, labels, weeks, coverage, min_support, threshold_pp
        )
    else:
        coverage, trends = {}, []

    analysis = {
        "schema_version": 1,
        "analysis_id": datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        + "-"
        + uuid4().hex[:8],
        "created_at": datetime.now(UTC).isoformat(),
        "range": [start.isoformat(), end.isoformat()],
        "weeks": weeks,
        "paper_count": len(papers),
        "fit_runtime_seconds": fit_runtime,
        "topic_naming_status": naming_status,
        "paper_ids": [p.paper_id for p in papers],
        "assignments": labels,
        "topics": topic_result["topics"],
        "topic_parameters": topic_result["parameters"],
        "settings": settings.parameters(),
        "coverage": coverage,
        "trend_rules": {
            "min_support": min_support,
            "threshold_pp": threshold_pp,
            "denominator": "collected papers per week including outliers",
            "comparison": "adjacent fully observed non-partial weeks, one shared fit",
        },
        "trends": trends,
    }
    save_analysis(path, analysis)
    return analysis


def run_historical_analysis(
    path: Path,
    settings: Settings,
    weeks: list[str],
    per_category: int | None = None,
    min_support: int = 3,
    threshold_pp: float = 2.0,
) -> dict:
    """Backward-compatible wrapper: analyze the span covered by ``weeks``.

    Kept for the CLI and existing callers that pass a week list. It delegates to
    :func:`run_range_analysis` over the span from the first week's Monday to the end
    of the last week.
    """
    from datetime import timedelta

    if not weeks:
        raise ValueError("At least one week is required.")
    start = date.fromisoformat(weeks[0])
    end = date.fromisoformat(weeks[-1]) + timedelta(days=7)
    return run_range_analysis(path, settings, start, end, min_support, threshold_pp)
