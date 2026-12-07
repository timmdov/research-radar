"""Resumable, bounded historical collection and persistent enrichment.

Collection walks a fixed list of ISO week-start (Monday, UTC) dates and, for each
(week, category) pair, fetches a bounded per-category sample from arXiv restricted
to that week's submission window. Each completed pair is checkpointed in the
``windows`` table together with its papers in one transaction, so an interrupted
run resumes without refetching finished windows or writing duplicate papers.

Coverage is recorded explicitly: a missing window is not a zero publication count,
and a window whose end is still in the future is flagged ``partial``. Sampling is a
bounded slice of each week, not the full arXiv population, which the dashboard
states plainly.
"""

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import arxiv
import httpx

from research_radar.analysis.trends import monday
from research_radar.api.arxiv_client import TimeoutAdapter
from research_radar.api.openalex_client import fetch_metadata
from research_radar.config import CATEGORIES
from research_radar.data.ingestion import normalize
from research_radar.data.storage import (
    connect,
    list_papers,
    now,
    put_papers,
    save_enrichment,
)

# The corpus must span at least this many days so weekly trends have two weeks to
# compare. Enforced in both collection and analysis, not just in the UI.
MIN_RANGE_DAYS = 14


def historical_weeks(count: int, end: date | None = None) -> list[str]:
    """Return ``count`` consecutive Monday week-starts ending at the given week.

    The most recent week is the Monday of ``end`` (today in UTC by default).
    """
    if not 2 <= count <= 52:
        raise ValueError("Choose between 2 and 52 historical weeks.")
    last = monday(end or datetime.now(UTC).date())
    return [(last - timedelta(weeks=i)).isoformat() for i in range(count - 1, -1, -1)]


def weeks_in_range(start: date, end: date) -> list[str]:
    """Return the ISO Monday week-starts of every full week inside ``[start, end)``.

    Only weeks fully contained in the range are included. Kept for callers that
    specifically need complete weeks.
    """
    if end <= start:
        raise ValueError("End date must be after start date.")
    weeks: list[str] = []
    week = monday(start)
    while week + timedelta(days=7) <= end:
        if week >= start:
            weeks.append(week.isoformat())
        week = week + timedelta(days=7)
    if not weeks:
        raise ValueError(
            "The range contains no complete week. Pick at least a 7-day span "
            "aligned to cover a full Monday-to-Sunday week."
        )
    return weeks


def weeks_touching_range(start: date, end: date) -> list[str]:
    """Return the ISO Monday week-starts of every week overlapping ``[start, end)``.

    Includes partial edge weeks (e.g. the current in-progress week), so a timeline
    like "this week" or "this month" still yields weeks to analyze. Partial weeks
    are flagged downstream and never classified as emerging/fading.
    """
    if end <= start:
        raise ValueError("End date must be after start date.")
    weeks: list[str] = []
    week = monday(start)
    while week < end:
        weeks.append(week.isoformat())
        week = week + timedelta(days=7)
    return weeks


def collect_history(path: Path, weeks: list[str], per_category: int = 15) -> dict:
    """Collect a bounded per-category sample for each week; resume finished windows.

    Returns a report with counts of completed windows, resumed (already present)
    windows, and per-window errors. Errored windows are retried on the next run.
    """
    if not 5 <= per_category <= 200:
        raise ValueError("Per-category weekly sample must be between 5 and 200.")
    if not weeks:
        raise ValueError("At least one week is required.")

    client = arxiv.Client(
        page_size=min(per_category + 1, 100), delay_seconds=3.1, num_retries=2
    )
    client._session.mount("https://", TimeoutAdapter())
    client._session.mount("http://", TimeoutAdapter())
    report: dict = {"completed": 0, "resumed": 0, "errors": []}
    try:
        for week in weeks:
            start = date.fromisoformat(week)
            if start.weekday() != 0:
                raise ValueError("Historical windows must start on Monday.")
            window_end = start + timedelta(days=7)
            for category in CATEGORIES:
                key = f"{week}:{category}:{per_category}"
                with connect(path) as db:
                    present = db.execute(
                        "SELECT 1 FROM windows WHERE window_key=?", (key,)
                    ).fetchone()
                if present:
                    report["resumed"] += 1
                    continue
                try:
                    papers, rejected, sampled = _fetch_window(
                        client, category, start, window_end, per_category
                    )
                    payload = {
                        "week": week,
                        "category": category,
                        "query": _window_query(category, start, window_end),
                        "limit": per_category,
                        "sampled": sampled,
                        "rejected": rejected,
                        "paper_ids": [p.paper_id for p in papers],
                        "retrieved_at": now(),
                    }
                    # Papers and the checkpoint commit together; a crash before
                    # commit leaves the window unmarked and it retries next run.
                    with connect(path) as db:
                        put_papers(db, papers)
                        db.execute(
                            "INSERT OR REPLACE INTO windows "
                            "(window_key, week, category, payload, completed_at) "
                            "VALUES (?, ?, ?, ?, ?)",
                            (key, week, category, json.dumps(payload), now()),
                        )
                    report["completed"] += 1
                except Exception as exc:  # noqa: BLE001 - recorded, run continues
                    report["errors"].append(
                        {
                            "week": week,
                            "category": category,
                            "error": type(exc).__name__,
                        }
                    )
    finally:
        client._session.close()
    return report


def collect_range(
    path: Path,
    start: date,
    end: date,
    per_week: int = 150,
) -> dict:
    """Collect papers week by week across ``[start, end)`` for the three categories.

    The cap is applied **per ISO week**, not globally: for each week overlapping the
    range, the newest ``per_week`` unique papers (merged across categories) are
    kept. This keeps every week populated so weekly trends have comparable buckets,
    instead of a global newest-N cap that would pile all papers into the most recent
    days. Collection is polite (paced) and resilient: a failed week is recorded and
    the others still store.

    Returns a report with found/stored counts, per-week counts, which weeks were
    truncated by the cap, per-week errors, and rejected records.
    """
    if end <= start:
        raise ValueError("End date must be after start date.")
    if (end - start).days < MIN_RANGE_DAYS:
        raise ValueError(
            f"Select a range of at least two weeks ({MIN_RANGE_DAYS} days): the "
            "trends section needs two weeks to compare emerging vs. fading topics."
        )
    if per_week < 1:
        raise ValueError("The per-week cap must be positive.")

    weeks = weeks_touching_range(start, end)
    client = arxiv.Client(page_size=200, delay_seconds=3.1, num_retries=2)
    client._session.mount("https://", TimeoutAdapter())
    client._session.mount("http://", TimeoutAdapter())
    report: dict = {
        "start": start.isoformat(),
        "end": end.isoformat(),
        "per_week": per_week,
        "found": 0,
        "stored": 0,
        "per_week_counts": {},
        "truncated_weeks": [],
        "rejected": [],
        "errors": [],
    }
    all_papers: list = []
    try:
        for week in weeks:
            wk_start = max(date.fromisoformat(week), start)
            wk_end = min(date.fromisoformat(week) + timedelta(days=7), end)
            week_papers: dict[str, object] = {}
            found_this_week = 0
            for category in CATEGORIES:
                try:
                    records = _fetch_window_records(
                        client, category, wk_start, wk_end, per_week
                    )
                except Exception as exc:  # noqa: BLE001 - recorded; continue
                    report["errors"].append(
                        {
                            "week": week,
                            "category": category,
                            "error": type(exc).__name__,
                            "detail": str(exc),
                        }
                    )
                    records = getattr(exc, "partial_records", [])
                found_this_week += len(records)
                for record in records:
                    try:
                        paper = normalize(record)
                        published = datetime.fromisoformat(paper.published).date()
                        if not wk_start <= published < wk_end:
                            raise ValueError("record outside week")
                        week_papers.setdefault(paper.paper_id, paper)
                    except (ValueError, TypeError, AttributeError) as exc:
                        report["rejected"].append(f"{week}/{category}: {exc}")
            # Newest-first within the week, then keep up to per_week unique papers.
            ordered = sorted(
                week_papers.values(), key=lambda p: p.published, reverse=True
            )
            if len(ordered) > per_week:
                report["truncated_weeks"].append(week)
                ordered = ordered[:per_week]
            report["found"] += found_this_week
            report["per_week_counts"][week] = len(ordered)
            all_papers.extend(ordered)
    finally:
        client._session.close()

    with connect(path) as db:
        report["stored"] = put_papers(db, all_papers)
    report["unique_papers"] = len(all_papers)
    report["capped"] = bool(report["truncated_weeks"])
    return report


def _fetch_window_records(
    client: arxiv.Client, category: str, start: date, end: date, cap: int
) -> list:
    """Fetch up to ``cap`` newest papers for one category within one week window.

    If pagination fails partway (e.g. a read timeout), records gathered so far are
    attached to the exception as ``partial_records`` so the caller keeps them.
    """
    query = _window_query(category, start, end)
    results = client.results(
        arxiv.Search(
            query=query,
            max_results=cap,
            sort_by=arxiv.SortCriterion.SubmittedDate,
            sort_order=arxiv.SortOrder.Descending,
        )
    )
    records: list = []
    try:
        for record in results:
            records.append(record)
            if len(records) >= cap:
                break
    except Exception as exc:  # noqa: BLE001 - keep partial progress for the caller
        exc.partial_records = records  # type: ignore[attr-defined]
        raise
    return records


def _window_query(category: str, start: date, end: date) -> str:
    last_day = end - timedelta(days=1)
    bounds = f"{start:%Y%m%d}0000 TO {last_day:%Y%m%d}2359"
    return f"cat:{category} AND submittedDate:[{bounds}]"


def _fetch_window(
    client: arxiv.Client,
    category: str,
    start: date,
    end: date,
    per_category: int,
) -> tuple[list, list[str], bool]:
    query = _window_query(category, start, end)
    records = list(
        client.results(
            arxiv.Search(
                query=query,
                max_results=per_category + 1,
                sort_by=arxiv.SortCriterion.SubmittedDate,
                sort_order=arxiv.SortOrder.Ascending,
            )
        )
    )
    sampled = len(records) > per_category
    papers = []
    rejected: list[str] = []
    for record in records[:per_category]:
        try:
            paper = normalize(record)
            published = datetime.fromisoformat(paper.published).date()
            if not start <= published < end:
                raise ValueError("API record outside requested publication window")
            papers.append(paper)
        except (ValueError, TypeError, AttributeError) as exc:
            rejected.append(str(exc))
    return papers, rejected, sampled


def window_snapshot(
    path: Path, weeks: list[str], per_category: int | None = None
) -> tuple[dict, set[str]]:
    """Return per-week coverage flags and the set of collected paper IDs.

    Reads whichever checkpoint exists for each (week, category): a date-range
    checkpoint (``range:week:category``) is preferred and treated as complete
    coverage; otherwise a weekly-sample checkpoint (``week:category:limit``) is
    used. ``observed`` is true only when all three categories were collected for the
    week with no rejected records. ``partial`` marks a week whose window has not
    fully elapsed. These flags drive the trend module's comparability rules.
    """
    coverage: dict = {}
    ids: set[str] = set()
    today = datetime.now(UTC).date()
    with connect(path) as db:
        for week in weeks:
            rows = []
            for category in CATEGORIES:
                row = db.execute(
                    "SELECT payload FROM windows WHERE window_key=?",
                    (f"range:{week}:{category}",),
                ).fetchone()
                if row is None:
                    row = db.execute(
                        "SELECT payload FROM windows WHERE window_key LIKE ? "
                        "ORDER BY completed_at DESC LIMIT 1",
                        (f"{week}:{category}:%",),
                    ).fetchone()
                if row:
                    rows.append(json.loads(row["payload"]))
            for row in rows:
                ids.update(row["paper_ids"])
            coverage[week] = {
                "observed": len(rows) == len(CATEGORIES)
                and not any(r["rejected"] for r in rows),
                "sampled": any(r["sampled"] for r in rows),
                "partial": date.fromisoformat(week) + timedelta(days=7) > today,
                "categories_collected": [r["category"] for r in rows],
                "per_category_limit": per_category,
                "rejected_count": sum(len(r["rejected"]) for r in rows),
                "collected": sum(len(r["paper_ids"]) for r in rows),
            }
    return coverage, ids


def enrich_database(path: Path, limit: int = 25, refresh: bool = False) -> dict:
    """Enrich up to ``limit`` stored papers via OpenAlex, skipping done ones.

    Returns a report counting each explicit status. Enrichment is persisted per
    paper so an interrupted enrichment pass resumes where it left off.
    """
    if limit < 1:
        raise ValueError("Enrichment limit must be positive.")
    papers = list_papers(path)
    with connect(path) as db:
        done = {
            row["paper_id"]
            for row in db.execute(
                "SELECT paper_id FROM enrichment WHERE status!='error'"
            )
        }
    selected = [p for p in papers if refresh or p.paper_id not in done][:limit]
    report = {
        "processed": 0,
        "matched": 0,
        "unmatched": 0,
        "ambiguous": 0,
        "error": 0,
    }
    with httpx.Client(timeout=30) as client:
        for paper in selected:
            result = fetch_metadata(paper, client)
            with connect(path) as db:
                save_enrichment(db, paper.paper_id, result)
            report["processed"] += 1
            report[result["status"]] = report.get(result["status"], 0) + 1
    return report
