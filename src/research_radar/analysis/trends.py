"""Retrospective weekly topic prevalence with explicit, documented rules.

Definitions used throughout (all deterministic and testable):

* **Week** - an ISO week identified by its Monday in UTC. A paper's week is the
  Monday of its publication date converted to UTC.
* **Denominator** - the total number of collected papers in a week, including
  topic ``-1`` outliers. Prevalence is a topic's share of that week's collected
  sample, not of the whole arXiv population.
* **Comparable pair** - two adjacent (7 days apart) weeks that are both fully
  ``observed``, neither ``partial``, and both have a nonzero denominator. Growth
  and classification are only computed for comparable pairs; otherwise the status
  is ``insufficient evidence`` and numeric deltas are ``None`` (never a misleading
  zero or infinity).
* **Zero baseline** - a comparable pair where the earlier week has zero papers in
  the topic. Growth percent is left ``None`` (undefined ratio) and flagged, while
  the percentage-point change is still defined.
* **Classification** - with at least ``min_support`` combined papers across the
  pair: ``emerging`` if the change rises by at least ``threshold_pp`` points,
  ``fading`` if it falls by at least that, otherwise ``stable``.

Comparisons assume one shared topic model across the corpus, so topic IDs are the
same entity in every week. These are retrospective descriptions of a sampled
corpus, not forecasts or population-level claims.
"""

from collections import Counter
from datetime import UTC, date, datetime, timedelta

from research_radar.data.ingestion import Paper


def monday(value: date) -> date:
    """Return the Monday of the ISO week containing ``value``."""
    return value - timedelta(days=value.weekday())


def week_of(published: str) -> str:
    """Return the ISO date of the Monday of a paper's (UTC) publication week."""
    moment = datetime.fromisoformat(published).astimezone(UTC).date()
    return monday(moment).isoformat()


def weekly_trends(
    papers: list[Paper],
    labels: list[int],
    weeks: list[str],
    coverage: dict,
    min_support: int = 3,
    threshold_pp: float = 2.0,
) -> list[dict]:
    """Compute per-(week, topic) prevalence, growth, and a trend classification."""
    if len(papers) != len(labels) or not weeks:
        raise ValueError(
            "Aligned papers/labels and a nonempty week range are required."
        )
    if weeks != sorted(set(weeks)) or any(
        date.fromisoformat(w).weekday() for w in weeks
    ):
        raise ValueError("Weeks must be sorted, unique Monday dates.")
    if min_support < 1 or threshold_pp <= 0:
        raise ValueError("Support and change threshold must be positive.")

    totals = Counter(week_of(p.published) for p in papers)
    counts = Counter(
        (week_of(p.published), label) for p, label in zip(papers, labels, strict=True)
    )
    topics = sorted(set(labels) - {-1})
    rows: list[dict] = []
    for index, week in enumerate(weeks):
        previous = weeks[index - 1] if index else None
        adjacent = bool(
            previous
            and date.fromisoformat(week) - date.fromisoformat(previous)
            == timedelta(days=7)
        )
        cov = coverage.get(week, {})
        observed = bool(cov.get("observed"))
        partial = bool(cov.get("partial"))
        total = totals[week]
        prev_cov = coverage.get(previous, {}) if previous else {}
        for topic in topics:
            count = counts[week, topic]
            prevalence = count / total if observed and total else None
            prev_total = totals[previous] if previous else 0
            prev_count = counts[previous, topic] if previous else 0
            comparable = bool(
                adjacent
                and observed
                and not partial
                and prev_cov.get("observed")
                and not prev_cov.get("partial")
                and total
                and prev_total
            )
            delta = None
            growth = None
            if comparable:
                prev_prevalence = prev_count / prev_total
                delta = (prevalence - prev_prevalence) * 100
                if prev_count:
                    growth = ((prevalence / prev_prevalence) - 1) * 100
            status = "insufficient evidence"
            if comparable and count + prev_count >= min_support:
                if delta >= threshold_pp:
                    status = "emerging"
                elif delta <= -threshold_pp:
                    status = "fading"
                else:
                    status = "stable"
            rows.append(
                {
                    "week": week,
                    "topic_id": topic,
                    "count": count,
                    "total": total,
                    "prevalence": prevalence,
                    "change_pp": delta,
                    "growth_percent": growth,
                    "status": status,
                    "zero_baseline": bool(comparable and prev_count == 0),
                    "coverage": cov,
                }
            )
    return rows
