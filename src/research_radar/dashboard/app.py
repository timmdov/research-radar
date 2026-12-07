"""Streamlit dashboard: one scrolling research page plus an evaluation tab.

The main tab reads top to bottom as the project's flow: discover topics over a
chosen date range, explore weekly trends on a timeline preset, then read the
weekly digest. A second tab holds the BERTopic-vs-baseline evaluation.

Every network call, model fit, or LLM request runs only on an explicit button
press and the result is held in SQLite / session state, so a Streamlit rerun never
refetches papers, retrains a model, or calls the LLM. Sections degrade gracefully:
empty, partial-coverage, and failure states are shown instead of crashing, and one
section's failure does not break the others.
"""

from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd
import streamlit as st

from research_radar.config import load_llm_settings, load_settings


def _topic_name(topic: dict) -> str:
    """Human name for a topic record, with keyword-label and ID fallbacks."""
    if topic.get("topic_id") == -1:
        return "Outliers (unassigned)"
    return topic.get("name") or topic.get("label") or f"topic {topic.get('topic_id')}"


# ---------------------------------------------------------------------------
# Section 1 — Topic discovery (date range + newest-N cap)
# ---------------------------------------------------------------------------


def _discovery_section(settings) -> None:
    from research_radar.analysis.history_analysis import run_range_analysis
    from research_radar.data.history import collect_range
    from research_radar.data.storage import get_analysis, list_analyses

    db = settings.database_path
    st.header("1 · Topic discovery")
    st.write(
        "Pick a date range and a paper cap. The app collects those arXiv papers "
        "(cs.AI, cs.LG, cs.CL) into a local database, embeds the abstracts, and "
        "discovers topics with BERTopic. This corpus also feeds the trends and "
        "digest below."
    )
    today = datetime.now(UTC).date()
    c1, c2, c3 = st.columns(3)
    # The "To" date comes first in intent; "From" must be >= 2 weeks before it so
    # the corpus always spans the two weeks section 2's trends need to compare.
    end = c2.date_input("To", today, max_value=today, key="rd_end")
    start = c1.date_input(
        "From",
        end - timedelta(days=21),
        max_value=end - timedelta(days=14),
        key="rd_start",
    )
    st.caption(
        "Pick a start at least two weeks before the end date — trends need two "
        "weeks to compare emerging vs. fading."
    )
    cap = c3.number_input(
        "Max papers per week",
        min_value=10,
        max_value=1000,
        value=150,
        step=25,
        key="rd_cap",
        help=(
            "Applied per ISO week, so every week in the range is populated and "
            "weekly trends stay comparable. If a week has more, its newest N are "
            "kept. Higher = fuller coverage but slower collection."
        ),
    )
    if st.button("Collect & discover topics", type="primary", key="rd_run"):
        if (end - start).days < 14:
            st.error(
                "Select a range of at least two weeks (start ≥ 14 days before end) "
                "so the trends section has two weeks to compare."
            )
        else:
            # Snap to whole ISO weeks so trends never clip an edge week. The range
            # becomes [Monday of From, Monday after To), clamped so we never ask for
            # future dates. Date pickers are inclusive; this also includes the end
            # day's papers.
            from research_radar.analysis.trends import monday

            w_start = monday(start)
            w_end = monday(end) + timedelta(days=7)
            w_end = min(w_end, today + timedelta(days=1))
            if (w_start, w_end) != (start, end + timedelta(days=1)):
                st.caption(
                    f"Collecting whole weeks {w_start} … {w_end - timedelta(days=1)} "
                    "so weekly trends are not clipped."
                )
            try:
                with st.spinner("Collecting papers from arXiv (polite pacing)…"):
                    report = collect_range(db, w_start, w_end, int(cap))
                _report_collection(report)
                with st.spinner("Embedding abstracts and fitting BERTopic…"):
                    analysis = run_range_analysis(db, settings, w_start, w_end)
                st.session_state["analysis_id"] = analysis["analysis_id"]
                st.success(
                    f"Discovered {_topic_count(analysis)} topics from "
                    f"{analysis['paper_count']} papers."
                )
            except (ValueError, RuntimeError, OSError) as exc:
                st.error(f"Topic discovery failed: {exc}")

    analysis = _current_analysis(db, get_analysis, list_analyses)
    if analysis is None:
        st.info("No topics yet. Choose a range and press the button above.")
        return
    _render_topics(analysis)


def _report_collection(report: dict) -> None:
    per_week = ", ".join(
        f"{w}: {n}" for w, n in sorted(report["per_week_counts"].items())
    )
    st.caption(
        f"Stored {report['stored']} unique papers across "
        f"{len(report['per_week_counts'])} week(s). Per week — {per_week}."
    )
    if report["capped"]:
        st.warning(
            f"These weeks had more than {report['per_week']} papers each and were "
            f"capped to the newest {report['per_week']}: "
            f"{', '.join(report['truncated_weeks'])}. Raise the per-week cap for "
            "fuller coverage; counts stay comparable because every week uses the "
            "same cap."
        )
    if report.get("errors"):
        weeks = sorted({e["week"] for e in report["errors"]})
        st.warning(
            f"Some fetches failed for week(s) {', '.join(weeks)}; papers already "
            "fetched were stored. Re-run to complete."
        )


def _render_topics(analysis: dict) -> None:
    from research_radar.data.storage import enrichments, list_papers

    db_papers = {p.paper_id: p for p in list_papers(st.session_state["_db"])}
    enriched = enrichments(st.session_state["_db"])
    topics = analysis["topics"]
    labels = analysis["assignments"]
    a, b, c = st.columns(3)
    a.metric("Papers", analysis["paper_count"])
    b.metric("Topics", _topic_count(analysis))
    c.metric("Outliers", labels.count(-1))

    status = analysis.get("topic_naming_status", "ok")
    if status == "no credential":
        st.caption(
            "Topic names are keyword-based. Set GEMINI_API_KEY (or LLM_API_KEY) in "
            ".env for LLM-generated names."
        )
    elif status != "ok":
        st.caption(f"Topic names are keyword-based (LLM naming unavailable: {status})")

    options = {t["topic_id"]: t for t in topics}
    selected = st.selectbox(
        "Inspect a topic",
        list(options),
        format_func=lambda tid: _topic_name(options[tid]),
        key="rd_topic",
    )
    topic = options[selected]
    if selected != -1:
        st.markdown(f"### {_topic_name(topic)}")
    st.write(f"{topic['count']} papers · Keywords: " + ", ".join(topic["keywords"]))

    member_ids = [
        pid
        for pid, label in zip(analysis["paper_ids"], labels, strict=True)
        if label == selected
    ]
    rows = []
    for pid in member_ids:
        paper = db_papers.get(pid)
        if paper is None:
            continue
        info = enriched.get(pid, {})
        citations = info.get("citations")
        rows.append(
            {
                "Title": paper.title,
                "Categories": ", ".join(paper.categories),
                "Published": paper.published[:10],
                "Citations": "unknown" if citations is None else str(citations),
                "URL": paper.url,
            }
        )
    st.caption(
        f"{len(rows)} papers in this topic. Citations come from OpenAlex; 'unknown' "
        "means unmatched or not yet enriched, never zero."
    )
    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        column_config={
            "URL": st.column_config.LinkColumn("arXiv"),
            "Title": st.column_config.TextColumn("Title", width="large"),
        },
    )
    with st.expander("Enrich this corpus with OpenAlex (citations + affiliations)"):
        st.caption(
            "Enrichment is a separate, explicit step (OpenAlex requests). It fills "
            "the citation column above for matched papers."
        )
        if st.button("Enrich via OpenAlex", key="rd_enrich"):
            from research_radar.data.history import enrich_database

            try:
                with st.spinner("Enriching stored papers…"):
                    rep = enrich_database(st.session_state["_db"], limit=100)
                st.success(
                    f"Processed {rep['processed']} · matched {rep['matched']}, "
                    f"unmatched {rep['unmatched']}, ambiguous {rep['ambiguous']}, "
                    f"error {rep['error']}. Re-select a topic to see updated counts."
                )
            except (ValueError, RuntimeError, OSError) as exc:
                st.error(f"Enrichment failed: {exc}")


# ---------------------------------------------------------------------------
# Section 2 — Weekly trends (timeline presets)
# ---------------------------------------------------------------------------

_PRESETS = (
    "This week",
    "Last 2 weeks",
    "This month",
    "Last 30 days",
    "This year",
    "All collected",
    "Custom range",
)


def _preset_range(preset: str, today) -> tuple:
    """Map a timeline preset to a (start, end) date pair.

    The end boundary is always today + 1 day so papers submitted today are
    included and in-progress periods (this week/month/year) end at the current
    date instead of a future boundary. ``start`` is None for 'All collected' and
    'Custom range' (the caller supplies it).
    """
    end = today + timedelta(days=1)
    if preset == "This week":
        start = today - timedelta(days=today.weekday())
    elif preset == "Last 2 weeks":
        start = today - timedelta(days=14)
    elif preset == "This month":
        start = today.replace(day=1)
    elif preset == "Last 30 days":
        start = today - timedelta(days=30)
    elif preset == "This year":
        start = today.replace(month=1, day=1)
    else:  # All collected or Custom range
        start = None
    return start, end


def _trends_section(settings) -> None:
    from research_radar.data.storage import get_analysis, list_analyses

    db = settings.database_path
    st.header("2 · Weekly trends")
    st.write(
        "How the topics from section 1 rise and fall across weeks. These use the "
        "same papers and the same topic model you discovered above; the timeline "
        "just zooms into part of that collected corpus — it does not fetch more."
    )
    analysis = _current_analysis(db, get_analysis, list_analyses)
    if analysis is None:
        st.info(
            "No topics yet. Collect a date range and discover topics in section 1 "
            "first — ideally a span of two or more weeks so trends have weeks to "
            "compare."
        )
        return

    all_weeks = analysis.get("weeks", [])
    if not all_weeks:
        st.info(
            "The collected corpus spans no full week, so there is nothing to chart. "
            "Collect a wider range (two or more weeks) in section 1."
        )
        return

    today = datetime.now(UTC).date()
    preset = st.radio("Timeline", _PRESETS, horizontal=True, key="tr_preset")
    start, end = _preset_range(preset, today)
    if preset == "Custom range":
        c1, c2 = st.columns(2)
        start = c1.date_input(
            "From", today - timedelta(days=30), max_value=today, key="tr_from"
        )
        end = c2.date_input("To", today, max_value=today, key="tr_to") + timedelta(
            days=1
        )
    elif preset == "All collected":
        start = None  # no lower bound → show every collected week

    # Filter the collected weeks to the chosen timeline (a view, not a refit).
    weeks = [
        w
        for w in all_weeks
        if (start is None or date.fromisoformat(w) >= start)
        and date.fromisoformat(w) < end
    ]
    if not weeks:
        st.info(
            "No collected weeks fall in this timeline. Pick a wider timeline, or "
            "collect that period in section 1."
        )
        return
    st.caption(
        f"Showing {len(weeks)} of {len(all_weeks)} collected week(s). A partial week "
        "is marked as such and is not labelled emerging or fading."
    )
    _render_trends(analysis, weeks)


def _render_trends(analysis: dict, weeks: list[str] | None = None) -> None:
    week_set = set(weeks) if weeks is not None else None
    trends = [
        r
        for r in analysis.get("trends", [])
        if week_set is None or r["week"] in week_set
    ]
    if not trends:
        st.info(
            "No weekly data in this timeline. Pick a wider timeline or collect more "
            "in section 1."
        )
        return
    # Guard against the misleading empty chart: if the visible weeks hold no
    # collected papers, or only one week has any, say so plainly.
    visible_cov = {
        w: c
        for w, c in analysis["coverage"].items()
        if week_set is None or w in week_set
    }
    weeks_with_papers = [w for w, c in visible_cov.items() if c.get("collected", 0) > 0]
    if not weeks_with_papers:
        st.info(
            "No collected papers fall in this timeline, so there is nothing to plot. "
            "Pick 'All collected' or a timeline that overlaps the weeks you "
            "collected in section 1."
        )
        return
    if len(weeks_with_papers) < 2:
        st.warning(
            f"Only one week ({weeks_with_papers[0]}) has collected papers, so there "
            "is nothing to compare week-over-week yet — emerging/fading needs at "
            "least two collected weeks. Collect a wider date range in section 1 "
            "(e.g. two or more full past weeks) to see trends. The single week's "
            "counts are shown below."
        )
    st.caption(
        f"From the section 1 fit over {analysis['paper_count']} papers · rules: "
        f"{analysis['trend_rules']['comparison']} · "
        f"min support {analysis['trend_rules']['min_support']}, "
        f"threshold {analysis['trend_rules']['threshold_pp']} pp."
    )
    coverage_rows = [
        {
            "Week": week,
            "Collected": cov.get("collected", 0),
            "Observed": cov.get("observed", False),
            "Partial": cov.get("partial", False),
        }
        for week, cov in analysis["coverage"].items()
        if week_set is None or week in week_set
    ]
    st.subheader("Weekly coverage")
    st.caption(
        "A missing or partial week is shown as such and is never read as zero "
        "publications. Counts are a bounded sample, not the full arXiv population."
    )
    st.dataframe(pd.DataFrame(coverage_rows), hide_index=True)

    topic_ids = sorted({r["topic_id"] for r in trends})
    if not topic_ids:
        st.warning("No non-outlier topics were found in this corpus.")
        return
    name_by_id = {t["topic_id"]: _topic_name(t) for t in analysis["topics"]}

    def _name(tid: int) -> str:
        return name_by_id.get(tid, f"topic {tid}")

    prevalence = pd.DataFrame(
        [
            {
                "Week": r["week"],
                "Topic": _name(r["topic_id"]),
                "Prevalence": r["prevalence"]
                if r["prevalence"] is not None
                else np.nan,
            }
            for r in trends
        ]
    )
    st.subheader("Topic prevalence by week")
    st.line_chart(prevalence.pivot(index="Week", columns="Topic", values="Prevalence"))

    # Emerging / fading summary from the most recent comparable week.
    latest = max((r["week"] for r in trends), default=None)
    latest_rows = [r for r in trends if r["week"] == latest]
    emerging = [_name(r["topic_id"]) for r in latest_rows if r["status"] == "emerging"]
    fading = [_name(r["topic_id"]) for r in latest_rows if r["status"] == "fading"]
    cols = st.columns(2)
    cols[0].markdown("**Emerging (latest week)**")
    cols[0].write("\n".join(f"- {n}" for n in emerging) or "_none_")
    cols[1].markdown("**Fading (latest week)**")
    cols[1].write("\n".join(f"- {n}" for n in fading) or "_none_")

    st.subheader("Topic drill-down")
    topic = st.selectbox("Topic", topic_ids, format_func=_name, key="tr_topic")
    topic_rows = [r for r in trends if r["topic_id"] == topic]
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Week": r["week"],
                    "Papers": r["count"],
                    "Total": r["total"],
                    "Prevalence": r["prevalence"],
                    "Change (pp)": r["change_pp"],
                    "Growth %": r["growth_percent"],
                    "Status": r["status"],
                    "Zero baseline": r["zero_baseline"],
                }
                for r in topic_rows
            ]
        ),
        hide_index=True,
    )
    summary = next((t for t in analysis["topics"] if t["topic_id"] == topic), None)
    if summary:
        st.caption("Keywords: " + ", ".join(summary["keywords"]))


# ---------------------------------------------------------------------------
# Section 3 — Weekly digest
# ---------------------------------------------------------------------------


def _digest_section(settings) -> None:
    from research_radar.data.storage import (
        get_analysis,
        list_analyses,
        list_digests,
        list_papers,
        save_digest,
    )
    from research_radar.llm.summarizer import DigestError, generate_digest

    db = settings.database_path
    llm = load_llm_settings()
    st.header("3 · Weekly digest")
    st.write(
        "A grounded 'What's new this week?' summary. Numbers are rendered from the "
        "computed metrics; the model writes only short prose and cites paper IDs, "
        "which are validated against the corpus."
    )
    st.caption(
        f"Provider: {llm.provider} · model: {llm.model} · "
        + ("credential detected" if llm.configured else "no credential configured")
    )
    if not llm.configured:
        st.warning(
            "Set GEMINI_API_KEY (or LLM_API_KEY) in .env to enable generation. "
            "The rest of the page works without it."
        )
    analysis = _current_analysis(db, get_analysis, list_analyses)
    if analysis is None:
        st.info("No analysis yet. Discover topics and analyze trends above first.")
        return
    if not analysis.get("weeks"):
        st.info(
            "The current analysis spans no complete week, so there is no week to "
            "digest. Analyze a range of at least one full week above."
        )
        return
    week = st.selectbox("Week", analysis["weeks"], key="dg_week")
    if st.button(
        "Generate digest", type="primary", key="dg_run", disabled=not llm.configured
    ):
        try:
            papers_by_id = {p.paper_id: p for p in list_papers(db)}
            with st.spinner("Calling the LLM…"):
                digest = generate_digest(analysis, week, papers_by_id, llm)
            save_digest(db, digest)
            st.success("Digest generated and saved.")
        except DigestError as exc:
            st.error(f"Digest generation failed: {exc}")
        except (ValueError, RuntimeError, OSError) as exc:
            st.error(f"Digest generation failed: {exc}")

    digests = list_digests(db, analysis["analysis_id"])
    if not digests:
        st.info("No digests for this analysis yet.")
        return
    st.subheader("Saved digests")
    for digest in digests:
        with st.expander(f"Week {digest['week']} · {digest['generated_at'][:19]}"):
            st.markdown(digest["metrics_markdown"])
            st.markdown("**Summary**")
            st.write(digest["summary"] or "_(no prose returned)_")
            if digest["citations"]:
                st.markdown("**References**")
                for citation in digest["citations"]:
                    st.markdown(f"- [{citation['paper_id']}]({citation['url']})")
            if digest["dropped_citations"]:
                st.warning(
                    "Dropped unverifiable references the model produced: "
                    + ", ".join(digest["dropped_citations"])
                )
            st.caption(
                f"model {digest['provenance']['model']} · prompt "
                f"{digest['provenance']['prompt_version']} · analysis "
                f"{digest['analysis_id']} · evidence "
                f"{len(digest['evidence_paper_ids'])} papers"
            )
    st.caption(
        "Reference resolution and numeric rendering are checked automatically; this "
        "does not prove the prose is factually accurate."
    )


# ---------------------------------------------------------------------------
# Evaluation tab
# ---------------------------------------------------------------------------


def evaluation_tab(settings) -> None:
    from research_radar.analysis.evaluation import audit_digest, evaluate_analysis
    from research_radar.data.storage import (
        get_analysis,
        list_analyses,
        list_digests,
        list_papers,
    )
    from research_radar.modeling.embeddings import encode_abstracts

    db = settings.database_path
    st.header("Evaluation")
    st.write(
        "Compare the BERTopic pipeline against a simple TF-IDF + K-means baseline on "
        "the same corpus, report quality metrics and runtime, and audit digest "
        "citations."
    )
    available = list_analyses(db)
    if not available:
        st.info("No analysis yet. Discover topics on the main tab first.")
        return
    options = [a["analysis_id"] for a in available]
    chosen = st.selectbox("Analysis", options, key="ev_analysis")
    try:
        analysis = get_analysis(db, chosen)
    except ValueError as exc:
        st.error(str(exc))
        return
    if st.button("Run evaluation", type="primary", key="ev_run"):
        try:
            by_id = {p.paper_id: p for p in list_papers(db)}
            abstracts = [by_id[pid].abstract for pid in analysis["paper_ids"]]
            with st.spinner("Embedding corpus and fitting the baseline…"):
                embeddings = encode_abstracts(abstracts, settings)
                report = evaluate_analysis(analysis, embeddings, abstracts, settings)
            st.session_state["evaluation"] = report
            st.success("Evaluation complete.")
        except (ValueError, RuntimeError, OSError) as exc:
            st.error(f"Evaluation failed: {exc}")
    if "evaluation" in st.session_state:
        report = st.session_state["evaluation"]
        st.subheader("Method comparison")
        st.dataframe(
            pd.DataFrame(
                [
                    {"Method": "BERTopic", **_metric_row(report["bertopic"])},
                    {"Method": "TF-IDF + K-means", **_metric_row(report["baseline"])},
                ]
            ),
            hide_index=True,
        )
        st.caption(
            f"ARI (BERTopic non-outliers vs baseline): "
            f"{report['bertopic_vs_baseline_ari']:.3f} · "
            f"baseline seed stability ARI: {report['baseline_seed_stability_ari']} · "
            f"K={report['cluster_count_k']}. {report['notes']}"
        )
    digests = list_digests(db, chosen)
    if digests:
        st.subheader("Digest citation audit")
        stored_ids = {p.paper_id for p in list_papers(db)}
        audits = [audit_digest(d, stored_ids) for d in digests]
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Digest": a["digest_id"],
                        "Week": a["week"],
                        "Reviewed": a["citations_reviewed"],
                        "Supported": a["supported"],
                        "Unsupported": a["unsupported"],
                        "Dropped at generation": len(a["dropped_at_generation"]),
                    }
                    for a in audits
                ]
            ),
            hide_index=True,
        )
        st.caption(
            "Audit checks that each citation resolves to a stored paper. It reports "
            "supported/unsupported counts; prose truth needs human review."
        )


def _metric_row(metrics: dict) -> dict:
    return {
        "Topics": metrics["topic_count"],
        "Outlier coverage": round(metrics["outlier_coverage"], 3),
        "Silhouette": (
            round(metrics["silhouette"], 3)
            if metrics["silhouette"] is not None
            else "n/a"
        ),
        "Runtime (s)": metrics["runtime_seconds"],
    }


# ---------------------------------------------------------------------------
# Shared helpers and entry point
# ---------------------------------------------------------------------------


def _topic_count(analysis: dict) -> int:
    return len([t for t in analysis["topics"] if t["topic_id"] != -1])


def _current_analysis(db, get_analysis, list_analyses):
    """Return the session's selected analysis, else the most recent, else None."""
    available = list_analyses(db)
    if not available:
        return None
    wanted = st.session_state.get("analysis_id")
    ids = {a["analysis_id"] for a in available}
    try:
        return get_analysis(db, wanted if wanted in ids else None)
    except ValueError:
        return None


def main() -> None:
    st.set_page_config(
        page_title="AI Research Trend Radar", page_icon="📚", layout="wide"
    )
    st.title("AI Research Trend Radar")
    st.caption(
        "Topics, weekly trends, and an LLM digest over arXiv cs.AI, cs.LG, cs.CL."
    )
    try:
        settings = load_settings()
    except (ValueError, OSError) as exc:
        st.error(f"Invalid configuration: {exc}")
        return
    # Stash the DB path so small render helpers can read it without threading it.
    st.session_state["_db"] = settings.database_path

    radar, evaluation = st.tabs(["Research Radar", "Evaluation"])
    with radar:
        _guard(_discovery_section, settings)
        st.divider()
        _guard(_trends_section, settings)
        st.divider()
        _guard(_digest_section, settings)
    with evaluation:
        _guard(evaluation_tab, settings)


def _guard(render, settings) -> None:
    """Render a section, showing a clear error rather than breaking the whole page."""
    try:
        render(settings)
    except Exception as exc:  # noqa: BLE001 - one section must not break the others
        st.error(f"This section hit an error: {exc}")


if __name__ == "__main__":
    main()
