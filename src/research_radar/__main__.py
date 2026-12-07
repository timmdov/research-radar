"""Command-line entry points for the research radar.

Subcommands:

* ``demo`` (default) - the Increment 1 live/replay MVP, unchanged in behavior.
* ``collect`` - collect a weekly-sampled (capped) corpus into SQLite.
* ``collect-range`` - collect every paper in a date range into SQLite (no cap).
* ``enrich`` - enrich stored papers with OpenAlex citations/affiliations.
* ``analyze`` - fit one shared topic model over the corpus and compute weekly trends.

Running ``python -m research_radar`` with no subcommand still runs the MVP demo so
the Increment 1 commands documented in the README keep working.
"""

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from research_radar.config import load_settings
from research_radar.pipeline import run_demo


def _demo(args: argparse.Namespace) -> int:
    if args.snapshot and args.sample_size is not None:
        print("Replay uses the sample size recorded in its snapshot.", file=sys.stderr)
        return 1
    try:
        settings = load_settings()
        if args.sample_size is not None:
            settings = replace(settings, sample_size=args.sample_size)
        result = run_demo(settings, args.snapshot)
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"Demo failed: {exc}", file=sys.stderr)
        return 1
    count = sum(t["topic_id"] != -1 for t in result["topics"])
    print(f"{result['mode']}: {len(result['assignments'])} papers, {count} topics")
    print(f"Results: {result['run_dir']}/results.json")
    print(f"Elapsed: {result['elapsed_seconds']} seconds")
    if not count:
        print("No topics discovered; the MVP demo criterion is not satisfied.")
        return 2
    return 0


def _collect(args: argparse.Namespace) -> int:
    from research_radar.data.history import collect_history, historical_weeks

    try:
        settings = load_settings()
        weeks = historical_weeks(args.weeks)
        report = collect_history(settings.database_path, weeks, args.per_category)
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"Collection failed: {exc}", file=sys.stderr)
        return 1
    print(
        f"Weeks: {weeks[0]}..{weeks[-1]} | completed {report['completed']} windows, "
        f"resumed {report['resumed']}, errors {len(report['errors'])}"
    )
    print(f"Database: {settings.database_path}")
    return 0


def _collect_range(args: argparse.Namespace) -> int:
    from datetime import date

    from research_radar.data.history import collect_range

    try:
        settings = load_settings()
        start = date.fromisoformat(args.since)
        end = date.fromisoformat(args.until)
        report = collect_range(settings.database_path, start, end, args.per_week)
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"Collection failed: {exc}", file=sys.stderr)
        return 1
    print(
        f"Range {report['start']}..{report['end']} | stored "
        f"{report['stored']} unique across {len(report['per_week_counts'])} week(s), "
        f"per-week cap {report['per_week']}"
    )
    if report["capped"]:
        print(
            f"Weeks capped to newest {report['per_week']}: "
            f"{', '.join(report['truncated_weeks'])}. Raise --per-week for more."
        )
    if report.get("errors"):
        weeks = sorted({e["week"] for e in report["errors"]})
        print(f"Warning: some fetches failed for week(s) {', '.join(weeks)}; re-run.")
    print(f"Database: {settings.database_path}")
    return 0


def _enrich(args: argparse.Namespace) -> int:
    from research_radar.data.history import enrich_database

    try:
        settings = load_settings()
        report = enrich_database(settings.database_path, args.limit, args.refresh)
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"Enrichment failed: {exc}", file=sys.stderr)
        return 1
    print(
        f"Processed {report['processed']} | matched {report['matched']}, "
        f"unmatched {report['unmatched']}, ambiguous {report['ambiguous']}, "
        f"error {report['error']}"
    )
    return 0


def _analyze(args: argparse.Namespace) -> int:
    from datetime import date

    from research_radar.analysis.history_analysis import run_historical_analysis
    from research_radar.data.history import historical_weeks, weeks_in_range

    try:
        settings = load_settings()
        if args.since or args.until:
            if not (args.since and args.until):
                raise ValueError("Provide both --since and --until for a range.")
            weeks = weeks_in_range(
                date.fromisoformat(args.since), date.fromisoformat(args.until)
            )
        else:
            weeks = historical_weeks(args.weeks)
        analysis = run_historical_analysis(settings.database_path, settings, weeks)
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"Analysis failed: {exc}", file=sys.stderr)
        return 1
    topics = len([t for t in analysis["topics"] if t["topic_id"] != -1])
    print(
        f"Analysis {analysis['analysis_id']}: {analysis['paper_count']} papers, "
        f"{topics} topics across {len(weeks)} weeks"
    )
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    from research_radar.analysis.evaluation import evaluate_analysis, write_report
    from research_radar.data.storage import get_analysis, list_papers
    from research_radar.modeling.embeddings import encode_abstracts

    try:
        settings = load_settings()
        analysis = get_analysis(settings.database_path, args.analysis_id)
        by_id = {p.paper_id: p for p in list_papers(settings.database_path)}
        abstracts = [by_id[pid].abstract for pid in analysis["paper_ids"]]
        embeddings = encode_abstracts(abstracts, settings)
        report = evaluate_analysis(analysis, embeddings, abstracts, settings)
        paths = write_report(report, settings.data_dir / "evaluations")
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        return 1
    print(
        f"BERTopic silhouette {report['bertopic']['silhouette']} vs baseline "
        f"{report['baseline']['silhouette']} · ARI "
        f"{report['bertopic_vs_baseline_ari']:.3f}"
    )
    print(f"Report: {paths['markdown']}")
    return 0


def main() -> int:
    """Return a nonzero status for an unsuccessful run."""
    parser = argparse.ArgumentParser(description="AI Research Trend Radar")
    # Keep demo flags at the top level so the Increment 1 commands are unchanged.
    parser.add_argument("--snapshot", type=Path, help="Replay a saved papers.json")
    parser.add_argument(
        "--sample-size", type=int, help="Live sample size, 50-100 (default 75)"
    )
    sub = parser.add_subparsers(dest="command")

    demo = sub.add_parser("demo", help="Run the Increment 1 MVP (live or replay).")
    demo.add_argument("--snapshot", type=Path)
    demo.add_argument("--sample-size", type=int)

    collect = sub.add_parser(
        "collect", help="Collect a weekly-sampled corpus into SQLite."
    )
    collect.add_argument("--weeks", type=int, default=6)
    collect.add_argument("--per-category", type=int, default=15)

    collect_range = sub.add_parser(
        "collect-range",
        help="Collect the newest N papers in a date range into SQLite.",
    )
    collect_range.add_argument("--since", required=True, help="Start date YYYY-MM-DD.")
    collect_range.add_argument("--until", required=True, help="End date YYYY-MM-DD.")
    collect_range.add_argument(
        "--per-week",
        type=int,
        default=150,
        help="Keep the newest N papers per ISO week (default 150).",
    )

    enrich = sub.add_parser("enrich", help="Enrich stored papers via OpenAlex.")
    enrich.add_argument("--limit", type=int, default=25)
    enrich.add_argument("--refresh", action="store_true")

    analyze = sub.add_parser("analyze", help="Fit a shared topic model and trends.")
    analyze.add_argument("--weeks", type=int, default=6)
    analyze.add_argument("--since", help="Range start YYYY-MM-DD (with --until).")
    analyze.add_argument("--until", help="Range end YYYY-MM-DD (with --since).")

    evaluate = sub.add_parser(
        "evaluate", help="Compare BERTopic to a baseline on a stored analysis."
    )
    evaluate.add_argument(
        "--analysis-id", help="Analysis to evaluate (default: most recent)."
    )

    args = parser.parse_args()
    if args.command == "collect":
        return _collect(args)
    if args.command == "collect-range":
        return _collect_range(args)
    if args.command == "enrich":
        return _enrich(args)
    if args.command == "analyze":
        return _analyze(args)
    if args.command == "evaluate":
        return _evaluate(args)
    # 'demo' or no subcommand both run the MVP.
    return _demo(args)


if __name__ == "__main__":
    raise SystemExit(main())
