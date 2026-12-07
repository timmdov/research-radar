"""Reproducible comparison of BERTopic against a TF-IDF + K-means baseline.

Protocol (declared before measuring, per the roadmap):

* **Corpus** - the exact papers of one stored analysis (same IDs, same order), so
  both methods see identical input. The analysis ID and paper count are recorded.
* **Baseline** - TF-IDF over abstracts (English stop words, unigrams+bigrams,
  min_df=2) reduced to K clusters by K-means with a fixed seed. K is taken from the
  number of non-outlier BERTopic topics so the two partitions are comparable in
  granularity; the baseline has no outlier label.
* **Metrics** - per method: number of topics, outlier coverage (fraction of papers
  not in topic -1; always 1.0 for the baseline), mean silhouette score on the
  embedding space over non-outlier papers (a standard clustering-quality measure),
  and wall-clock fit runtime.
* **Agreement** - Adjusted Rand Index between the two labelings over the papers both
  methods assign (BERTopic non-outliers). ARI is permutation-invariant, so it does
  not assume topic IDs from independent fits are the same entity.
* **Sensitivity** - K-means is re-fit under at least two seeds; the ARI between
  seed runs quantifies baseline stability. BERTopic trend classifications are
  compared across seeds by the caller using :func:`classification_agreement`.

Measurements are observed outcomes. A negative result (baseline comparable or
better) is a valid finding; no accuracy target is assumed.
"""

from __future__ import annotations

import time
from collections import Counter

import numpy as np

from research_radar.config import Settings


def _silhouette(embeddings: np.ndarray, labels: list[int]) -> float | None:
    """Mean silhouette over non-outlier points, or None when undefined."""
    from sklearn.metrics import silhouette_score

    mask = np.array([label != -1 for label in labels])
    filtered = [label for label in labels if label != -1]
    distinct = len(set(filtered))
    if distinct < 2 or mask.sum() <= distinct:
        return None
    score = silhouette_score(embeddings[mask], np.array(filtered), metric="cosine")
    return float(score)


def tfidf_kmeans_baseline(
    abstracts: list[str], embeddings: np.ndarray, n_clusters: int, seed: int
) -> dict:
    """Fit a TF-IDF + K-means baseline and report its quality metrics."""
    from sklearn.cluster import KMeans
    from sklearn.feature_extraction.text import TfidfVectorizer

    if n_clusters < 2:
        raise ValueError("The baseline needs at least 2 clusters.")
    started = time.perf_counter()
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2)
    matrix = vectorizer.fit_transform(abstracts)
    kmeans = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
    labels = [int(label) for label in kmeans.fit_predict(matrix)]
    runtime = time.perf_counter() - started
    counts = Counter(labels)
    return {
        "method": "tfidf_kmeans",
        "n_clusters": n_clusters,
        "seed": seed,
        "labels": labels,
        "topic_count": len(counts),
        "outlier_coverage": 1.0,
        "silhouette": _silhouette(embeddings, labels),
        "runtime_seconds": round(runtime, 3),
        "sizes": dict(sorted(counts.items())),
    }


def bertopic_metrics(labels: list[int], embeddings: np.ndarray, runtime: float) -> dict:
    """Summarize a BERTopic labeling using the same metric definitions."""
    counts = Counter(labels)
    non_outliers = sum(1 for label in labels if label != -1)
    return {
        "method": "bertopic",
        "labels": labels,
        "topic_count": len([t for t in counts if t != -1]),
        "outlier_coverage": non_outliers / len(labels) if labels else 0.0,
        "silhouette": _silhouette(embeddings, labels),
        "runtime_seconds": round(runtime, 3),
        "sizes": dict(sorted(counts.items())),
    }


def adjusted_rand(labels_a: list[int], labels_b: list[int]) -> float:
    """Permutation-invariant agreement between two labelings of the same papers."""
    from sklearn.metrics import adjusted_rand_score

    if len(labels_a) != len(labels_b):
        raise ValueError("Labelings must cover the same papers.")
    return float(adjusted_rand_score(labels_a, labels_b))


def compare_on_bertopic_members(
    bertopic_labels: list[int], baseline_labels: list[int]
) -> float:
    """ARI restricted to papers BERTopic does not treat as outliers."""
    pairs = [
        (b, k) for b, k in zip(bertopic_labels, baseline_labels, strict=True) if b != -1
    ]
    if len(pairs) < 2:
        return float("nan")
    return adjusted_rand([b for b, _ in pairs], [k for _, k in pairs])


def classification_agreement(rows_a: list[dict], rows_b: list[dict]) -> dict:
    """Compare two trend runs' emerging/stable/fading labels by (week, topic).

    Only compares entries present in both runs. Topic IDs are assumed to come from
    the same shared fit; callers must not pass independently fitted runs here.
    """
    index_a = {(r["week"], r["topic_id"]): r["status"] for r in rows_a}
    index_b = {(r["week"], r["topic_id"]): r["status"] for r in rows_b}
    shared = sorted(set(index_a) & set(index_b))
    agree = sum(1 for key in shared if index_a[key] == index_b[key])
    return {
        "compared": len(shared),
        "agreements": agree,
        "agreement_fraction": agree / len(shared) if shared else None,
        "changed": [
            {"week": w, "topic_id": t, "from": index_a[(w, t)], "to": index_b[(w, t)]}
            for (w, t) in shared
            if index_a[(w, t)] != index_b[(w, t)]
        ],
    }


def audit_digest(digest: dict, stored_ids: set[str]) -> dict:
    """Audit one digest's citations against the stored corpus.

    Reports each cited paper_id as ``supported`` when it resolves to a stored
    paper, ``unsupported`` otherwise, plus any IDs the model produced that were
    dropped at generation time. This checks grounding and reference resolution; it
    does not claim the prose is factually true, which needs human judgment.
    """
    citations = digest.get("citations", [])
    judgments = []
    supported = 0
    for citation in citations:
        pid = citation.get("paper_id")
        ok = pid in stored_ids
        supported += int(ok)
        judgments.append(
            {
                "paper_id": pid,
                "judgment": "supported" if ok else "unsupported",
                "evidence": citation.get("url"),
            }
        )
    return {
        "digest_id": digest.get("digest_id"),
        "week": digest.get("week"),
        "citations_reviewed": len(citations),
        "supported": supported,
        "unsupported": len(citations) - supported,
        "dropped_at_generation": digest.get("dropped_citations", []),
        "judgments": judgments,
    }


def evaluate_analysis(
    analysis: dict,
    embeddings: np.ndarray,
    abstracts: list[str],
    settings: Settings,
    baseline_seeds: tuple[int, ...] = (0, 1),
) -> dict:
    """Run the full comparison protocol over a stored analysis's corpus.

    ``embeddings`` and ``abstracts`` must be aligned to ``analysis['paper_ids']``.
    The BERTopic runtime is read from the analysis if present, else reported null.
    """
    labels = analysis["assignments"]
    if not (len(labels) == len(abstracts) == embeddings.shape[0]):
        raise ValueError("Embeddings, abstracts, and assignments must align.")
    k = max(2, len([t for t in analysis["topics"] if t["topic_id"] != -1]))
    baselines = [
        tfidf_kmeans_baseline(abstracts, embeddings, k, seed) for seed in baseline_seeds
    ]
    primary = baselines[0]
    bt = bertopic_metrics(labels, embeddings, analysis.get("fit_runtime_seconds", 0.0))
    baseline_seed_ari = (
        adjusted_rand(baselines[0]["labels"], baselines[1]["labels"])
        if len(baselines) >= 2
        else None
    )
    return {
        "analysis_id": analysis["analysis_id"],
        "paper_count": len(labels),
        "cluster_count_k": k,
        "bertopic": {m: bt[m] for m in bt if m != "labels"},
        "baseline": {m: primary[m] for m in primary if m != "labels"},
        "baseline_runs": [{m: b[m] for m in b if m != "labels"} for b in baselines],
        "bertopic_vs_baseline_ari": compare_on_bertopic_members(
            labels, primary["labels"]
        ),
        "baseline_seed_stability_ari": baseline_seed_ari,
        "baseline_seeds": list(baseline_seeds),
        "notes": (
            "ARI is permutation-invariant; silhouette uses cosine distance on the "
            "shared embedding space over non-outlier papers. A negative or neutral "
            "result is a valid finding."
        ),
    }


def write_report(report: dict, out_dir) -> dict:
    """Write a reproducible JSON + Markdown evaluation report; return file paths.

    ``out_dir`` is a local, Git-ignored directory. The Markdown summarizes the
    measured numbers and states the protocol and limitations plainly.
    """
    import json
    from datetime import UTC, datetime
    from pathlib import Path

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    json_path = out_dir / f"evaluation-{stamp}.json"
    md_path = out_dir / f"evaluation-{stamp}.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    bt = report["bertopic"]
    base = report["baseline"]
    lines = [
        "# Topic modeling evaluation",
        "",
        f"Analysis: `{report['analysis_id']}` · papers: {report['paper_count']} · "
        f"K (baseline clusters): {report['cluster_count_k']}",
        "",
        "## Protocol",
        "",
        "Both methods run on the identical paper set (same IDs, same order). "
        "BERTopic uses the pipeline's seeded UMAP + HDBSCAN. The baseline is TF-IDF "
        "(English stop words, 1-2 grams, min_df=2) + K-means at the same K as the "
        "number of non-outlier BERTopic topics. Silhouette uses cosine distance on "
        "the shared embedding space over non-outlier papers. Agreement is Adjusted "
        "Rand Index, which is permutation-invariant.",
        "",
        "## Results",
        "",
        "| Method | Topics | Outlier coverage | Silhouette | Runtime (s) |",
        "| --- | --- | --- | --- | --- |",
        f"| BERTopic | {bt['topic_count']} | {bt['outlier_coverage']:.3f} | "
        f"{_fmt(bt['silhouette'])} | {bt['runtime_seconds']} |",
        f"| TF-IDF + K-means | {base['topic_count']} | "
        f"{base['outlier_coverage']:.3f} | {_fmt(base['silhouette'])} | "
        f"{base['runtime_seconds']} |",
        "",
        f"- BERTopic vs baseline ARI (BERTopic non-outliers): "
        f"{report['bertopic_vs_baseline_ari']:.3f}",
        f"- Baseline seed stability ARI (seeds {report['baseline_seeds']}): "
        f"{_fmt(report['baseline_seed_stability_ari'])}",
        "",
        "## Limitations",
        "",
        "Small, recent, sampled corpus; silhouette and ARI are sensitive to K and "
        "to the sample. A neutral or negative comparison is a valid outcome; no "
        "accuracy target is assumed. Digest prose factuality needs human review.",
    ]
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"json": str(json_path), "markdown": str(md_path)}


def _fmt(value) -> str:
    return f"{value:.3f}" if isinstance(value, (int, float)) else "n/a"
