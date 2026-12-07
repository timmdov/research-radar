"""Small-corpus BERTopic fitting with explicit parameters and real-paper examples."""

from collections import Counter

import numpy as np

from research_radar.config import Settings
from research_radar.data.ingestion import Paper


class TopicModelError(RuntimeError):
    """Topic fitting could not finish."""


def keyword_label(keywords: list[str], max_terms: int = 3) -> str:
    """Build a short, readable topic label from its top keywords.

    Keeps the most specific distinct terms (multi-word keywords whole, skipping
    single words already covered by a kept phrase), then title-cases them into a
    compact phrase such as "Model Judge Safety". This is the permanent fallback
    name when no LLM credential/quota is available, so it is meant to read like a
    title rather than a raw keyword dump. Returns "Unlabeled topic" when empty.
    """
    chosen: list[str] = []
    for word in keywords:
        term = word.strip()
        if not term:
            continue
        if any(term in kept or kept in term for kept in chosen):
            continue
        chosen.append(term)
        if len(chosen) >= max_terms:
            break
    if not chosen:
        return "Unlabeled topic"
    return " ".join(w.capitalize() for w in " ".join(chosen).split())


def topic_parameters(settings: Settings) -> dict:
    """Record parameters that materially affect the demo's topics."""
    return {
        "umap": {
            "n_neighbors": 10,
            "n_components": 2,
            "min_dist": 0.0,
            "metric": "cosine",
            "random_state": settings.seed,
            "n_jobs": 1,
        },
        "hdbscan": {
            "min_cluster_size": settings.min_topic_size,
            "min_samples": 2,
            "metric": "euclidean",
            "cluster_selection_method": "eom",
        },
        "vectorizer": {"stop_words": "english", "ngram_range": [1, 2]},
        "top_n_words": 8,
        "representatives": "top 3 cosine-nearest members to the embedding centroid",
    }


def discover_topics(
    papers: list[Paper], embeddings: np.ndarray, settings: Settings
) -> dict:
    """Fit BERTopic; preserve outliers (-1) instead of manufacturing topics."""
    if len(papers) < 15 or embeddings.ndim != 2 or len(embeddings) != len(papers):
        raise ValueError(
            "Topic modeling requires at least 15 papers and aligned embeddings."
        )
    if not np.isfinite(embeddings).all():
        raise ValueError("Embedding vectors must be finite.")
    try:
        from bertopic import BERTopic
        from hdbscan import HDBSCAN
        from sklearn.feature_extraction.text import CountVectorizer
        from umap import UMAP

        parameters = topic_parameters(settings)
        model = BERTopic(
            umap_model=UMAP(**parameters["umap"]),
            hdbscan_model=HDBSCAN(**parameters["hdbscan"]),
            vectorizer_model=CountVectorizer(stop_words="english", ngram_range=(1, 2)),
            top_n_words=parameters["top_n_words"],
            calculate_probabilities=False,
            verbose=False,
        )
        labels, _ = model.fit_transform([p.abstract for p in papers], embeddings)
        labels = [int(label) for label in labels]
        topics = []
        for label, count in sorted(Counter(labels).items()):
            indices = [i for i, assigned in enumerate(labels) if assigned == label]
            vectors = embeddings[indices]
            centroid = vectors.mean(axis=0)
            scores = (vectors @ centroid) / np.maximum(
                np.linalg.norm(vectors, axis=1) * np.linalg.norm(centroid), 1e-12
            )
            ranked = np.argsort(-scores, kind="stable")[:3]
            keywords = [word for word, _ in (model.get_topic(label) or []) if word]
            kw_label = (
                "Outliers (unassigned)" if label == -1 else keyword_label(keywords)
            )
            topics.append(
                {
                    "topic_id": label,
                    "count": count,
                    "keywords": keywords,
                    "label": kw_label,
                    # Human-facing name; defaults to the keyword label and may be
                    # replaced by an LLM-generated name when a credential is set.
                    "name": kw_label,
                    "representative_ids": [papers[indices[i]].paper_id for i in ranked],
                }
            )
        return {"assignments": labels, "topics": topics, "parameters": parameters}
    except Exception as exc:
        raise TopicModelError(
            "BERTopic failed. Check the ml installation and sample quality. Details: "
            + str(exc)
        ) from exc
