"""Bounded arXiv retrieval with polite pacing and request timeouts."""

from typing import Any

import arxiv
import requests
from requests.adapters import HTTPAdapter

from research_radar.config import CATEGORIES


class ArxivFetchError(RuntimeError):
    """A live sample could not be retrieved."""


class TimeoutAdapter(HTTPAdapter):
    """Supply the timeout missing from arxiv.Client's public configuration."""

    def send(
        self, request: requests.PreparedRequest, **kwargs: Any
    ) -> requests.Response:
        kwargs["timeout"] = (10, 30)
        return super().send(request, **kwargs)


def fetch_candidates(sample_size: int) -> dict[str, list[arxiv.Result]]:
    """Fetch at most sample_size candidates per category, newest submissions first."""
    if not 50 <= sample_size <= 100:
        raise ValueError("Sample size must be between 50 and 100.")
    client = arxiv.Client(page_size=100, delay_seconds=3.1, num_retries=2)
    # arxiv 2.x has no public transport/timeout option. Keep this small adapter
    # isolated here and covered by a transport test when upgrading the dependency.
    client._session.mount("https://", TimeoutAdapter())
    client._session.mount("http://", TimeoutAdapter())
    try:
        return {
            category: list(
                client.results(
                    arxiv.Search(
                        query=f"cat:{category}",
                        max_results=sample_size,
                        sort_by=arxiv.SortCriterion.SubmittedDate,
                        sort_order=arxiv.SortOrder.Descending,
                    )
                )
            )
            for category in CATEGORIES
        }
    except (arxiv.ArxivError, requests.RequestException) as exc:
        raise ArxivFetchError(
            "arXiv retrieval failed. Check your connection and retry later, "
            "or replay a previously saved papers.json snapshot."
        ) from exc
    finally:
        client._session.close()
