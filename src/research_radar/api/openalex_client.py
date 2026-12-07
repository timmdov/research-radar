"""Conservative OpenAlex enrichment with explicit, non-destructive match states.

A paper is only linked to an OpenAlex work on strong evidence: a matching DOI, the
arXiv landing-page URL, or an exact title together with an author surname and a
near publication year. Anything weaker is reported as ``unmatched`` or
``ambiguous`` rather than guessed. An unknown citation count stays ``None`` and is
never silently treated as zero, and a transport error never discards the arXiv
paper. Abstracts and other returned text are treated as data, not instructions.
"""

import os
import re
import time
from datetime import datetime

import httpx

from research_radar.data.ingestion import Paper
from research_radar.data.storage import now

OPENALEX_WORKS_URL = "https://api.openalex.org/works"
MATCH_METHOD = "DOI, arXiv landing URL, or exact title + author surname + year (±2)"


def normalized(text: str) -> str:
    """Casefold and collapse to word tokens for conservative text comparison."""
    return " ".join(re.findall(r"\w+", text.casefold()))


def _surname(name: str) -> str:
    tokens = normalized(name).split()
    return tokens[-1] if tokens else ""


def _strip_doi(value: str) -> str:
    return value.lower().removeprefix("https://doi.org/")


def match_work(paper: Paper, works: list[dict]) -> tuple[dict | None, str]:
    """Return a single confident match or an explicit unmatched/ambiguous state."""
    matches: list[dict] = []
    paper_year = datetime.fromisoformat(paper.published).year
    paper_surnames = {_surname(a) for a in paper.authors if _surname(a)}
    for work in works:
        work_doi = str(work.get("doi") or "")
        doi_match = bool(
            paper.doi and work_doi and _strip_doi(work_doi) == _strip_doi(paper.doi)
        )
        locations = work.get("locations") or []
        id_match = any(
            paper.paper_id in str(loc.get("landing_page_url") or "")
            for loc in locations
        )
        work_surnames = {
            _surname(a.get("author", {}).get("display_name", ""))
            for a in work.get("authorships", [])
            if _surname(a.get("author", {}).get("display_name", ""))
        }
        surname_match = bool(paper_surnames & work_surnames)
        title_match = normalized(work.get("title") or "") == normalized(paper.title)
        year = work.get("publication_year")
        date_match = isinstance(year, int) and abs(year - paper_year) <= 2
        if doi_match or id_match or (title_match and surname_match and date_match):
            matches.append(work)
    if len(matches) == 1:
        return matches[0], "matched"
    return None, ("ambiguous" if matches else "unmatched")


def _base_payload() -> dict:
    return {
        "status": "error",
        "citations": None,
        "affiliations": [],
        "openalex_id": None,
        "fetched_at": now(),
        "match_method": MATCH_METHOD,
        "error": None,
    }


def fetch_metadata(paper: Paper, client: httpx.Client | None = None) -> dict:
    """Look up citations and affiliations for one paper with bounded retries.

    Returns a payload whose ``status`` is one of ``matched``, ``unmatched``,
    ``ambiguous``, or ``error``. The arXiv paper is never dropped: on failure the
    payload simply carries ``status='error'`` with a message and ``citations=None``.
    """
    if client is None:
        with httpx.Client(timeout=30) as session:
            return fetch_metadata(paper, session)

    params: dict[str, object] = {"per_page": 5}
    if paper.doi:
        params["filter"] = "doi:" + paper.doi.removeprefix("https://doi.org/")
    else:
        params["search"] = paper.title
    headers = {"User-Agent": _user_agent()}
    key = os.getenv("OPENALEX_API_KEY", "")
    if key.strip():
        headers["Authorization"] = "Bearer " + key.strip()

    payload = _base_payload()
    for attempt in range(3):
        try:
            response = client.get(OPENALEX_WORKS_URL, params=params, headers=headers)
            if response.status_code == 429 or response.status_code >= 500:
                if attempt < 2:
                    time.sleep(_retry_delay(response, attempt))
                    continue
                payload["error"] = (
                    f"OpenAlex HTTP {response.status_code} after retries; retry later."
                )
                return payload
            if response.status_code != 200:
                payload["error"] = (
                    f"OpenAlex HTTP {response.status_code}; "
                    "retry later or check access settings."
                )
                return payload
            work, status = match_work(paper, response.json().get("results", []))
            payload["status"] = status
            if work:
                payload.update(_work_fields(work))
            return payload
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            if attempt < 2:
                time.sleep(2**attempt)
    payload["error"] = "OpenAlex unavailable or malformed data after bounded retries."
    return payload


def _retry_delay(response: httpx.Response, attempt: int) -> float:
    try:
        delay = float(response.headers.get("Retry-After", 2**attempt))
    except (TypeError, ValueError):
        delay = float(2**attempt)
    return max(0.0, min(delay, 30.0))


def _work_fields(work: dict) -> dict:
    affiliations = sorted(
        {
            inst["display_name"]
            for a in work.get("authorships", [])
            for inst in a.get("institutions", [])
            if inst.get("display_name")
        }
    )
    count = work.get("cited_by_count")
    return {
        "openalex_id": work.get("id"),
        "citations": count if isinstance(count, int) else None,
        "affiliations": affiliations,
        "matched_title": work.get("title"),
        "doi": work.get("doi"),
    }


def _user_agent() -> str:
    contact = os.getenv("OPENALEX_CONTACT_EMAIL", "").strip()
    base = "research-radar-university/0.2"
    return f"{base} (mailto:{contact})" if contact else base
