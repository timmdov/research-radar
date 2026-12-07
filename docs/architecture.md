# Intended architecture

## Scope

A single Python application with a `src/` package and a Streamlit dashboard.
Increments 1–5 are implemented: arXiv retrieval, normalization, embeddings, and
BERTopic (MVP); SQLite persistence and OpenAlex enrichment; resumable historical
collection; weekly trend metrics over one shared topic model; a configurable
Gemini weekly digest; and a BERTopic-vs-baseline evaluation. Increment 6
integrates these into a five-tab dashboard. No microservices, ORM, or provider
abstraction layer were added — the SQLite schema is hand-written and the LLM
boundary is a single module calling the Gemini REST API with HTTPX.

## Intended data pipeline

1. Retrieve papers from arXiv categories `cs.AI`, `cs.LG`, and `cs.CL`.
2. Normalize and deduplicate records, retaining stable paper IDs and timestamps.
3. Enrich records with OpenAlex citations and affiliations, retaining provenance
   and metadata retrieval time. Missing enrichment must not discard papers.
4. Store normalized records locally in SQLite.
5. Generate semantic embeddings of abstracts with a configurable model.
6. Discover topics using BERTopic and associate topics with papers.
7. Compare topic activity across defined time windows to detect emerging and
   fading topics. Metrics and topic alignment between runs remain to be designed.
8. Produce weekly summaries grounded in topic statistics and source papers using
   a configurable LLM provider.
9. Display persisted results in Streamlit.

## Module responsibilities

| Module | Intended responsibility |
| --- | --- |
| `pipeline.py` | Coordinate an explicit live or replay demo and save local artifacts. |
| `__main__.py` | Expose the demo through `python -m research_radar`. |
| `config.py` | Load and validate environment configuration at application startup. |
| `api/arxiv_client.py` | arXiv transport, pagination, API limits, and response parsing. |
| `api/openalex_client.py` | OpenAlex requests and citation/affiliation enrichment. |
| `data/ingestion.py` | Coordinate retrieval, normalization, deduplication, and enrichment. |
| `data/storage.py` | Own SQLite connections, schema, migrations, and persistence operations. |
| `modeling/embeddings.py` | Load the selected embedding model and encode abstracts. |
| `modeling/topics.py` | Fit or apply topic models and expose topic assignments. |
| `analysis/trends.py` | Calculate time-based topic activity and trend indicators. |
| `llm/summarizer.py` | Build grounded summary inputs and call a selected provider. |
| `dashboard/app.py` | Render the UI and, eventually, display persisted results. |

## Boundaries and changeability

When behavior is added, use typed function signatures and small explicit data
contracts. Pass settings and dependencies to consumers rather than relying on
import-time initialization or mutable global clients. Introduce shared record
types only when real call sites establish their needs.

Keep network operations within API clients and SQL within storage. Ingestion
coordinates those modules; modeling and analysis consume explicit records or
arrays rather than querying APIs directly. Keep model loading inside the
embedding implementation, and provider-specific LLM code inside the summarization
boundary. The dashboard should consume results rather than contain pipeline logic.
These boundaries allow changing the database, embedding model, or LLM provider
without reorganizing the package. Add interfaces when an actual alternate
implementation warrants them.

No network calls, database creation, or model downloads should occur on package
import. Expensive models should be loaded explicitly, and a Streamlit rerun should
not implicitly launch the whole research pipeline.

## Persistence and reproducibility

The MVP stores local JSON snapshots/results and NumPy embeddings. SQLite is the
planned database for Increment 2, accessed through the standard library.
Record source IDs, retrieval times, model identifiers/revisions, and processing
parameters when persistence is implemented. Embeddings from different models
must not be mixed. Topic IDs across independently trained models must not be
assumed comparable without an alignment strategy.

Use uv for environment management, the supplied `uv.lock`, pytest
for tests, and Ruff for linting and formatting. Heavy ML libraries are grouped
in the optional `ml` extra to keep scaffold development lightweight.

## Configuration and artifacts

`.env.example` documents active MVP settings and comments out future settings.
Configuration loads explicitly at application startup and validates sample size,
model/revision, seed, and minimum topic size. Credentials remain local and ignored. Store datasets, databases, caches,
and model artifacts in the ignored root directories documented in the README;
never embed them in the source tree. An LLM provider is deliberately undecided.

## Open design decisions

Resolve time-window length, growth normalization, minimum topic support, topic
alignment, citation-age effects, future embedding-model comparisons, language scope,
database schema,
and summary evaluation before implementing those features. Weekly scheduling is
future work; no deployment or infrastructure is included in this scaffold.

## Increment 1 implementation decisions

The MVP uses 75 papers by default, selected round-robin from three recent category
queries and deduplicated by canonical arXiv ID. A pinned all-MiniLM-L6-v2 model
generates normalized CPU embeddings with at most 256 input tokens per abstract.
Seeded UMAP and HDBSCAN feed BERTopic; outliers retain label -1. Representatives
are actual members nearest the topic embedding centroid. These defaults are
prototype choices, not evaluated conclusions.

`pipeline.py` saves a JSON paper snapshot before modeling, then embeddings and a
JSON result manifest in an ignored per-run directory. Replay uses recorded inputs
and settings; saved-result viewing runs no network or model operations. This is
lightweight demo artifact storage, not the SQLite persistence of Increment 2.
The arxiv 2.x transport adapter supplies connect/read timeouts through its private
session because that version exposes no public timeout setting; a test covers it.

See [INCREMENT_1_VALIDATION.md](INCREMENT_1_VALIDATION.md) for observed evidence.
