# AI Research Trend Radar

A university AI project for discovering and tracking research topics in arXiv
**cs.AI**, **cs.LG**, and **cs.CL**. The full pipeline is:

**arXiv → normalized papers → SQLite (+ OpenAlex enrichment) → Sentence
Transformer embeddings → shared BERTopic → weekly trends → Gemini digest →
Streamlit**, with an evaluation comparing BERTopic to a simple baseline.

**Status:** Increment 1 (MVP) and Increments 2–5 are implemented and verified on
real data; Increment 6 (integration/delivery) wires everything into one dashboard.
See [docs/INCREMENTS.md](docs/INCREMENTS.md) for per-increment status and evidence.

The MVP retrieves 50–100 unique papers (75 by default), discovers topics, and
shows keywords and representative papers with source links; it can replay a saved
real-paper sample or display saved results without rerunning models. On top of
that, the app now persists a multi-week corpus in SQLite, enriches it with
OpenAlex citations/affiliations, classifies topics as emerging/stable/fading over
time, generates a grounded "What's new this week?" digest with a configurable
Gemini model, and reports a BERTopic-vs-baseline evaluation.

Every network call or model fit runs only on an explicit button press (or CLI
command); a Streamlit rerun never refetches papers, retrains a model, or calls the
LLM. Secrets, the SQLite database, downloaded papers, caches, and model weights
stay out of version control.

## Setup

Use Python 3.11+ and [uv](https://docs.astral.sh/uv/getting-started/installation/).
Development uses Python 3.11 as selected by `.python-version`.

```bash
cd "/Users/teymurmammadov/Downloads/BME/Fall_2026-2027/AI in Practice/HomeWork/Code"
uv sync --locked --extra ml
cp .env.example .env
```

Copy the example only if you do not already have a `.env`. Defaults work without
one for the MVP and for arXiv/OpenAlex (no key required). The weekly digest needs a
Gemini credential (`GEMINI_API_KEY` or the alias `LLM_API_KEY`); everything else
runs without it. The `ml` extra is required for embedding/topic generation; keep
`--extra ml` in uv run commands so uv does not remove optional dependencies when
synchronizing. OpenAlex and Gemini calls use HTTPX, already a core dependency.

The first model run downloads `sentence-transformers/all-MiniLM-L6-v2`, pinned to
revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. It uses CPU inference,
normalized vectors, batches of 16, and a maximum input length of 256 model tokens.
Long abstracts are therefore truncated for embedding; their complete text remains
available in the paper snapshot and dashboard. Model weights are cached locally
under `.cache/huggingface` by default. The initial dependency installation and
model download require internet access and disk space; no GPU is required.

## Run the dashboard

```bash
uv run --locked --extra ml streamlit run src/research_radar/dashboard/app.py
```

For the already-installed environment on this machine, the exact command is:

```bash
cd "/Users/teymurmammadov/Downloads/BME/Fall_2026-2027/AI in Practice/HomeWork/Code" && .venv/bin/streamlit run src/research_radar/dashboard/app.py
```

Keep the Terminal window open while using the app. Closing it or pressing Ctrl+C
stops the server. Open the printed local URL, normally `http://localhost:8501`.

1. Select **Live arXiv**, choose 50–100 papers, and press **Run demo**.
2. Inspect topic counts, keywords, representatives, and the topic's full paper list.
3. Select **Replay saved sample** to rerun modeling on the same papers and settings.
4. Select **View saved results** to inspect a completed run without API calls or model loading.

Execution is explicit. Changing a topic or expanding an abstract does not refetch
papers or rerun models. Results remain in the browser session until another run is
requested; saved results also survive server restarts. Stop the server with Ctrl+C.

## Reproducible command-line demo

From the repository root:

```bash
uv run --locked --extra ml python -m research_radar --sample-size 75
```

The command prints the run directory. To replay, substitute that directory below:

```bash
uv run --locked --extra ml python -m research_radar --snapshot data/runs/<run-id>/papers.json
```

Replay restores the model/revision, seed, sample size, and minimum topic size from
the snapshot; it does not fetch arXiv again. Different machines/library versions
may produce different clusters despite the seed. Keep `uv.lock` and the snapshot
for repeatable inputs. To test replay without any Hugging Face network checks,
after a successful initial download:

```bash
HF_HUB_OFFLINE=1 uv run --locked --extra ml python -m research_radar --snapshot data/runs/<run-id>/papers.json
```

Each ignored `data/runs/<run-id>/` directory contains:

- `papers.json`: complete normalized records, retrieval time, queries, sampling
  counts, observed publication range, and replay settings.
- `embeddings.npy`: one finite vector per paper, in snapshot order.
- `results.json`: topic assignments, keywords, representative IDs, settings,
  parameters, package versions, hardware, elapsed time, and input SHA-256.
- `failure.json`: present if modeling fails after the snapshot has been saved.

CLI exit codes: **0** for a run with a non-outlier topic, **1** for a failure,
**2** when all papers are outliers. The last case retains inspectable results but
does not satisfy the successful-topic acceptance criterion. Live mode queries
recent submissions with no date bound; replay is the way to preserve a fixed sample.

## Full pipeline (Increments 2–5)

The full workflow persists a historical corpus in a local SQLite database
(`data/research_radar.sqlite3`, ignored by Git) and builds on it. Each step is a
subcommand of the same CLI and is also available as an explicit action in the
dashboard tabs. Collection respects arXiv's polite pacing, so it takes a few
minutes.

```bash
# 1. Collect a bounded multi-week corpus into SQLite (idempotent + resumable).
uv run --locked --extra ml python -m research_radar collect --weeks 3 --per-category 8

# 2. Enrich stored papers with OpenAlex citations and affiliations.
#    Add a contact email to join OpenAlex's polite pool (recommended, no key needed).
OPENALEX_CONTACT_EMAIL=you@example.edu \
  uv run --locked --extra ml python -m research_radar enrich --limit 41

# 3. Fit one shared BERTopic model across the corpus and compute weekly trends.
uv run --locked --extra ml python -m research_radar analyze --weeks 3 --per-category 8

# 4. Compare BERTopic to a TF-IDF + K-means baseline and write a report.
uv run --locked --extra ml python -m research_radar evaluate
```

- **Idempotent/resumable:** re-running `collect` skips finished (week, category)
  windows and never duplicates a paper; an interrupted run resumes cleanly.
- **Conservative enrichment:** a paper links to an OpenAlex work only on strong
  evidence (DOI, arXiv landing URL, or exact title + author surname + near year).
  Weak evidence is reported as `unmatched`/`ambiguous`; an unknown citation count
  stays **unknown**, never zero; a transport error never discards the arXiv paper.
- **Comparable trends:** one shared topic model is fit across all selected weeks, so
  topic IDs mean the same thing in every week. Growth and emerging/stable/fading
  labels are only computed for adjacent, fully observed, non-partial weeks; a
  missing or partial week is shown as such and never read as a decline.
- **Weekly digest:** the dashboard's **Weekly digest** tab generates a grounded
  "What's new this week?" note with a configurable Gemini model. Numbers are
  rendered deterministically from computed metrics; the model supplies only short
  prose and cited paper IDs, and every citation is validated against the stored
  corpus (invalid IDs are dropped and flagged). Set `GEMINI_API_KEY` (or the alias
  `LLM_API_KEY`) in `.env`; without it the digest tab is disabled but every other
  view keeps working.
- **Evaluation:** `evaluate` writes a JSON + Markdown report under
  `data/evaluations/` comparing topic count, outlier coverage, cosine silhouette,
  runtime, and cross-method Adjusted Rand Index, plus baseline seed stability.

### Dashboard tabs

The dashboard (`streamlit run src/research_radar/dashboard/app.py`) has five tabs:
**MVP demo** (Increment 1, unchanged), **Data pipeline** (collect + enrich +
inspect persisted records), **Trends** (run/inspect a historical analysis with
weekly charts and drill-down), **Weekly digest** (generate/read grounded digests),
and **Evaluation** (run the baseline comparison and audit digest citations). A
failure in one tab shows a clear message and does not break the others.

## Sampling and topic choices

The arXiv client queries each category separately, fetching at most the requested
sample size per category. It respects a 3.1-second request interval, uses bounded
retries and request timeouts, and selects the final sample by category round-robin.
Canonical IDs remove submission-version suffixes and deduplicate cross-listings.
The sample must contain the requested number of usable papers and represent all
three categories. Category counts can overlap; the total paper count does not.
Rejected records and duplicates are reported. Records missing publication timezones
are rejected instead of being assigned the machine’s local timezone. Saved results
are validated for consistent assignments, counts, and representative references
before they are displayed. The arxiv library may also log and
skip malformed upstream feed entries before they reach application normalization.

BERTopic uses seeded UMAP (10 neighbors, 2 dimensions, cosine distance), HDBSCAN
(minimum cluster size 5, minimum samples 2), and English-stop-word unigram/bigram
keywords. These are modest demo defaults, not evaluated optimal parameters.
Representatives are the three topic members nearest their mean embedding by cosine
similarity. Outliers retain label `-1`; the app never silently turns them into topics.

This small, recent sample supports a lab demonstration, not statements about
historical trends, topic importance, citation impact, or general topic quality.

## Configuration

`.env` is loaded explicitly at startup. See `.env.example` for supported settings.
MVP settings: `RESEARCH_RADAR_SAMPLE_SIZE`, `RESEARCH_RADAR_DATA_DIR`,
`EMBEDDING_MODEL`, `EMBEDDING_REVISION`, `RESEARCH_RADAR_SEED`,
`RESEARCH_RADAR_MIN_TOPIC_SIZE`, `HF_HOME`. Full-pipeline settings:
`OPENALEX_CONTACT_EMAIL` and optional `OPENALEX_API_KEY` for enrichment;
`LLM_PROVIDER` (only `gemini` is implemented), `LLM_MODEL`, `GEMINI_API_KEY` (or
the alias `LLM_API_KEY`), and `LLM_BASE_URL` for the digest. The SQLite database
path defaults to `<data_dir>/research_radar.sqlite3`.

Run commands from the repository root so relative paths and `.env` resolve
consistently. Categories remain fixed to the three agreed targets. When selecting
another embedding model, set its compatible revision too; remote model code is
disabled. The Gemini model is configurable on purpose because the catalogue
changes: the code defaults to `gemini-3.5-flash` (verified available on
2026-12-07; the older `gemini-2.5-flash` now returns HTTP 404), and you can point
`LLM_MODEL` at any current `generateContent` model.

## Checks

```bash
uv run --locked --extra ml pytest
uv run --locked --extra ml ruff check .
uv run --locked --extra ml ruff format --check .
uv run --locked --extra ml python -c "import research_radar; print(research_radar.__file__)"
```

Ordinary tests use labelled synthetic fixtures and mocks. They do not access live
APIs or download models. Live verification is the CLI demo above, with evidence
recorded in [docs/INCREMENT_1_VALIDATION.md](docs/INCREMENT_1_VALIDATION.md).

If arXiv fails, retry later or replay an existing snapshot. If model loading fails,
check the `ml` installation, internet access, model revision, and cache. Input
snapshots survive modeling failure. If BERTopic finds no topics, inspect the sample
and outliers; do not present the run as a successful topic discovery demo.

## Architecture and roadmap

The `src/research_radar/` package keeps configuration, external clients, ingestion,
persistence, modeling, analysis, the LLM boundary, and the dashboard separate.
`pipeline.py` coordinates the MVP vertical slice; `data/storage.py` owns SQLite;
`api/openalex_client.py` handles enrichment; `data/history.py` runs resumable
collection; `analysis/trends.py` and `analysis/history_analysis.py` compute weekly
metrics; `llm/summarizer.py` is the Gemini boundary; `analysis/evaluation.py` runs
the baseline comparison; and `__main__.py` exposes `demo`, `collect`, `enrich`,
`analyze`, and `evaluate`. See [docs/architecture.md](docs/architecture.md),
[docs/INCREMENTS.md](docs/INCREMENTS.md), and
[docs/INCREMENTS_2_6_VALIDATION.md](docs/INCREMENTS_2_6_VALIDATION.md) for
boundaries, the six-increment plan, and recorded evidence.

## Local artifacts

Virtual environments, credentials, downloaded papers, databases, caches, and model
weights are ignored. Use `data/`, `datasets/`, `models/`, `artifacts/`, `outputs/`,
or `.cache/` for local files; never force-add them. Keep source, documentation,
tests, `pyproject.toml`, and `uv.lock` in version control. No automatic commits,
Docker, CI/CD, cloud deployment, or authentication are included.
