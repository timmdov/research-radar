# AI Research Trend Radar

Discover and track research topics on arXiv **cs.AI**, **cs.LG**, and **cs.CL** by
embedding abstracts and topic-modelling them, show which topics are **emerging** or
**fading** across weeks, and generate a grounded **"What's new this week?"** digest
written by an LLM. Citation and affiliation metadata come from **OpenAlex**.

Pipeline:

**arXiv API → normalized papers → SQLite (+ OpenAlex enrichment) → Sentence
Transformer embeddings → BERTopic (named topics) → weekly trend metrics → Gemini
digest → Streamlit**, plus an evaluation comparing BERTopic to a simple baseline.

Data sources: [arXiv API](https://arxiv.org/help/api) (no key) and
[OpenAlex](https://openalex.org) (no key). The weekly digest uses the Google
**Gemini** API (a free API key).

## What it does

- **Collects** every arXiv paper in a chosen date range for the three categories
  into a local SQLite database, capped **per ISO week** so each week is populated.
- **Embeds** abstracts with `sentence-transformers/all-MiniLM-L6-v2` (CPU, pinned
  revision) and fits **BERTopic** (seeded UMAP + HDBSCAN) to discover topics.
- **Names** each topic from its keywords, upgraded to a short human title by Gemini
  when a key is configured (keyword label is the always-available fallback).
- **Enriches** papers via OpenAlex for citation counts and author affiliations,
  with conservative matching and explicit matched/unmatched/ambiguous/error states.
- **Computes weekly trends**: per-topic prevalence, week-over-week change, and an
  emerging / stable / fading / insufficient-evidence classification.
- **Generates a weekly digest** grounded in the stored papers and computed metrics,
  with every cited paper ID validated against the corpus.
- **Evaluates** BERTopic against a TF-IDF + K-means baseline (topic count, outlier
  coverage, cosine silhouette, runtime, and Adjusted Rand Index agreement).

Every network call, model fit, or LLM request happens **only on an explicit button
press** (or CLI command); a Streamlit rerun never refetches, retrains, or re-calls
the LLM. Secrets, the database, downloaded papers, caches, and model weights stay
out of version control.

## Tools and tech stack

- **Language / tooling:** Python 3.11, [uv](https://docs.astral.sh/uv/) (locked
  env), Hatchling, pytest, Ruff.
- **Data sources / APIs:** arXiv API (`arxiv` client), OpenAlex API, Google Gemini
  API (digest + topic names), HTTPX for HTTP.
- **ML / NLP:** Sentence Transformers (`all-MiniLM-L6-v2`), BERTopic, UMAP, HDBSCAN,
  scikit-learn (TF-IDF + K-means baseline), NumPy, pandas.
- **Storage / UI:** SQLite (standard library), Streamlit.
- **AI coding assistants used:** **Kiro** (agentic assistant in the Kiro IDE) and
  **Codex**.

## Setup

Use Python 3.11+ and [uv](https://docs.astral.sh/uv/getting-started/installation/)
(`.python-version` selects 3.11).

```bash
uv sync --locked --extra ml
cp .env.example .env   # only if you don't already have a .env
```

The `ml` extra provides Sentence Transformers, BERTopic, UMAP, HDBSCAN, and
scikit-learn; keep `--extra ml` on every `uv run` so uv does not drop them. arXiv
and OpenAlex need no key. The **weekly digest** needs a Gemini key — put it in
`.env` as `GEMINI_API_KEY=...` (or the alias `LLM_API_KEY=...`); everything else
works without it.

The first model run downloads `all-MiniLM-L6-v2` (pinned revision), CPU inference,
cached under `.cache/huggingface`. First install + download needs internet and
disk; no GPU required.

## Run the dashboard

```bash
uv run --locked --extra ml streamlit run src/research_radar/dashboard/app.py
```

If the environment is already installed, you can also run it directly:

```bash
.venv/bin/streamlit run src/research_radar/dashboard/app.py
```

Keep the terminal open while using the app (Ctrl+C stops the server). Open the
printed local URL, normally `http://localhost:8501`.

### The two tabs

**Tab 1 — Research Radar** (one page, top to bottom):

1. **Topic discovery.** Pick a **From / To** date range (minimum two weeks; future
   dates are disabled) and a **max papers per week** cap. Press *Collect & discover
   topics*: it collects that range into SQLite, embeds, fits BERTopic, and shows the
   named topics with keywords and a per-topic paper table (title, categories,
   citations, link). An inline button enriches the corpus via OpenAlex.
2. **Weekly trends.** Pick a timeline preset (This week, Last 2 weeks, This month,
   Last 30 days, This year, All collected, or a custom range). Trends are computed
   over the papers already collected in step 1 — the timeline is a zoom, not a new
   fetch. Shows weekly coverage, a prevalence chart, an emerging/fading summary, and
   a per-topic drill-down. A partial (unfinished) week is flagged and never labelled
   emerging or fading.
3. **Weekly digest.** Pick a week and generate the grounded summary. Numbers come
   from the computed metrics; the model supplies only prose and cited paper IDs,
   which are validated (invented IDs are dropped and flagged).

**Tab 2 — Evaluation.** Compare BERTopic to the TF-IDF + K-means baseline on the
same corpus and audit digest citations.

**For meaningful trends, collect at least two complete past weeks.** Emerging/fading
compares adjacent complete weeks, so a single week (or a still-running current week)
yields "insufficient evidence" by design.

## Command line

The same steps are available as CLI subcommands (useful for scripted/headless runs):

```bash
# Collect the newest N papers per ISO week across a date range into SQLite.
uv run --locked --extra ml python -m research_radar collect-range \
  --since 2026-11-16 --until 2026-11-30 --per-week 150

# Enrich stored papers with OpenAlex citations/affiliations.
OPENALEX_CONTACT_EMAIL=you@example.edu \
  uv run --locked --extra ml python -m research_radar enrich --limit 100

# Fit one shared BERTopic model over a date range and compute weekly trends.
uv run --locked --extra ml python -m research_radar analyze \
  --since 2026-11-16 --until 2026-11-30

# Compare BERTopic to the TF-IDF + K-means baseline; writes a report.
uv run --locked --extra ml python -m research_radar evaluate
```

`collect-range` and `analyze` enforce the same **two-week minimum** as the UI.
`evaluate` writes a JSON + Markdown report under `data/evaluations/` (Git-ignored).
A legacy `python -m research_radar demo` runs the original single-batch MVP and
writes an ignored run directory under `data/runs/`.

## Design notes

- **Per-week collection.** Each ISO week in the range is fetched newest-first and
  capped at `per_week`, so every week is populated. This keeps weekly counts
  comparable; a global "newest N" cap would pile all papers into recent days and
  make trends impossible.
- **Conservative OpenAlex matching.** A paper links to a work only on strong
  evidence (DOI, arXiv landing URL, or exact title + author surname + near year).
  Weaker evidence is `unmatched`/`ambiguous`; an unknown citation count stays
  **unknown**, never zero; a transport error never discards the arXiv paper.
- **Honest trends.** One shared topic model is fit across the range, so topic IDs
  mean the same thing every week. Coverage is derived from the fit's papers (so the
  coverage table can never contradict the corpus). Missing/partial weeks are shown
  as such and never read as zero or as a decline.
- **Grounded digest.** Displayed numbers are rendered from computed metrics, not the
  LLM. Abstracts are passed as untrusted data. Citations are validated; structural
  checks do not claim the prose is factually true (that needs human review).
- **Topic naming.** BERTopic produces the topics; Gemini only turns keywords into a
  readable title. Without a key (or if quota is exhausted) topics still work with
  keyword labels, and the UI states that naming fell back.

Parameters (seeded UMAP: 10 neighbors, 2 dims, cosine; HDBSCAN: min cluster size 5,
min samples 2; English-stop-word uni/bi-gram keywords) are modest demo defaults,
not tuned optima. This is a bounded sample, not the full arXiv population.

## Configuration

`.env` is loaded explicitly at startup; see `.env.example`. Common settings:

- `RESEARCH_RADAR_DATA_DIR` — local data root (default `./data`); the SQLite file is
  `<data_dir>/research_radar.sqlite3`.
- `EMBEDDING_MODEL` / `EMBEDDING_REVISION` — set both together to change the model.
- `OPENALEX_CONTACT_EMAIL` — optional, joins OpenAlex's polite pool.
- `LLM_MODEL` — Gemini model (default `gemini-3.5-flash`; the catalogue changes, so
  pick a current `generateContent` model).
- `GEMINI_API_KEY` / `LLM_API_KEY` — digest credential; never committed.

## Checks

```bash
uv run --locked --extra ml pytest           # 41 offline tests (mocks/fixtures)
uv run --locked --extra ml ruff check .
uv run --locked --extra ml ruff format --check .
```

Routine tests are fully offline — arXiv, OpenAlex, and Gemini are mocked. Live
behavior is verified by the CLI commands above; evidence is recorded in
[docs/INCREMENTS_2_6_VALIDATION.md](docs/INCREMENTS_2_6_VALIDATION.md) and
[docs/INCREMENT_1_VALIDATION.md](docs/INCREMENT_1_VALIDATION.md).

## Architecture

`src/research_radar/` separates configuration, external clients, ingestion,
persistence, modeling, analysis, the LLM boundary, and the dashboard:

| Module | Responsibility |
| --- | --- |
| `config.py` | Settings and explicit environment loading |
| `api/arxiv_client.py` | arXiv retrieval with pacing and timeouts |
| `api/openalex_client.py` | Conservative OpenAlex enrichment |
| `data/ingestion.py` | `Paper` record, normalization, dedup |
| `data/storage.py` | SQLite schema and idempotent writes |
| `data/history.py` | Per-week date-range collection + enrichment |
| `modeling/embeddings.py` | Sentence Transformer encoding |
| `modeling/topics.py` | BERTopic fitting + keyword labels |
| `analysis/trends.py` | Weekly prevalence and trend classification |
| `analysis/history_analysis.py` | One shared fit + coverage over a range |
| `analysis/evaluation.py` | BERTopic vs TF-IDF+K-means + digest audit |
| `llm/summarizer.py` | Gemini boundary: topic names + weekly digest |
| `dashboard/app.py` | Two-tab Streamlit UI |

See [docs/architecture.md](docs/architecture.md) and
[docs/INCREMENTS.md](docs/INCREMENTS.md) for boundaries and the increment plan.

## Analysis / evaluation element (for the oral defense)

Defensible components, any of which can be explained in a minute:

- **Weekly trend statistics.** Per-topic prevalence = topic share of that week's
  collected papers (outliers included in the denominator). A topic is classified
  **emerging** / **fading** when the week-over-week percentage-point change exceeds
  a threshold with enough support, **stable** otherwise, and **insufficient
  evidence** when the weeks are not comparable (partial, missing, or too few
  papers). Verified against hand-calculated fixtures.
- **Topic-model evaluation.** BERTopic vs a TF-IDF + K-means baseline on the same
  corpus, compared by outlier coverage, cosine **silhouette**, runtime, and
  **Adjusted Rand Index** (permutation-invariant, so independent fits are not
  assumed to share topic IDs). A neutral/negative result is treated as valid.

## Local artifacts (ignored by Git)

Virtual environments, `.env`, the SQLite database, downloaded papers, caches, model
weights, and evaluation outputs are Git-ignored. Only source, docs, tests,
`pyproject.toml`, and `uv.lock` are tracked.

## Experiences and lessons learned

This project was built collaboratively with AI coding assistants — **Kiro** (an
agentic assistant in the Kiro IDE) and **Codex** — used as copilots. I (the
student) directed the work, made the product and scope decisions, tested the app,
reported bugs from the running UI, and chose how each issue should be resolved; the
assistants did most of the implementation, explained trade-offs before changing
code, and ran the checks.

### My role / what I drove

- Set the direction and insisted the project satisfy the full brief (topics,
  emerging/fading trends, LLM "what's new this week", OpenAlex citations and
  affiliations), not just a topic-modelling MVP.
- Chose the LLM provider (Gemini) and supplied the API key via `.env`.
- Made the key UX decisions: a single scrolling dashboard plus a separate
  Evaluation tab; readable topic **names** instead of "topic 0 / topic 1"; a
  category column in the paper table.
- Redesigned data collection with the assistant: moved from fixed per-week sample
  batches to a **date-range** collection, then to a **per-week cap** after we found
  that a global "newest N" cap starved older weeks and broke trends.
- Required a **hard two-week minimum** on the collection range (enforced in the
  backend, not just the UI) because trends need two comparable weeks.
- Caught real bugs by running the app and pasting the output back: a digest that
  worked, trends that showed empty/contradictory coverage ("100 papers / 0
  collected"), and topics that displayed as raw keywords.
- Handled the Git/GitHub side (authentication and the push to a public repo).

### Approximate prompts I used

Paraphrased from the actual session:

- "Track topics on arXiv cs.AI, cs.LG, cs.CL by embedding abstracts and topic
  modelling them; show emerging and fading topics; add a 'what's new this week'
  summary written by an LLM. Does the current state satisfy this?"
- "I need topic names instead of just topic 0, topic 1 — do both a keyword label
  and an LLM-generated name."
- "Explain how each tab works, concisely, before changing anything."
- "I don't like how dates work — keep this week / this month / this year as quick
  selects but add a date picker for specific ranges."
- "Why are week increments mandatory in topic discovery? Can't it be any dates I
  select?"
- "Can we make sections 2 and 3 not depend on previously loaded papers — just use
  the papers selected in section 1?"
- "Restrict the user from selecting future dates" and "hard-enforce the two-week
  minimum."
- "This trends section is broken — here is what it output" (with screenshots of the
  empty chart and the contradictory coverage table).
- "Did I understand correctly that BERTopic makes labels and Gemini turns them into
  proper topics?" (clarifying the naming step).
- "Reset the app so the database is empty."
- "How do I set up the Git repo from the terminal?"

### What had to be fixed by hand / notable corrections

- **Gemini model name.** The documented default `gemini-2.5-flash` returned HTTP 404
  live; we verified the current catalogue and switched the default to
  `gemini-3.5-flash`, kept configurable via `LLM_MODEL`.
- **Reasoning-token truncation.** Early digests failed JSON parsing because the
  model spent the output budget on internal "thinking" tokens; fixed by raising
  `maxOutputTokens` and handling `finishReason=MAX_TOKENS` explicitly.
- **Structured output.** The LLM often skipped the free-text citations line, so we
  moved to Gemini's JSON `responseSchema` for reliable `summary` + `citations`.
- **Trends starved by the cap.** A global newest-N cap put all papers in one week;
  switching to a **per-week** cap is what finally made emerging/fading work (a live
  run then produced 2 emerging, 2 fading, 18 stable across two weeks).
- **Coverage contradiction.** Coverage was read from a stale checkpoint table and
  disagreed with the fit ("100 papers / 0 collected"); fixed by deriving coverage
  directly from the papers in the analysis.
- **Quota exhaustion.** The free Gemini quota ran out mid-session; we made the
  keyword-label fallback presentable and surfaced *why* naming fell back instead of
  failing silently.

### Lessons

- An LLM is best used as a thin, checkable layer: here it only **names** topics and
  **writes** the digest, while BERTopic and plain Python do the analysis. Numbers
  are computed and rendered deterministically, and model output (citations) is
  validated — so a wrong or missing LLM response degrades gracefully instead of
  corrupting results.
- Sampling choices dominate downstream analysis: the single change from a global cap
  to a per-week cap was the difference between "trends never work" and "trends
  work". Getting the data shape right mattered more than any modelling tweak.
- Free-tier LLM quotas are a real constraint; designing every LLM feature to have a
  non-LLM fallback kept the app usable when the quota ran out.
- Running the actual UI and feeding the output back caught bugs that passing tests
  did not (empty charts, contradictory coverage) — end-to-end checking matters.

## Known limitations

- Topic/trend results describe a **bounded sample**, not all of arXiv.
- Trends need at least two complete collected weeks; a partial current week is shown
  but not classified.
- Topic quality depends on sample size; small corpora give noisy, generic clusters.
- LLM topic names and digest prose are **not** guaranteed factually correct; only
  citation resolution and numeric rendering are checked automatically.
- A fresh-virtualenv install from `uv.lock` and a public deployment are the delivery
  items still being finalized; see [docs/INCREMENTS.md](docs/INCREMENTS.md).
