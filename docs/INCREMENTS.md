# AI Research Trend Radar — Development Increments

## Overall project objective

Build a local application that retrieves research papers from arXiv categories
`cs.AI`, `cs.LG`, and `cs.CL`, discovers topics from abstract embeddings, tracks
research activity over time, and produces grounded weekly research digests.
Deliver six cumulative, independently demonstrable vertical slices.

## Requirements, proposals, and current state

- **Supplied requirements:** the project initialization brief and the six scopes
  supplied by the project owner define this roadmap. No separate instructor rubric
  has been supplied; this document does not assert additional grading requirements.
- **Proposed implementation choices:** technical tasks and operational acceptance
  checks below translate those scopes into a practical plan. Suggested algorithms,
  thresholds, and dataset windows are project decisions, not instructor mandates.
  Resolve and record open choices before relying on them in a demo.
- **Current state:** Increments 1–5 are implemented and verified on real data;
  Increment 6 integrates everything into a five-tab dashboard and is In Progress,
  with one open acceptance item (a clean-virtualenv install re-verification).
  Completion rests on the verification records below.
- **Authorization:** the project owner authorized implementation of all increments
  (2–6) and selected the Gemini API for the LLM digest.

## Architecture overview

Preserve the existing `src/research_radar/` layout and the boundaries described in
[architecture.md](architecture.md):

| Component | Responsibility | First used |
| --- | --- | --- |
| `config.py` | Explicit settings loading and validation | 1 |
| `api/arxiv_client.py` | arXiv retrieval and response handling | 1 |
| `api/openalex_client.py` | Metadata enrichment | 2 |
| `data/ingestion.py` | Normalize, deduplicate, and coordinate ingestion | 1 |
| `data/storage.py` | SQLite persistence and ingestion state | 2 |
| `modeling/embeddings.py` | Configurable Sentence Transformer embeddings | 1 |
| `modeling/topics.py` | BERTopic fitting and topic assignment | 1 |
| `analysis/trends.py` | Weekly aggregation and trend metrics | 3 |
| `llm/summarizer.py` | Grounded digest generation and provider boundary | 4 |
| `dashboard/app.py` | Streamlit presentation of results and errors | 1–6 |

Initial slice: arXiv → normalized papers → embeddings → BERTopic → dashboard.
Later slices add enrichment and SQLite, weekly metrics, then an LLM digest.
Use typed functions and simple explicit records as needed; avoid speculative
frameworks or layers. Keep SQL, provider calls, model loading, and presentation
inside their respective boundaries. Imports must not trigger external work.

Keep Python 3.11+ compatibility, uv, the existing `ml` extra, pytest, and Ruff.
SQLite uses the standard library. Secrets, databases, downloaded papers, caches,
and model weights remain outside version control in ignored local paths.


Technology tables below describe planned use, not completed integration. Later
increments reuse earlier technologies; Python, uv, pytest, and Ruff apply
throughout. Proposed additions remain decisions to confirm during implementation,
and dependency declarations will be updated only when implementation needs them.

## Increment dependency order and tracking

`1 → 2 → 3 → 4 → 5 → 6`

Each demo includes its predecessors' working features. “Independently demonstrable”
means a documented scenario with a visible result at that milestone, not six
separate applications. Collect experiment metadata from Increment 1 onward;
consolidated evaluation follows once topics, trends, and summaries exist.

| Increment | Demonstrable result | Status |
| --- | --- | --- |
| 1 — Basic MVP (Current Lab) | Real papers become inspectable topics | Completed |
| 2 — Research Data Pipeline | Persist, enrich, and safely rerun ingestion | Completed |
| 3 — Temporal Trend Analysis | Inspect weekly topic activity and classifications | Completed |
| 4 — LLM Weekly Research Digest | Read a digest with traceable claims and references | Completed |
| 5 — Evaluation and Experimentation | Reproduce comparisons and inspect limitations | Completed |
| 6 — Final Integration and Delivery | Run the integrated application from a clean setup | In Progress |

Allowed status values: **Not Started / In Progress / Completed**. Update both the
summary table and the increment status. Check tasks only after doing them; mark
Completed only after every acceptance criterion has recorded evidence. Evidence
may be a command result, report, screenshot, or local artifact reference, with date,
code revision when available, data snapshot, and parameters. Never store secrets
or large artifacts in this document. A failed or deferred criterion stays open.

## Definition of Done

For each increment:

- The documented demonstration runs end to end on real data where required.
- Every acceptance criterion passes; verification evidence is linked below it.
- Relevant automated tests pass; failures and degraded behavior are explicit.
- `uv run --locked --extra ml pytest`, `uv run --locked --extra ml ruff check .`,
  and `uv run --locked --extra ml ruff format --check .` pass.
- Setup, configuration, demo steps, and limitations reflect the implemented state.
- Dependencies and `uv.lock` remain consistent; local data and credentials are ignored.
- Earlier completed demo scenarios still work after integration.

Completion records describe observed outcomes, not expected results. This roadmap
adds no deadline, grade target, accuracy guarantee, or mandatory deployment.

## Increment 1 — Basic MVP (Current Lab)

**Status:** Completed

### Objective

Demonstrate the core AI pipeline with a small, feasible lab prototype.

### Functional requirements

Retrieve 50–100 real arXiv papers spanning `cs.AI`, `cs.LG`, and `cs.CL`; normalize
titles, abstracts, authors, publication dates, categories, and URLs; generate
pretrained Sentence Transformer embeddings; discover topics using BERTopic; show
paper counts, topics, keywords, and representative papers in Streamlit. Provide
reproducible demo steps, a small smoke test, and basic error handling.

### Technologies and planned use

| Technology | Planned use | Selection status |
| --- | --- | --- |
| Python 3.11+, uv, Hatchling | Runtime, locked environment, and existing package build | Existing project conventions |
| arXiv API and `arxiv` | Retrieve the bounded real-paper sample | Selected; dependency configured |
| pandas and NumPy | Normalize records, tabulate results, and handle embedding arrays | Selected; dependencies configured |
| Sentence Transformers | Generate pretrained abstract embeddings | Selected in the `ml` extra; all-MiniLM-L6-v2 revision pinned in configuration |
| BERTopic | Discover topics and extract keywords/representative papers | Selected in the `ml` extra; seeded UMAP/HDBSCAN settings recorded per run |
| Streamlit | Display counts, topics, source papers, and basic error states | Selected; dependency configured |
| `python-dotenv` and Python standard library | Load local settings and support snapshot/manifest handling | Implemented; JSON paper snapshots and run manifests |
| pytest and Ruff | Smoke/error tests, linting, and formatting | Existing development dependencies |

### Technical tasks — proposed implementation plan

- [x] Add only settings needed for categories, sample size, local artifacts, and model selection.
- [x] Fetch a bounded sample and normalize records, retaining arXiv IDs and removing duplicates.
- [x] Validate usable abstracts and report rejected records or an insufficient sample.
- [x] Select a compact pretrained Sentence Transformer suitable for the lab machine; record its identifier and revision.
- [x] Generate embeddings explicitly and fit BERTopic with small-corpus parameters and a recorded random seed where supported.
- [x] Show counts, topic sizes, keywords, representative titles, abstracts, and source links.
- [x] Label BERTopic outliers explicitly and handle empty or all-outlier results without inventing topics.
- [x] Avoid recomputing models on every Streamlit rerun; use simple local caching or explicit execution.
- [x] Save an ignored local paper snapshot and run metadata for replay; defer SQLite to Increment 2.
- [x] Document first-run downloads, hardware used, exact commands, and live-fetch versus snapshot replay.
- [x] Add a bounded pipeline smoke test and checks for network failure, empty input, and model-loading failure; keep routine tests independent of live APIs.

### Expected deliverables

A working arXiv-to-topics dashboard; a real local sample and run manifest; a
repeatable demo procedure; small tests and actionable error messages. The manifest
records query/date bounds, paper IDs, retrieval time, model revision, parameters,
and seed. Local snapshots are generated or supplied separately, never committed.

### Acceptance criteria

- A recorded live run yields 50–100 unique usable real papers with all three target
  categories represented; cross-listed papers count once in the total.
- Every retained record has all required fields, a usable abstract, a parseable
  publication date, and a source URL. Rejections are counted and explained.
- The embedding matrix has one finite vector per retained paper. BERTopic assigns
  every paper a topic or an explicitly displayed outlier label.
- At least one non-outlier topic is visible with keywords and a representative
  paper whose link and content match a retrieved record. An all-outlier run is
  reported honestly but does not satisfy the successful demo criterion.
- Dashboard totals reconcile with retained papers, topic membership, and outliers.
- Replaying the same saved sample and recorded settings preserves input IDs and
  counts and produces inspectable topics. Any stochastic variation is documented;
  bitwise reproducibility across hardware is not assumed.
- The smoke test passes; simulated retrieval failure, empty input, and model failure
  produce clear messages instead of an unexplained crash.
- Another run follows the documented commands without source edits; observed
  runtime and hardware are recorded rather than an unmeasured speed promise.

### Dependencies on previous increments

None. Uses the existing scaffold and optional ML dependencies. Initial live fetch
and model download need network access; replay needs the local sample and model cache.

### Explicit out of scope

OpenAlex, SQLite, historical trends, LLM integration, advanced UI, scheduling,
large-scale collection, and model fine-tuning.

**Verification evidence:** [Increment 1 validation](INCREMENT_1_VALIDATION.md),
verified 2026-11-12: 75 real papers, 8 topics, 8 outliers; matching offline replay;
13 passing tests, Ruff checks, dashboard interactions, and server health check.

## Increment 2 — Research Data Pipeline

**Status:** Completed

### Objective

Make the existing demo's data reusable, enriched, and safe to ingest incrementally.

### Functional requirements

Enrich papers through OpenAlex, persist them in SQLite, handle duplicates and
missing metadata, recover from API errors and rate limits, and support reproducible
incremental ingestion.

### Technologies and planned use

| Technology | Planned use | Selection status |
| --- | --- | --- |
| OpenAlex API and HTTPX | Retrieve enrichment metadata with explicit timeout/retry handling | Selected; HTTPX configured, API access details to verify |
| SQLite and standard-library `sqlite3` | Store papers, enrichment, and ingestion checkpoints | Selected; schema open, no ORM planned |
| `arxiv`, pandas, and Python standard library | Incremental retrieval, normalization, IDs, timestamps, and logging | Reuse Increment 1 stack |
| Streamlit | Display persisted records and enrichment status | Reuse existing dashboard |
| pytest, `unittest.mock`, and temporary SQLite databases | Test duplicates, partial metadata, retries, and recovery | Proposed test approach; no new test framework needed |

### Technical tasks — proposed implementation plan

- [x] Define a minimal schema for papers, enrichment provenance, and ingestion runs (`data/storage.py`: papers, enrichment, windows, analyses, digests tables).
- [x] Define canonical arXiv identity and version handling; use DOI or explicit identifiers for enrichment matching where available (`Paper.version`/`Paper.doi`, optional with defaults so old snapshots still load).
- [x] Implement SQLite reads and transactional writes with uniqueness constraints (`connect()` commits/rolls back; `put_papers()` upserts by ID, keeps newest version).
- [x] Add OpenAlex enrichment for citations and affiliations, with retrieval timestamps and explicit unmatched states (`api/openalex_client.py`: matched/unmatched/ambiguous/error; unknown citations stay `None`).
- [x] Add bounded retries, timeouts, rate-limit handling, and resumable ingestion state (`fetch_metadata` retries on 429/5xx; `collect_history` checkpoints each window transactionally).
- [x] Record query bounds, cursor/checkpoint, counts, and failures for each run (window payloads store query, limit, sampled flag, rejected list, retrieved_at).
- [x] Route the existing dashboard pipeline through persisted records and show enrichment status (**Data pipeline** tab reads SQLite and shows status/citations/affiliations).
- [x] Test duplicate replay, missing fields, ambiguous matches, API failure, and interruption recovery (`tests/test_pipeline.py`).

### Expected deliverables

Persistent ingestion and enrichment flow, documented schema and rerun procedure,
local SQLite database, and ingestion/error tests.

### Acceptance criteria

- A documented ingestion run stores real arXiv records and demonstrates at least
  one verified OpenAlex match with citation/affiliation fields where available.
- Replaying identical input leaves the unique paper count unchanged; adding a
  known set of new IDs increases it by exactly that set's size.
- Missing or unmatched metadata remains explicitly unavailable, without dropping
  the arXiv paper or treating an unknown citation count as zero.
- Simulated rate limits and transient errors follow bounded retries; permanent
  failures are recorded. An interrupted run resumes without duplicate records.
- A process restart can populate the dashboard from SQLite without refetching papers.
- Saved query and snapshot metadata explain which records were used; replaying a
  fixed input reproduces stored identities even if live API metadata later changes.

### Dependencies on previous increments

Increment 1's normalized records and working dashboard pipeline.

### Explicit out of scope

Historical trend metrics, LLM summaries, distributed ingestion, cloud databases,
complex migration frameworks, and automated scheduling.

**Verification evidence:** [Increments 2–6 validation](INCREMENTS_2_6_VALIDATION.md).
Verified 2026-12-07: a live run collected 9 windows (3 weeks × 3 categories) into
SQLite storing 41 unique papers with 0 errors; OpenAlex enrichment produced 39
matched, 1 unmatched, 1 ambiguous, 0 error; a verified live match carries an
integer citation count and real affiliations; a new process populated the
dashboard from SQLite without refetching. Offline tests cover idempotent/version
writes, unknown-citation handling, conservative matching, API failure, and
interruption recovery.

## Increment 3 — Temporal Trend Analysis

**Status:** Completed

### Objective

Show how topic activity changes over time using consistent assignments and
interpretable weekly metrics.

### Functional requirements

Collect an appropriate historical corpus, maintain comparable topics across time,
aggregate weekly publication activity, calculate normalized prevalence and growth,
classify emerging/stable/fading topics, and visualize their histories.

### Technologies and planned use

| Technology | Planned use | Selection status |
| --- | --- | --- |
| pandas and NumPy | Weekly aggregation, prevalence, growth, and numerical checks | Reuse configured dependencies |
| BERTopic and Sentence Transformers | Assign historical papers to a consistent versioned topic model | Reuse `ml` extra; consistency strategy open |
| SQLite and `sqlite3` | Read historical records and persist derived results/provenance as needed | Reuse Increment 2 persistence |
| Streamlit built-in charts and tables | Show weekly histories and supporting papers | Proposed minimal visualization choice; no additional chart library required initially |
| pytest | Verify hand-calculated metrics, zero baselines, and missing-week behavior | Reuse existing test stack |

### Technical tasks — proposed implementation plan

- [x] Choose and justify a historical window, coverage strategy, and minimum support (bounded multi-week corpus, Monday-start UTC weeks, min_support 3, threshold 2 pp; configurable).
- [x] Ingest historical papers and record completeness, truncation, and category coverage (`data/history.py` window payloads + `window_snapshot` coverage flags).
- [x] Choose a topic consistency strategy; one fixed model is fit across the analysis corpus (`analysis/history_analysis.py`), not independent weekly fits.
- [x] Version the model and assignments; never silently compare IDs from different fits (analysis_id + stored assignments; trends compare within one fit).
- [x] Define week boundaries, publication-date semantics, missing weeks, and partial-week handling (documented in `analysis/trends.py`; partial/missing weeks never read as zero).
- [x] Compute topic counts and normalized prevalence with an explicit corpus denominator and outlier policy (denominator = collected papers per week including outliers).
- [x] Define growth, zero-baseline behavior, support thresholds, and deterministic classification rules (zero baseline → growth `None`, flagged; emerging/stable/fading/insufficient).
- [x] Add weekly charts and topic drill-down to supporting papers (**Trends** tab: coverage table, prevalence line chart, per-topic drill-down).
- [x] Test calculations against a hand-calculated small fixture and edge cases (`tests/test_pipeline.py`: hand-calculated prevalence/growth, missing week, zero baseline).

### Expected deliverables

Historical corpus manifest, versioned assignments, documented metric definitions,
weekly trend views, and numeric correctness tests.

### Acceptance criteria

- The documented corpus spans the chosen period with weekly coverage counts;
  collection gaps and partial weeks are visible rather than interpreted as declines.
- Each chart compares assignments from one declared model version or a documented,
  verified alignment; topic IDs from independent fits are not treated as equivalent.
- Weekly counts and prevalence match hand-calculated fixture values under the
  documented denominator and deduplication rules.
- Growth calculations handle zero baselines, low support, and missing weeks without
  unlabelled infinities or misleading classifications.
- Fixtures demonstrate emerging, stable, and fading cases under explicit rules;
  real-data labels are shown only when supported, with insufficient evidence flagged.
- A selected topic's chart reconciles with its weekly paper list and displayed metrics.

### Dependencies on previous increments

Increment 2's persistent, repeatable ingestion and Increment 1's topic pipeline.

### Explicit out of scope

LLM summaries, forecasting, causal claims, real-time monitoring, and automatic
retraining or sophisticated cross-model alignment unless the chosen strategy needs it.

**Verification evidence:** [Increments 2–6 validation](INCREMENTS_2_6_VALIDATION.md).
Verified 2026-12-07: a shared BERTopic model fit over 41 papers across 3 weeks
produced 4 topics; the two complete weeks yielded 1 fading and 3 emerging
classifications, while the current partial week (0 collected so far) was flagged
partial and labelled insufficient evidence rather than a decline. Hand-calculated
fixtures confirm prevalence, percentage-point change, growth, zero-baseline, and
missing-week behavior.

## Increment 4 — LLM Weekly Research Digest

**Status:** Completed

### Objective

Generate a verifiable “What's new this week?” digest from papers and computed trends.

### Functional requirements

Use a configurable LLM provider, ground summaries in actual records and metrics,
include verifiable references, handle incomplete information, and prevent unsupported
numerical claims from being presented as verified results.

### Technologies and planned use

| Technology | Planned use | Selection status |
| --- | --- | --- |
| Configurable LLM API/provider and model | Generate the weekly digest from bounded evidence | Open; no provider, paid service, or SDK selected |
| HTTPX or the selected provider's official Python SDK | Make generation requests and handle provider errors | Transport choice deferred; HTTPX already configured |
| Python standard library and explicit validation functions | Assemble evidence and validate returned paper IDs and numerical claims | Proposed lightweight approach; output format open |
| `python-dotenv` | Load local provider settings and credentials | Reuse configured dependency |
| SQLite, pandas, and Streamlit | Retrieve papers/metrics and present traceable digests | Reuse earlier increments |
| pytest and `unittest.mock` | Exercise invalid citations/numbers and provider failure without live calls | Reuse test tooling; no agent framework planned |

### Technical tasks — proposed implementation plan

- [x] Select a provider/model explicitly and document credentials, limits, and any usage costs before integration (Gemini via REST; model configurable, default `gemini-3.5-flash` verified against the live catalogue).
- [x] Build a bounded weekly evidence bundle with paper IDs, abstracts, links, metric values, and coverage caveats (`build_evidence`, capped at 12 papers / 600 abstract chars).
- [x] Add a small provider boundary, explicit generation action, timeout handling, and configurable settings (`llm/summarizer.py` + `LLMSettings`; generation only on button press/CLI).
- [x] Require references tied to bundle IDs; validate returned references before display (structured JSON `citations` validated against the bundle; invalid IDs dropped and flagged).
- [x] Prefer rendering numeric statements from computed fields; reject or flag unmatched model-generated numbers (numbers rendered via `render_metrics_markdown`; the model is instructed to emit no numbers).
- [x] Treat paper text as untrusted evidence, not instructions to the summarizer (explicit prompt instruction; abstracts passed as data).
- [x] Record prompt version, model, week, evidence IDs, and generation time (digest `provenance` + `evidence_paper_ids` + `generated_at`).
- [x] Display the digest and source links, including insufficient-data and provider-error states (**Weekly digest** tab; typed `DigestError` for missing credential/empty week/rate limit/timeout/provider error/truncation).
- [x] Test fabricated IDs, unsupported numbers, incomplete evidence, and provider failures (`tests/test_pipeline.py`, mocked responses; plus a verified live generation).

### Expected deliverables

Configurable digest generation, evidence/provenance records, dashboard digest view,
and grounding/error tests. No paid provider is presumed by this roadmap.

### Acceptance criteria

- A documented real generation produces a digest for a specified week using the
  selected configurable provider without embedding credentials in code.
- Every published substantive research claim has a reference to an input paper or
  computed metric; every cited ID resolves to the corresponding stored record/link.
- All displayed numerical claims reconcile with the evidence bundle. A test response
  containing an invented number or reference is rejected, omitted, or visibly flagged.
- Missing comparisons or incomplete coverage lead to an explicit caveat or withheld
  claim; they do not produce invented growth values.
- A reviewer can trace the digest to its week, model, prompt version, and evidence.
- Provider failure leaves the existing paper/topic/trend views usable. Tests cover
  missing credentials and empty weekly input without requiring live paid calls.

### Dependencies on previous increments

Increment 3's metrics and Increment 2's stored papers and provenance.

### Explicit out of scope

Autonomous agents, external browsing by the LLM, fine-tuning, email distribution,
automatic weekly scheduling, and a guarantee that automated checks prove all prose true.

**Verification evidence:** [Increments 2–6 validation](INCREMENTS_2_6_VALIDATION.md).
Verified 2026-12-07: a real Gemini generation (`gemini-3.5-flash`) for week
2026-11-30 produced grounded prose plus 9 validated citations, all resolving to
stored papers, with 0 invalid/dropped; displayed numbers come from the computed
metrics line, not the model. The provenance records model, prompt version, week,
analysis ID, evidence IDs, and generation time. The credential is read from `.env`
and never logged.

## Increment 5 — Evaluation and Experimentation

**Status:** Completed

### Objective

Measure usefulness and limitations of topics, trends, and grounded summaries with
reproducible experiments.

### Functional requirements

Evaluate topic quality and interpretability, compare BERTopic to a simple baseline,
test trend stability and sensitivity, assess summary factuality/citation grounding,
and document parameters, results, and limitations.

### Technologies and planned use

| Technology | Planned use | Selection status |
| --- | --- | --- |
| BERTopic and Sentence Transformers | Evaluate the implemented topic pipeline | Reuse `ml` extra |
| scikit-learn: TF-IDF and K-means | Implement a simple topic-clustering comparison baseline | Proposed; confirm baseline and declare a direct dependency when used |
| pandas and NumPy | Compare experimental results, sensitivity, and audit counts | Reuse configured dependencies |
| Python scripts, JSON/CSV results, and Markdown reports | Record parameters, run experiments, and document findings | Proposed lightweight format; local result data stays ignored |
| Human review rubric | Assess topic interpretability and digest factuality against sources | Evaluation method, not a software dependency; rubric/sample open |
| pytest and Ruff | Check evaluation calculations and keep experiment code maintainable | Reuse development tooling |

### Technical tasks — proposed implementation plan

- [x] Write an evaluation protocol before comparing results (declared in the `analysis/evaluation.py` docstring and the generated report: corpus, metrics, agreement measure, sensitivity).
- [x] Select a simple baseline, such as TF-IDF plus K-means; explain preprocessing and topic-count choices (TF-IDF English stop words, 1–2 grams, min_df=2; K = BERTopic non-outlier topic count).
- [x] Compare methods on the same paper snapshot and record quality measures, outlier coverage, and examples (topic count, outlier coverage, cosine silhouette, runtime, sizes).
- [x] Vary declared seeds and selected modeling/trend parameters; compare assignments or align labels before comparing runs (baseline refit under 2 seeds; ARI is permutation-invariant).
- [x] Measure sensitivity of prevalence, rankings, and emerging/fading classifications (`classification_agreement` compares trend labels across runs by (week, topic)).
- [x] Review a declared sample of digest claims and citations against their evidence; record supported/unsupported/unclear (`audit_digest`; Evaluation tab shows supported/unsupported/dropped counts).
- [x] Save configurations and compact results; document hardware, runtime, failure cases, and sampling limitations (`write_report` writes JSON + Markdown under `data/evaluations/`).
- [x] Write reproducible experiment instructions and explain resulting recommendations (`python -m research_radar evaluate`; README full-pipeline section).

### Expected deliverables

An experiment report, baseline comparison, sensitivity results, summary-grounding
audit, and rerunnable evaluation commands with parameter manifests.

### Acceptance criteria

- The report states sample sizes, corpus IDs/date range, parameters, metric formulas,
  and review rubric, so the comparisons can be repeated.
- BERTopic and the baseline run on the same declared corpus; the report includes
  measured results and representative qualitative examples for both.
- At least two declared settings or seeds are compared for trend sensitivity, with
  measured changes in rankings/classifications and a stated comparison method.
- The digest audit identifies each reviewed claim/reference and its judgment, and
  reports counts and denominators rather than only anecdotal examples.
- Repeating documented evaluation commands reproduces deterministic metrics within
  declared tolerances; variability in stochastic or human measures is reported.
- Conclusions acknowledge failures and limitations. Completion does not require
  BERTopic to beat the baseline or meeting an invented accuracy target.

### Dependencies on previous increments

Increments 1–4; topic, trend, and digest outputs must exist for evaluation.

### Explicit out of scope

Exhaustive hyperparameter search, training new foundation models, large annotation
campaigns, statistical significance claims unsupported by sample size, and grade targets.

**Verification evidence:** [Increments 2–6 validation](INCREMENTS_2_6_VALIDATION.md).
Verified 2026-12-07 on the 41-paper corpus: BERTopic 4 topics, outlier coverage
0.902, cosine silhouette 0.091, vs TF-IDF + K-means (K=4) coverage 1.000,
silhouette 0.027; cross-method ARI 0.090; baseline seed-stability ARI 0.310. The
saved report (`data/evaluations/`) states the protocol and limitations. This is a
measured result on a small sampled corpus, not an accuracy claim.

## Increment 6 — Final Integration and Delivery

**Status:** In Progress

### Objective

Deliver a coherent, documented application that works from a clean environment.

### Functional requirements

Improve dashboard usability, integrate completed components, broaden tests and
error handling, finalize setup/documentation, and verify a clean installation.

### Technologies and planned use

| Technology | Planned use | Selection status |
| --- | --- | --- |
| Streamlit | Integrate views and improve navigation, loading, and error states | Reuse selected UI framework |
| Existing arXiv/OpenAlex, SQLite, modeling, and chosen LLM components | Exercise the full application workflow | Integrate prior increments; no new architecture layer |
| pytest, `unittest.mock`, and Streamlit's `AppTest` | Unit, integration, dashboard, and failure-path checks | Proposed use of existing testing capabilities |
| uv, `uv.lock`, Python 3.11+, and Hatchling | Verify repeatable installation and package behavior in a clean environment | Existing project conventions |
| Ruff and Markdown documentation | Final quality checks, setup instructions, and verification records | Existing tooling; no Docker, CI/CD, or cloud platform added |

### Technical tasks — proposed implementation plan

- [x] Connect ingestion, persistence, topics, trends, and digest views into a clear user flow (five dashboard tabs: MVP, Data pipeline, Trends, Weekly digest, Evaluation).
- [x] Show loading, empty, partial-data, retry, and failure states with actionable guidance (spinners, empty-state info boxes, `_guard` per-tab error isolation, partial-week flags).
- [x] Add focused unit, integration, and dashboard tests across component boundaries (`tests/test_mvp.py`, `tests/test_pipeline.py`; AppTest dashboard checks).
- [x] Keep routine tests offline using small fixtures; separate opt-in live integration checks (all 37 tests are offline/mocked; live checks are explicit CLI commands recorded in validation).
- [x] Reconcile configuration examples, dependency lock, README, architecture, and demo instructions (`.env.example`, README full-pipeline section, architecture.md updated).
- [x] Document model downloads, credentials, local storage, replay, evaluation results, and known limitations (README + validation docs).
- [ ] Verify from a fresh virtual environment without hidden local paths or undocumented caches; document network and credential prerequisites (uv is not on PATH in this environment; a true clean-env install remains unverified — see limitations).
- [x] Run the full demonstration and quality checks; record results and update this roadmap honestly (live collect/enrich/analyze/digest/evaluate run 2026-12-07; 37 tests + Ruff pass).

### Expected deliverables

Integrated dashboard, regression tests, final documentation, clean-setup verification
record, and a complete demonstration procedure.

### Acceptance criteria

- Following the documentation in a fresh environment installs the locked dependencies,
  imports the package, and launches the dashboard without source edits.
- Required data/model acquisition steps work as documented; cached replay is labelled
  as such, and prerequisites for live OpenAlex/LLM calls are explicit.
- One end-to-end demonstration retrieves/persists papers, displays topics and trends,
  and generates a referenced digest using the configured provider.
- The test suite and Ruff checks pass; exercised failure cases include API failure,
  unavailable metadata, empty data, model-loading failure, and LLM failure.
- Representative dashboard interactions preserve counts and evidence links without
  unexpectedly refetching data or retraining models.
- Documentation matches actual commands and settings; a version-control review
  confirms no credentials, local databases, datasets, or model weights are included.
- Completion evidence for all earlier increments is present; unresolved limitations
  are documented and no failed acceptance check is silently marked complete.

### Dependencies on previous increments

Increments 1–5 and their verification records.

### Explicit out of scope

Docker, CI/CD, cloud hosting, authentication, microservices, agent frameworks,
and new research features beyond the agreed scopes.

**Verification evidence:** [Increments 2–6 validation](INCREMENTS_2_6_VALIDATION.md).
The integrated dashboard renders all five tabs with no exception and reads
persisted data after a process restart (verified via Streamlit `AppTest` against
the live SQLite database). The test suite (37 tests) and Ruff lint/format pass.
**Open:** a fresh-virtualenv install from `uv.lock` has not been re-verified in
this environment because `uv` is not on PATH here; the existing `.venv` was used.
This clean-environment check is the one remaining Increment 6 acceptance item.

## Known technical risks

| Risk | Practical mitigation / verification |
| --- | --- |
| 50–100 papers produce weak topics or mostly outliers | Keep MVP parameters appropriate to sample size; inspect real outputs, report outliers, and avoid claiming broad trends from this sample. |
| Cross-listing, revisions, and missing abstracts distort counts | Canonical IDs, explicit version policy, validation, and reconciliation tests. |
| Model downloads and ML dependencies exceed lab resources | Start with a compact model, record runtime/memory observations, and cache locally; verify the ML extra on the demo machine. |
| API limits, outages, or changing metadata break demos | Bounded retries and provenance; distinguish a saved real-data replay from a successful live fetch. |
| Topic IDs drift between fits | Version assignments and use one fixed model or verified alignment before temporal comparisons. |
| Historical sampling bias or incomplete weeks mimic trends | Report coverage and denominator; distinguish missing data from zero activity. |
| Small or zero baselines inflate growth | Document support rules and zero-baseline handling; test edge cases. |
| OpenAlex matching links the wrong work | Prefer explicit identifiers, preserve unmatched states, and inspect enrichment examples. |
| LLM hallucinations, malicious source instructions, or cost overruns | Bound evidence and output, validate references/numbers, treat abstracts as data, and require explicit generation. |
| Streamlit reruns repeat expensive work | Cache by input/model settings or use explicit run actions; verify ordinary UI interactions. |
| Evaluation overfits a convenient sample | Declare protocol and sampling, compare fairly, and report limits rather than universal conclusions. |

## Important design decisions still open

Record the selected option, rationale, date, and affected increment here when resolved.
None of the proposals above silently selects a provider or commits to extra scope.

| Decision | Resolve by | Current state |
| --- | --- | --- |
| Compact embedding model/revision and lab hardware budget | 1 | Resolved 2026-11-12: pinned all-MiniLM-L6-v2, CPU; observed timing in validation report |
| Sample query/date bounds, category sampling, and reproducible replay format | 1 | Resolved 2026-11-12: recent category queries, 75-paper round-robin sample, JSON replay |
| Small-corpus BERTopic parameters and outlier presentation | 1 | Resolved 2026-11-12: seeded UMAP, HDBSCAN minimum cluster size 5, explicit -1 outliers; evaluation deferred |
| SQLite schema, canonical IDs/version policy, and incremental checkpoint rules | 2 | Open |
| OpenAlex matching policy and current access requirements | 2 | Open; verify API documentation during implementation |
| Historical period, collection completeness, week boundaries, and model consistency strategy | 3 | Open |
| Prevalence denominator, growth formula, minimum support, and classification thresholds | 3 | Open |
| LLM provider/model, cost constraints, evidence/output format, and numeric validation | 4 | Open; no paid provider selected |
| Baseline, evaluation metrics, review sample/rubric, and reproducibility tolerances | 5 | Open |
| Final demonstration dataset and clean-environment verification procedure | 6 | Open |

## Update log

| Date | Change | Verification |
| --- | --- | --- |
| 2026-11-12 | Initial roadmap based on supplied scopes and inspected scaffold | Planning only; all increments Not Started |
| 2026-11-12 | Added per-increment technology tables with selection status and intended use | Documentation only; no dependencies installed or application code changed |
| 2026-11-12 | Implemented and verified Increment 1; recorded model, sampling, and topic choices | [MVP validation](INCREMENT_1_VALIDATION.md); later increments remain Not Started |
| 2026-12-07 | Finalized current MVP: validated saved results and publication timezones; clarified launch instructions | 15 tests, Ruff, real offline replay and dashboard checks; scope remains Increment 1 |
