# Increments 2–6 verification

Verified **2026-12-07** (Europe/Budapest) on **macOS 15.7.7, arm64, CPU**, Python
**3.11.18**, using the existing repository `.venv`. These are observed outcomes on
a small, recent, sampled corpus, not accuracy guarantees. Increment 1's evidence is
in [INCREMENT_1_VALIDATION.md](INCREMENT_1_VALIDATION.md) and remains unchanged.

Local artifacts referenced below are ignored by Git (under `data/`) and are not
guaranteed to exist in another checkout; regenerate them with the documented
commands.

## Automated checks

- **37 pytest tests passed** (`tests/test_mvp.py` 17, `tests/test_pipeline.py` 19,
  `tests/test_smoke.py` 1). All routine tests are offline: arXiv, OpenAlex, and the
  LLM are exercised with mocks/`MockTransport`; no test makes a live paid call.
- `ruff check .` passed; `ruff format --check .` passed for all 29 Python files.
- The integrated dashboard renders all five tabs with no exception via Streamlit
  `AppTest`, including reading persisted data from SQLite in a fresh process.

## Increment 2 — Research Data Pipeline

Live run (polite arXiv pacing, public OpenAlex):

```
python -m research_radar collect --weeks 3 --per-category 8
  → Weeks: 2026-11-23..2026-12-07 | completed 9 windows, resumed 0, errors 0
  → 41 unique papers stored in data/research_radar.sqlite3
python -m research_radar enrich --limit 41
  → Processed 41 | matched 39, unmatched 1, ambiguous 1, error 0
```

- **Verified OpenAlex match:** an independent live lookup of arXiv `1706.03762`
  ("Attention Is All You Need") returned `status=matched`, OpenAlex work
  `W2626778328`, an **integer** citation count, and real affiliations (e.g. Google,
  University of Southern California). All four explicit states (matched / unmatched
  / ambiguous / error) occurred in the 41-paper enrichment run.
- **Idempotent + version-aware writes:** replaying identical input leaves the unique
  count unchanged; a newer submission version replaces an older record and an older
  version never overwrites a newer one (`tests/test_pipeline.py`).
- **Unknown ≠ zero:** a matched work with no citation field keeps `citations=None`;
  an HTTP 500 yields `status=error` with `citations=None` and never raises or drops
  the arXiv paper (tested with `httpx.MockTransport`).
- **Interruption recovery:** a simulated transient failure on one (week, category)
  window is recorded while the other windows complete; a second run resumes,
  skipping finished windows and retrying only the failed one (tested).
- **Restart from SQLite:** a new Python process (Streamlit `AppTest`) populated the
  dashboard's "Papers stored" metric (41) and the records table from SQLite without
  refetching from arXiv.

## Increment 3 — Temporal Trend Analysis

```
python -m research_radar analyze --weeks 3 --per-category 8
  → Analysis 20261207T183243Z-170cf63c: 41 papers, 4 topics across 3 weeks
```

- One shared BERTopic model is fit across all selected weeks, so topic IDs mean the
  same entity every week. Coverage per week: 2026-11-23 observed=True partial=False
  collected=24; 2026-11-30 observed=True partial=False collected=24; 2026-12-07
  observed=True **partial=True collected=0** (the current week had only just begun).
- The two complete weeks produced **1 fading** and **3 emerging** topic
  classifications; the partial current week was labelled **insufficient evidence**
  rather than a decline, demonstrating that a missing/partial window is never read
  as zero publications.
- **Hand-calculated fixtures** confirm the arithmetic: 0.4→0.8 prevalence gives
  +40.0 pp, +100% growth, emerging; 0.6→0.2 gives −40.0 pp, fading; a zero-baseline
  week leaves growth `None` (flagged) with a defined pp change; an unobserved week
  yields `None` prevalence and insufficient evidence.

## Increment 4 — LLM Weekly Research Digest

- **Provider decision:** Gemini via its `generateContent` REST endpoint, called with
  HTTPX (already a core dependency; no SDK added). The model is **configurable**
  because the catalogue changes: `gemini-2.5-flash` returned **HTTP 404** against the
  live API on 2026-12-07, so the default was set to `gemini-3.5-flash`, confirmed
  present in the live `models` list. Override with `LLM_MODEL`.
- **Credential:** read from `.env` via `GEMINI_API_KEY` or the alias `LLM_API_KEY`;
  never printed, committed, or logged.
- **Verified live generation** for week 2026-11-30 (`gemini-3.5-flash`): produced
  grounded prose plus **9 citations, all resolving to stored papers, 0 dropped**. A
  structured JSON response schema (`summary`, `citations`) is used so parsing is
  deterministic; a reasoning-token truncation (`finishReason=MAX_TOKENS`) is caught
  and reported rather than mis-parsed.
- **Grounding guarantees:** numbers shown to the user are rendered from computed
  metrics, not model text; the model is told to emit no numbers and that abstracts
  are untrusted data. Citations are validated against the evidence bundle; invented
  IDs are dropped and flagged (tested with a fabricated-ID mock). Missing credential,
  empty week, rate limit, timeout, and provider error each raise a typed
  `DigestError`, leaving the paper/topic/trend views usable.
- **Provenance:** each digest stores model, prompt version, week, analysis ID,
  evidence paper IDs, and generation time.

## Increment 5 — Evaluation and Experimentation

```
python -m research_radar evaluate
  → report: data/evaluations/evaluation-20261207T183804Z.md
```

On the 41-paper corpus (K = 4 = BERTopic non-outlier topic count):

| Method | Topics | Outlier coverage | Silhouette (cosine) | Runtime (s) |
| --- | --- | --- | --- | --- |
| BERTopic | 4 | 0.902 | 0.091 | (fit time recorded for new analyses) |
| TF-IDF + K-means | 4 | 1.000 | 0.027 | 0.048 |

- Cross-method agreement: Adjusted Rand Index **0.090** over BERTopic non-outliers
  (permutation-invariant, so independent fits are not assumed equivalent).
- Baseline seed stability: ARI **0.310** between seeds 0 and 1.
- `classification_agreement` compares emerging/stable/fading labels across runs by
  (week, topic) within one shared fit; `audit_digest` reports supported vs
  unsupported citations per digest.
- The report records the protocol, configuration, and limitations. This is a
  measured, modest result on a small sampled corpus; a neutral comparison is a valid
  finding and no accuracy target is implied.

## Increment 6 — Final Integration and Delivery

- Five dashboard tabs (MVP demo, Data pipeline, Trends, Weekly digest, Evaluation)
  render with no exception and isolate per-tab failures. Explicit actions gate every
  network/model/LLM operation; Streamlit reruns do not refetch or retrain.
- Documentation (README, `.env.example`, `architecture.md`, this roadmap) reflects
  the implemented state. Secrets, the SQLite database, datasets, caches, and model
  weights remain Git-ignored.

**Open acceptance item:** a from-scratch install into a fresh virtualenv using
`uv sync --locked --extra ml` has **not** been re-verified in this environment
because `uv` is not on PATH here; the pre-existing `.venv` was used for all checks.
This clean-environment verification is the one remaining Increment 6 criterion and
is left explicitly open rather than claimed.

## Reproduce

From the repository root (uv on PATH):

```bash
uv sync --locked --extra ml
uv run --locked --extra ml pytest
uv run --locked --extra ml ruff check .
uv run --locked --extra ml ruff format --check .
uv run --locked --extra ml python -m research_radar collect --weeks 3 --per-category 8
OPENALEX_CONTACT_EMAIL=you@example.edu \
  uv run --locked --extra ml python -m research_radar enrich --limit 41
uv run --locked --extra ml python -m research_radar analyze --weeks 3 --per-category 8
uv run --locked --extra ml python -m research_radar evaluate
uv run --locked --extra ml streamlit run src/research_radar/dashboard/app.py
```

The existing environment on this machine runs the same commands with
`.venv/bin/python` / `.venv/bin/streamlit` / `.venv/bin/ruff` directly. The weekly
digest requires `GEMINI_API_KEY` (or `LLM_API_KEY`) in `.env`.
