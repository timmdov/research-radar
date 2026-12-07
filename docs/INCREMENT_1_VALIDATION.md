# Increment 1 verification

Verified **2026-11-12** (Europe/Budapest). Increment 1 is complete against the
roadmap's MVP acceptance criteria. This is not completion of the entire project.

## Observed live demonstration

- Mode: live arXiv, using three category queries sorted by submission date.
- Retrieved candidates: **225**; canonical-ID duplicates: **39**; application-level
  rejected records: **0**; unused unique candidates: **111**.
- Selected: **75 unique papers**, all with titles, abstracts, authors, publication
  timestamps, categories, and canonical source URLs.
- Category membership: **cs.AI 39**, **cs.LG 36**, **cs.CL 31**. These overlap;
  cross-listed papers count once in the total of 75.
- Observed publication range: **2026-11-10 12:50:33–18:59:54 UTC**.
- Embeddings: **75 × 384**, all finite, using the revision-pinned
  `sentence-transformers/all-MiniLM-L6-v2` on CPU.
- BERTopic: **8 non-outlier topics**, with sizes **15, 11, 11, 8, 7, 5, 5, 5**.
- Outliers: **8**. Topic members plus outliers reconcile to **75**.
- Every topic has keywords and representatives whose IDs are members of that
  topic in the actual retrieved sample. Links use the matching canonical arXiv ID.
- Live elapsed time: **78.28 seconds**, including initial model preparation.
- Machine: **macOS 15.7.7, arm64, CPU**; Python **3.11.18**.

Local artifacts (ignored by Git, intentionally not committed):

- Live snapshot: `data/runs/20261112T140123Z-aaaea586/papers.json`
- Live results: `data/runs/20261112T140123Z-aaaea586/results.json`
- Replay results: `data/runs/20261112T140434Z-18933048/results.json`

Each run directory also contains the embedding matrix. Result manifests record
package versions and parameters; paper snapshots retain the full abstracts. The
artifacts are local verification evidence, not guaranteed to exist in another
checkout. Follow the README to generate a new live sample there.

## Replay and dashboard verification

The saved sample was replayed with `HF_HUB_OFFLINE=1`, using cached model weights,
without fetching arXiv. It completed in **11.23 seconds** and reproduced the input
SHA-256, IDs, topic assignments, counts, keywords, and representatives exactly on
this machine. This observation is not a guarantee across different hardware or
library versions.

Streamlit `AppTest` loaded the real saved results and verified displayed metrics
**75 / 8 / 8**, representative source links, and the 15-paper list for topic 0.
Switching topics was exercised while the pipeline was patched to fail if called;
no refetching or modeling occurred. The server was also launched on localhost,
returned **HTTP 200 / ok** at `/_stcore/health`, and was stopped afterward.
These are programmatic UI checks, not a claim of manual browser usability testing.

## Automated checks

- **13 pytest tests passed.** Routine tests use explicitly synthetic fixtures and
  mocks; they do not pretend to be live-data or real-model runs.
- Covered normalization, canonical IDs, deduplication, missing abstract rejection,
  sample bounds, empty input, API failures, transport timeouts, model-loading
  failures, preserved snapshots after modeling failure, replay settings and counts,
  duplicate snapshot rejection, dashboard error states, all-outlier display, and
  absence of implicit reruns.
- `ruff check .` passed.
- `ruff format --check .` passed for all 24 Python files.
- The installed `research_radar` package imports from this repository.
- Git ignore checks confirmed local samples, results, model cache, and `.env`
  are excluded. No commit was created.

## Acceptance-criterion evidence map

| MVP criterion | Observed evidence |
| --- | --- |
| 50–100 unique real papers spanning three categories | 75-paper live snapshot and category counts above |
| Required normalized fields, dates, URLs, rejection accounting | All 75 records inspected programmatically; retrieval report and normalization tests |
| Finite aligned embeddings and complete assignments | Shape 75 × 384, finite values, 75 labels; saved matrices/manifests |
| A non-outlier topic with keywords and actual representative links | Eight topics; representative membership assertions and dashboard link checks |
| Reconciled dashboard totals | Topic sizes + 8 outliers = 75; AppTest metrics and selected-paper list |
| Replay preserves inputs and yields inspectable topics | Offline cached replay; identical input hash and outputs on this machine |
| Smoke test and actionable failure states | 13 passing tests, including retrieval, empty input, model failure, and outlier display |
| Repeatable run procedure with recorded machine/runtime | Live CLI and replay CLI runs; README commands, model pin, run parameters, and timings |

## Reproduce the checks

From the repository root, after installing uv:

```bash
uv sync --locked --extra ml
uv run --locked --extra ml pytest
uv run --locked --extra ml ruff check .
uv run --locked --extra ml ruff format --check .
uv run --locked --extra ml python -m research_radar --sample-size 75
```

Then replay the `papers.json` path printed by that run:

```bash
HF_HUB_OFFLINE=1 uv run --locked --extra ml python -m research_radar --snapshot data/runs/<run-id>/papers.json
uv run --locked --extra ml streamlit run src/research_radar/dashboard/app.py
```

Validation used the temporary uv installation at
`/private/tmp/research-radar-tools/bin/uv` and the generated `.venv/bin/python` and
`.venv/bin/ruff` executables. Install uv on your PATH for the portable commands
above; the existing environment also runs with `.venv/bin/python` and
`.venv/bin/streamlit` directly. No fresh-machine verification is claimed here;
that broader delivery check remains in Increment 6.

## Limitations and implementation references

The sample is recent, small, and selected by category round-robin, not a random or
historically representative corpus. Topic quality has not yet been evaluated.
The embedding model processes up to 256 tokens per abstract; complete source text
is retained for inspection. Topics and keyword labels can be noisy. The prototype
reports outliers rather than forcing a result. Dependencies and model weights
are large first-run downloads despite the small sample. Live API availability can
change; a replay is clearly distinguished from live retrieval.

The arxiv 2.x timeout adapter accesses its internal session because the client has
no public timeout setting. This dependency boundary is isolated and tested.
SQLite, OpenAlex, historical metrics, LLMs, and advanced evaluation remain out of scope.

Implementation follows primary API documentation:
[arxiv Python client](https://lukasschwab.me/arxiv.py/),
[SentenceTransformer](https://sbert.net/docs/package_reference/sentence_transformer/model.html),
and [BERTopic parameter tuning](https://maartengr.github.io/BERTopic/getting_started/parameter%20tuning/parametertuning.html).

## MVP finalization — 2026-12-07

Increment 1 remains the finalized scope; no later increment was implemented.

- Added validation of saved paper assignments, topic counts, and representative
  membership before display. Corrupt saved results show an error instead of
  misleading metrics.
- Reject publication timestamps without a timezone instead of interpreting them
  in the local machine timezone.
- Corrected architecture wording and the roadmap's ML environment commands.
- Added the exact existing-environment launch command and Terminal lifetime
  instructions to the README.
- **15 tests passed**, and Ruff lint/format checks passed.
- Real offline replay completed in **17.63 seconds**: **75 × 384** finite
  embeddings, **8 topics**, **8 outliers**, with identical input hash, assignments,
  keywords, and representative IDs to the original November demo.
- New local result: `data/runs/20261207T175930Z-f9723044/results.json`.
- AppTest loaded these results, checked 75/8/8 metrics and the 15-paper topic-0
  list, and switched topics while pipeline execution was forbidden.
- No new live API fetch was performed in this finalization pass; the successful
  live-fetch evidence above remains dated November 12.
- No dashboard server was started or stopped in this pass. No Git commit was made.
