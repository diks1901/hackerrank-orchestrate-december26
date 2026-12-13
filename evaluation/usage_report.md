# Usage report - run that generated `output.csv`

**Run date**: 2026-12-13 (UTC) · **Command**: `cd code && python main.py` · **Result**: 500 rows, validation PASS (31,547 checks, 0 errors).

## Model calls, tokens, and costs

| Resource | Used in this run |
| --- | --- |
| Hosted model calls | **0** |
| Input tokens | 0 |
| Output tokens | 0 |
| Monetary cost | **$0.00** |
| Paid APIs or credits purchased | none |

## What ran instead of a model

The pipeline's numbers, eligibility, caps, budgets, and evidence handling are
fully deterministic (`code/evidence.py`, `code/economics.py`,
`code/allocator.py`) — the challenge contract requires this regardless of
model availability. The structured AI reasoning layer
(`code/reasoning.py`) does run for every case in the form of the
`StructuredReasoningEngine`: deterministic question interpretation into
structured directives (with per-directive provenance phrases and
explicit/inferred confidence) and evidence-backed rationale drafting.

A free-tier model engine (`ModelReasoningEngine`, Google Gemini free-tier
endpoint per `code/config.py`) is wired for *narrative polish only* and was
**not reachable in the generating environment**: no `GEMINI_API_KEY` was
configured and outbound network egress is restricted to package registries
in this build sandbox. The engine raises `ReasoningUnavailable`, the pipeline
falls back to the structured engine, and the run reports
`model_calls=0 fallback_used=True` (recorded in `output/validation` logs and
`log.txt`). No model output is claimed anywhere in the submission; no
deterministic text is mislabelled as model-written.

## Nondeterminism and reproducibility

- Allocation, metrics, and validation are bit-for-bit deterministic given the
  dataset: all money math uses `Decimal`, all ordering has explicit tie-breaks.
- The only nondeterministic path (model narrative polish) was inactive in the
  submitted run; re-running `cd code && python main.py` reproduces
  `output.csv` exactly without network access or credentials.
- `output.csv` is generated programmatically and was never hand-edited.

## Other services

None. No analytics, no external databases, no Orchestrate MCP upload performed
(upload left to the participant per SUBMISSION.md).
