# Usage report - run that generated `output.csv`

**Run date**: 2026-12-13 (UTC) · **Command**: `cd code && python main.py` ·
**Requests processed**: **500** · **Result**: 500 rows, validation PASS
(31,547 checks, 0 errors).

## Models: configured versus actually invoked

The only configured provider is **Google Gemini** (free-tier endpoint, wired in
`code/config.py` / `code/reasoning.py`). Two models are configured:

| Model | Role in code | Actually invoked in this run |
| --- | --- | --- |
| `gemini-2.5-flash` | `default_model` (optional narrative polish) | **No — zero calls** |
| `gemini-2.5-flash-lite` | `fast_model` (optional narrative polish) | **No — zero calls** |

"Configured" means the names are wired as options in the code; "actually
invoked" is what the generating run truly called. **Actual model invocation in
the generating run: none.** No `GEMINI_API_KEY` was configured and no hosted
model was reachable; the pipeline reported `model_calls=0 fallback_used=True`.
No token usage or model-generated content is invented anywhere in this
submission: every rationale, finding, and recommendation string is
deterministically composed from the evidence.

## Token usage and cost (the 500-request run that generated `output.csv`)

| Resource | Used in this run |
| --- | --- |
| Requests processed | 500 |
| Actual hosted model calls | 0 |
| Actual model invocation | none |
| Input tokens | 0 |
| Output tokens | 0 |
| Total tokens | 0 |
| Average tokens per request | 0 |
| Estimated total cost | $0.00 |
| Estimated cost per request | $0.00 |
| Paid APIs or credits purchased | none |

## What ran instead of a model

The pipeline's numbers, eligibility, caps, budgets, and evidence handling are
fully deterministic (`code/evidence.py`, `code/economics.py`,
`code/allocator.py`) — the challenge contract requires this regardless of
model availability. The structured AI reasoning layer
(`code/reasoning.py`) does run for every case in the form of the
`StructuredReasoningEngine`: deterministic question interpretation into
structured directives (with per-directive provenance phrases and
explicit/inferred confidence) and evidence-backed rationale drafting. This
engine performs no model calls and consumes no tokens.

The configured `ModelReasoningEngine` (Google Gemini models above) is wired
for *narrative polish only* and was **not invoked in the generating run**: no
`GEMINI_API_KEY` was configured and outbound network egress is restricted to
package registries in this build sandbox. The engine raises
`ReasoningUnavailable`, the pipeline falls back to the structured engine, and
the run reports `model_calls=0 fallback_used=True` (recorded in run logs and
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
