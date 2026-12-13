# Reasoning-layer prompts

The agent's AI reasoning tier is defined in `code/reasoning.py`. Two layers:

1. **Structured question interpretation** (always active, deterministic).
   The prompt-equivalent is the `extract_directives` rule set: question
   families map to allocation directives (mode: rollout / nv2_reservation /
   mc2_booking / mc3_fixed_options / hold; ordering; gates like "at least N
   confirmed outcomes"; restrictions; signed per-unit terms; per-market caps).
   Every directive records the matched source phrase and an
   explicit/inferred confidence; unparseable instructions are echoed to
   `notes` and the rationale instead of being dropped.

2. **Narrative polish** (optional, free-tier hosted model). The exact prompt
   used by `ModelReasoningEngine._call` is below. It is constrained to
   narrative rewriting; it may not change numbers or ad ids, and all numeric
   claims in the output come from the deterministic engines regardless.

   > Rewrite this evidence-backed marketing allocation rationale as concise
   > prose. Do not change any numbers or ad ids:
   > {structured rationale}

The generating run for `output.csv` used layer 1 only (0 model calls; see
`evaluation/usage_report.md`).
