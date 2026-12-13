"""Writer: serializes case plans to output.csv exactly as the schema requires.

- UTF-8, LF line endings, one record per request, compact single-line JSON.
- Exact official header; JSON cells validated against dataset/output_json.md
  field names (allocations/ad_variant_id+scope.scope_id+allocation_usd,
  decision_metrics/primary+secondary, creative_recommendations/element+
  proposed_change+reason, comparisons/decision_rule, evidence_refs/source_id+
  detail). Output is generated programmatically — never hand-edited.
"""

from __future__ import annotations

import csv
import json
from decimal import Decimal
from pathlib import Path

from planner import CasePlan

OUTPUT_HEADER = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def _jsonable(value):
    """Recursively convert Decimals to JSON numbers (ints stay ints)."""
    if isinstance(value, Decimal):
        if value == value.to_integral_value():
            return int(value)
        return float(value)
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _cell(value) -> str:
    return json.dumps(_jsonable(value), ensure_ascii=False, separators=(",", ":"))


def _money(value: Decimal) -> str:
    """unallocated_budget_usd plain decimal string (no currency symbol)."""
    return format(value.normalize(), "f")


def plan_to_row(plan: CasePlan) -> dict[str, str]:
    """Serialize one case plan to an output.csv row dict."""
    res = plan.allocation
    allocations = [
        {
            "ad_variant_id": i.ad_variant_id,
            "scope": {"scope_id": i.scope_id},
            "allocation_usd": i.allocation_usd,
        }
        for i in res.items
    ]
    return {
        "case_id": res.case_id,
        "allocations_json": _cell(allocations),
        "unallocated_budget_usd": _money(res.unallocated_budget_usd),
        "decision_metrics_json": _cell(plan.decision_metrics),
        "creative_recommendations_json": _cell(plan.creative_recommendations),
        "comparisons_json": _cell(plan.comparisons),
        "evidence_refs_json": _cell([r.model_dump() for r in plan.evidence_refs]),
        "rationale": plan.reasoning.rationale,
    }


def write_output_csv(path: Path, plans: list[CasePlan]) -> None:
    """Write the complete output.csv (UTF-8, LF, exact header)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=OUTPUT_HEADER, lineterminator="\n")
        writer.writeheader()
        for plan in plans:
            writer.writerow(plan_to_row(plan))


def write_reasoning_files(reasoning_dir: Path, plans: list[CasePlan]) -> None:
    """Write per-case structured reasoning packages (audit trail)."""
    reasoning_dir.mkdir(parents=True, exist_ok=True)
    for plan in plans:
        payload = {
            "case_id": plan.request.case_id,
            "question": plan.request.question,
            "question_directives": plan.interpretation.model_dump(mode="json"),
            "allocation": plan.allocation.model_dump(mode="json"),
            "brief_summary": plan.reasoning.brief_summary,
            "evidence_summary": plan.reasoning.evidence_summary,
            "rationale": plan.reasoning.rationale,
            "reasoning_engine": plan.reasoning.engine,
        }
        with open(reasoning_dir / f"{plan.request.case_id}.json", "w", encoding="utf-8") as fh:
            json.dump(_jsonable(payload), fh, ensure_ascii=False, indent=1)
