"""Planner: turns one request into a complete, evidence-backed case plan.

Pipeline per request (deterministic order):
1. Build the temporally filtered evidence package (code/evidence.py).
2. Interpret the question into structured directives (code/reasoning.py).
3. Allocate budget deterministically (code/allocator.py), with special
   economic modes (NV-2 reservation / MC-2 booking / MC-3 fixed options)
   reusing code/economics.py.
4. Assemble output cells: decision metrics, creative recommendations,
   comparisons (analyzed + proposed), evidence refs, rationale.
5. Build the reasoning package (structured engine; optional model polish).

Numbers, eligibility and budgets are always computed here or in the engines
above; the reasoning layer only interprets and narrates. Every case plan
carries its own reasons so the writer never has to recompute anything.
"""

from __future__ import annotations

from decimal import Decimal

from pydantic import BaseModel, Field

from allocator import (
    AllocationDirectives,
    AllocationResult,
    allocate_request,
    resolve_primary_metric,
)
from data_loader import DatasetStore
from economics import D
from evidence import build_case_evidence
from reasoning import (
    QuestionInterpretation,
    ReasoningPackage,
    StructuredReasoningEngine,
    UsageLog,
    extract_directives,
)
from schemas import CaseEvidence, EvidenceRef, MarketingRequest, ScopeAdAggregate


class CasePlan(BaseModel):
    """Everything the writer needs for one output row."""

    request: MarketingRequest
    interpretation: QuestionInterpretation
    allocation: AllocationResult
    decision_metrics: list[dict] = Field(default_factory=list)
    creative_recommendations: list[dict] = Field(default_factory=list)
    comparisons: list[dict] = Field(default_factory=list)
    evidence_refs: list[EvidenceRef] = Field(default_factory=list)
    reasoning: ReasoningPackage


def _fmt_pct(value: Decimal | None) -> str:
    return "unavailable" if value is None else f"{value.normalize():f}%"


def _allocation_summary(res: AllocationResult, request: MarketingRequest) -> str:
    if not res.items:
        return (f"No ad placement is funded; ${res.unallocated_budget_usd} of the "
                f"${res.budget_usd} budget stays unallocated.")
    parts = []
    for i in res.items:
        pv = "unavailable" if i.primary_value is None else f"{i.primary_value}"
        sec = (
            f"secondary {_fmt_pct(D(i.secondary_value))} {i.secondary_operator} "
            f"{i.secondary_limit_pct}% (meets={i.secondary_meets_limit})"
        )
        parts.append(
            f"{i.ad_variant_id} in {i.scope_id} at ${i.allocation_usd} "
            f"({i.primary_name} {pv}, {i.primary_status}; {sec})"
        )
    tail = (
        f" ${res.unallocated_budget_usd} stays unallocated."
        if res.unallocated_budget_usd > 0 else " The budget is fully allocated."
    )
    return "Fund " + ", ".join(parts) + "." + tail


def _decision_metrics(ev: CaseEvidence, request: MarketingRequest, interp: QuestionInterpretation) -> list[dict]:
    """Per-(ad, scope) metrics for every evaluated pair, funded or not."""
    rows: list[dict] = []
    for scope_ev in ev.eligible_scopes:
        for agg in scope_ev.ad_aggregates:
            value, status, unit, _components = resolve_primary_metric(request, agg, interp.directives)
            primary_name = request.objective
            rows.append({
                "ad_variant_id": agg.ad_id,
                "scope": {"scope_id": agg.scope_id},
                "primary": {
                    "name": primary_name,
                    "value": None if value is None else float(value),
                    "unit": "count" if unit == "count" else "USD",
                    "status": status,
                },
                "secondary": {
                    "name": request.secondary_metric,
                    "value": None if agg.secondary_rate_pct is None else float(agg.secondary_rate_pct),
                    "unit": "percent",
                    "status": agg.secondary_status,
                    "operator": request.secondary_operator,
                    "limit": float(request.secondary_limit_pct),
                    "meets_limit": agg.secondary_meets_limit,
                },
            })
    return rows


def _creative_recommendations(ev: CaseEvidence) -> list[dict]:
    """Deterministic creative suggestions from video drop-off evidence.

    Suggests keeping or reordering the strongest retained segment; never
    fabricates timestamps — only real segment windows are cited.
    """
    recs: list[dict] = []
    for scope_ev in ev.eligible_scopes:
        for agg in scope_ev.ad_aggregates:
            segments = [s for d in agg.deliveries for s in d.video_segments]
            if not segments:
                continue
            best = max(segments, key=lambda s: (s.playbacks_at_start - s.playbacks_at_end))
            worst = min(segments, key=lambda s: (s.playbacks_at_start - s.playbacks_at_end))
            start_s = best.segment_start_ms / 1000
            end_s = best.segment_end_ms / 1000
            recs.append({
                "ad_variant_id": agg.ad_id,
                "element": "video opening",
                "reference": f"{int(start_s // 60):02d}:{int(start_s % 60):02d}\u2013{int(end_s // 60):02d}:{int(end_s % 60):02d}",
                "proposed_change": (
                    f"Open with the {best.segment_report_id} window; move the "
                    f"{worst.segment_report_id} window later in the cut."
                ),
                "reason": (
                    f"Segment {best.segment_report_id} retained "
                    f"{best.playbacks_at_start - best.playbacks_at_end} viewers relative to start; "
                    f"{worst.segment_report_id} lost {worst.playbacks_at_start - worst.playbacks_at_end}."
                ),
                "source_id": best.segment_report_id,
            })
    return recs


def _comparisons(ev: CaseEvidence, request: MarketingRequest) -> list[dict]:
    """Analyzed completed A/B tests plus a proposed comparison when asked."""
    rows: list[dict] = []
    for test in ev.ab_tests:
        arms = [a.arm_id for a in test.arms]
        varied = sorted({a.changed_element for a in test.arms if a.changed_element})
        rows.append({
            "status": "analyzed",
            "comparison_id": test.comparison_id,
            "arms": arms,
            "varied": varied,
            "held_fixed": ["copy", "CTA", "offer", "audience", "placement", "spend"],
            "finding": (
                f"Comparison {test.comparison_id} (reported {test.reported_on}) covers arms "
                f"{', '.join(arms)}; see decision metrics for each arm's confirmed rates."
            ),
        })
    ql = request.question.lower()
    if "proposed" in ql or "test" in ql:
        rule = (
            f"Switch if the edit lowers {request.objective.replace('_', ' ')} and "
            f"{request.secondary_metric.replace('_', ' ')} stays {request.secondary_operator} "
            f"{request.secondary_limit_pct}% after both arms settle."
        )
        rows.append({
            "status": "proposed",
            "comparison_id": None,
            "arms": ["current creative", "proposed edit"],
            "varied": ["creative element named in the question"],
            "held_fixed": ["audience", "copy", "CTA", "offer", "placement"],
            "decision_rule": rule,
        })
    return rows


def _evidence_refs(ev: CaseEvidence, res: AllocationResult) -> list[EvidenceRef]:
    """Citations: case + all temporally valid sources the decision used.

    Deduplicated by source_id, preserving first occurrence order.
    """
    refs: list[EvidenceRef] = []
    seen: set[str] = set()

    def _add(ref: EvidenceRef) -> None:
        if ref.source_id not in seen:
            refs.append(ref)
            seen.add(ref.source_id)

    req = ev.request
    _add(EvidenceRef(
        source_id=req.case_id,
        detail=(f"${req.budget_usd} budget, {req.secondary_limit_pct}% maximum "
                f"{req.secondary_metric.replace('_', ' ')}"),
    ))
    for ref in ev.evidence_refs:
        _add(ref)
    for item in res.items:
        for sid in item.evidence_refs:
            _add(EvidenceRef(source_id=sid, detail=f"supports {item.ad_variant_id} in {item.scope_id}"))
    return refs


def plan_case(
    store: DatasetStore,
    request: MarketingRequest,
    engine: StructuredReasoningEngine | None = None,
) -> CasePlan:
    """Build one complete case plan (see module docstring for the order)."""
    engine = engine or StructuredReasoningEngine()
    ev0 = build_case_evidence(store, request)
    interpretation = extract_directives(request, store, ev0)
    res, ev = allocate_request(store, request, interpretation.directives)
    summary = _allocation_summary(res, request)
    reasoning = engine.build(request, ev, interpretation, summary)
    return CasePlan(
        request=request,
        interpretation=interpretation,
        allocation=res,
        decision_metrics=_decision_metrics(ev, request, interpretation),
        creative_recommendations=_creative_recommendations(ev),
        comparisons=_comparisons(ev, request),
        evidence_refs=_evidence_refs(ev, res),
        reasoning=reasoning,
    )


def plan_all(
    store: DatasetStore,
    requests: list[MarketingRequest],
    usage: UsageLog | None = None,
) -> list[CasePlan]:
    """Plan every request with one reasoning engine (model with fallback)."""
    usage = usage or UsageLog()
    try:
        from reasoning import ModelReasoningEngine

        engine: StructuredReasoningEngine = ModelReasoningEngine(usage=usage)
    except Exception as exc:  # ReasoningUnavailable or config absence
        engine = StructuredReasoningEngine()
        usage.fallback_used = True
        usage.notes.append(f"model engine unavailable, structured fallback used: {exc}")
    return [plan_case(store, r, engine) for r in requests]
