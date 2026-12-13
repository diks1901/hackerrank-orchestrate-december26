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

import re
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


def _segment_retention_pct(seg) -> Decimal | None:
    """Retention of one video segment as a percent: end / start * 100.

    Returns None when playbacks_at_start is zero: a zero denominator yields
    no rate (never divide by zero); such segments are not ranked.
    """
    if seg.playbacks_at_start <= 0:
        return None
    return (
        Decimal(seg.playbacks_at_end) * 100 / Decimal(seg.playbacks_at_start)
    ).quantize(Decimal("0.01"))


def _segment_window(seg) -> str:
    start_s = seg.segment_start_ms / 1000
    end_s = seg.segment_end_ms / 1000
    return (
        f"{int(start_s // 60):02d}:{int(start_s % 60):02d}\u2013"
        f"{int(end_s // 60):02d}:{int(end_s % 60):02d}"
    )


def _recommend_from_segments(ad_id: str, segments: list) -> dict | None:
    """One creative recommendation from measured segment retention.

    Strongest/weakest windows are chosen by the retention ratio
    (playbacks_at_end / playbacks_at_start): highest ratio = stronger, lowest
    ratio = weaker — never by absolute viewer loss. The rationale quotes the
    same metric with the exact counts (kept X of Y playbacks, Z% retention),
    so the numbers and the metric stay consistent. Segments with zero starts
    are excluded; when retention is flat or nothing is measurable the
    recommendation keeps the current cut instead of claiming a reorder.
    Only real segment ids and windows are cited; no video events are invented.
    """
    measured = [(s, _segment_retention_pct(s)) for s in segments]
    measured = [(s, p) for s, p in measured if p is not None]
    if not measured:
        return None
    best, best_pct = min(measured, key=lambda t: (-t[1], t[0].segment_report_id))
    worst, worst_pct = min(measured, key=lambda t: (t[1], t[0].segment_report_id))

    if best_pct == worst_pct:
        if len(measured) == 1:
            return {
                "ad_variant_id": ad_id,
                "element": "video opening",
                "reference": _segment_window(best),
                "proposed_change": (
                    f"Keep the {best.segment_report_id} window as is; it is the only "
                    f"window with measurable retention."
                ),
                "reason": (
                    f"Segment {best.segment_report_id} kept {best.playbacks_at_end} of "
                    f"{best.playbacks_at_start} playbacks ({best_pct}% retention); "
                    f"no other window has playbacks at start above zero."
                ),
                "source_id": best.segment_report_id,
            }
        return {
            "ad_variant_id": ad_id,
            "element": "video opening",
            "reference": _segment_window(best),
            "proposed_change": (
                f"Keep the current cut: measured retention is flat at {best_pct}% "
                f"across the measured windows."
            ),
            "reason": (
                f"Segment {best.segment_report_id} kept {best.playbacks_at_end} of "
                f"{best.playbacks_at_start} playbacks ({best_pct}% retention); all "
                f"{len(measured)} measured windows show the same retention ratio."
            ),
            "source_id": best.segment_report_id,
        }
    return {
        "ad_variant_id": ad_id,
        "element": "video opening",
        "reference": _segment_window(best),
        "proposed_change": (
            f"Open with the {best.segment_report_id} window ({_segment_window(best)}); "
            f"move the {worst.segment_report_id} window ({_segment_window(worst)}) "
            f"later in the cut."
        ),
        "reason": (
            f"Segment {best.segment_report_id} kept {best.playbacks_at_end} of "
            f"{best.playbacks_at_start} playbacks ({best_pct}% retention) versus "
            f"{worst.segment_report_id} at {worst.playbacks_at_end} of "
            f"{worst.playbacks_at_start} ({worst_pct}% retention)."
        ),
        "source_id": best.segment_report_id,
    }


def _creative_recommendations(ev: CaseEvidence) -> list[dict]:
    """Deterministic creative suggestions from video retention evidence.

    Uses each segment's retention ratio (see _recommend_from_segments); never
    fabricates timestamps or events — only real segment windows are cited.
    """
    recs: list[dict] = []
    for scope_ev in ev.eligible_scopes:
        for agg in scope_ev.ad_aggregates:
            segments = [s for d in agg.deliveries for s in d.video_segments]
            rec = _recommend_from_segments(agg.ad_id, segments)
            if rec is not None:
                recs.append(rec)
    return recs


_CHANGED_CLAUSE_RE = re.compile(r"\bchanged\b|\bdiffers?\b|\bdifference\b", re.IGNORECASE)
_ACTION_PHRASE_RE = re.compile(
    r"\b(?:changed|adds?|removes?|replaces?|switch(?:es|ed)?|drops?)\b", re.IGNORECASE)
# Randomization detection: a bare occurrence of "random" is not proof of a
# randomized assignment. Positive evidence requires assignment-style wording
# ("at random", "randomly assigned", "randomized share/assignment", ...);
# explicit negation ("not randomized", "non-randomized", "not randomly
# assigned") overrides positive matches; anything else is ambiguous and must
# use association-only wording.
_RANDOM_POS_RE = re.compile(
    r"\bat random\b"
    r"|\brandomly\s+(?:assigned|allocated|drawn|distributed|split|selected)"
    r"|\brandomi[sz](?:ed|ation)?\b"
    r"|\brandom\s+(?:share|group|assignment|allocation|split|design|experiment|trial)\b",
    re.IGNORECASE)
_RANDOM_NEG_RE = re.compile(
    r"\b(?:not|no|never|without)\b[^.;]{0,40}\brandom\w*"
    r"|\bnon[-\s]random\w*"
    r"|\b(?:isn|wasn|aren|weren)'?t\s+random\w*",
    re.IGNORECASE)
_HELD_CLAUSE_RE = re.compile(
    r"\b(?:shared|held fixed|kept (?:constant|the same)|identical)\b", re.IGNORECASE)



def _clauses(text: str) -> list[str]:
    return [c.strip() for c in re.split(r"(?<=[.;])\s+", (text or "").strip()) if c.strip()]


def _assignment_randomness(text: str) -> str:
    """Classify one assignment-method statement.

    Returns "randomized" only for positive assignment-style randomization
    wording, "negated" for explicit non-randomization, and "ambiguous"
    otherwise (including bare "random" in unrelated contexts). Ambiguous and
    negated both forbid causal language downstream.
    """
    t = text or ""
    if _RANDOM_NEG_RE.search(t):
        return "negated"
    if _RANDOM_POS_RE.search(t):
        return "randomized"
    return "ambiguous"


def _changed_element_phrases(arm_texts: list[str]) -> list[str]:
    """Distinct changed-element phrases actually recorded on the arms.

    Keeps the recorded clause(s) that state what changed (e.g. "The attachment
    changed from video to text only."), never a paraphrase. Falls back to the
    full recorded text when no clause matches.
    """
    out: list[str] = []
    for text in arm_texts:
        hits = [c for c in _clauses(text) if _CHANGED_CLAUSE_RE.search(c)]
        if not hits and (text or "").strip():
            hits = [text.strip()]
        for h in hits:
            if h not in out:
                out.append(h)
    return out


def _raw_held_entries(arms: list, rows_by_arm: dict[str, list] | None = None) -> list[str]:
    """Raw held-fixed wording for EVERY arm, nothing silently dropped.

    When per-delivery rows are available and an arm's wording differs across
    its deliveries, every distinct wording is quoted. Otherwise the arm's
    recorded wording is quoted verbatim.
    """
    entries: list[str] = []
    for arm in arms:
        texts: list[str] = []
        for r in (rows_by_arm or {}).get(arm.arm_id, []):
            t = (getattr(r, "held_fixed", "") or "").strip()
            if t and t not in texts:
                texts.append(t)
        if not texts:
            t = (arm.held_fixed or "").strip()
            if t:
                texts.append(t)
        for t in texts:
            entries.append(f"{arm.arm_id}: {t}")
    return entries


def _held_fixed_phrases(
    arms: list,
    rows_by_arm: dict[str, list] | None = None,
    force_raw: bool = False,
) -> tuple[list[str], bool]:
    """What every arm actually held fixed, from the arm-level evidence.

    Parses each arm's recorded held_fixed sentence(s) ("Both arms shared X, Y,
    and Z.") into tokens and intersects them across arms — the comparison
    records what stays the same. Returns (phrases, parsed): when ANY arm's
    wording cannot be parsed (or raw is forced), the raw wording of ALL arms
    is preserved verbatim — a parseable arm is never silently dropped.
    Never a hardcoded/canned list.
    """
    if force_raw:
        return _raw_held_entries(arms, rows_by_arm), False
    per_arm: list[set[str]] = []
    original: dict[str, str] = {}
    for arm in arms:
        tokens: set[str] = set()
        for clause in _clauses(arm.held_fixed):
            if not _HELD_CLAUSE_RE.search(clause):
                continue
            m = re.search(
                r"(?:shared|held fixed|kept (?:constant|the same)|identical)\s+(.+?)[.;]?$",
                clause, re.IGNORECASE)
            if not m:
                continue
            for piece in re.split(r",\s*|\s+and\s+", m.group(1)):
                piece = piece.strip(" .;")
                if piece.lower().startswith("and "):
                    piece = piece[4:].strip()
                if piece.lower().endswith(" and"):
                    piece = piece[:-4].strip()
                if piece:
                    tokens.add(piece.lower())
                    original.setdefault(piece.lower(), piece)
        if tokens:
            per_arm.append(tokens)
    if per_arm and len(per_arm) == len(arms):
        common = sorted(set.intersection(*per_arm))
        return [original[t] for t in common], True
    return _raw_held_entries(arms, rows_by_arm), False


def _arm_result_sentence(arm, request: MarketingRequest) -> str:
    """One arm's primary and secondary results, straight from arm evidence.

    Includes spend and qualifying outcomes (needed to check cost per outcome)
    and the counts behind the secondary rate; pending/unavailable results are
    named as such and never presented as numbers.
    """
    obj = request.objective.replace("_", " ")
    sec = request.secondary_metric.replace("_", " ")
    prim = "unavailable" if arm.primary_metric_value is None else f"{arm.primary_metric_value}"
    spend_out = ""
    if arm.total_qualifying_outcomes is not None:
        spend_out = (
            f", spend ${arm.total_spend_usd:g} for {arm.total_qualifying_outcomes} "
            f"qualifying outcomes"
        )
    if arm.secondary_rate_pct is None or arm.secondary_numerator is None or arm.secondary_denominator is None:
        sec_txt = f"{sec} {arm.secondary_status}"
    else:
        sec_txt = (
            f"{sec} {arm.secondary_rate_pct:g}% "
            f"({arm.secondary_numerator}/{arm.secondary_denominator}, {arm.secondary_status})"
        )
    if arm.secondary_meets_limit is True:
        meets = "met the secondary limit"
    elif arm.secondary_meets_limit is False:
        meets = "missed the secondary limit"
    else:
        meets = "secondary limit unresolved"
    if len(arm.delivery_ids) > 1:
        where = f"deliveries {', '.join(arm.delivery_ids)}"
    elif arm.delivery_ids:
        where = f"delivery {arm.delivery_ids[0]}"
    else:
        where = "delivery unlisted"
    ads = ", ".join(arm.ad_ids) or "ad unlisted"
    return (
        f"{arm.arm_id} ({ads}; {where}): {obj} {prim} ({arm.primary_metric_status})"
        f"{spend_out}; {sec_txt}, {meets}"
    )


def _analyzed_comparison_record(
    test,
    request: MarketingRequest,
    raw_rows: list | None = None,
) -> dict:
    """One analyzed comparison record with evidence-based design flags.

    Every retrieved comparison is reported — including designs that are not
    clean randomized experiments, which are flagged rather than dropped. A
    specific creative element is never claimed to have caused a difference
    unless the comparison isolates exactly that one element under an
    explicitly randomized assignment; otherwise the finding states the
    association only. ``raw_rows`` carries the per-delivery ABTestRow rows for
    the comparison: multi-delivery arms whose changed-element, held-fixed, or
    assignment-method wording differs across deliveries are flagged and no
    consistency is claimed; every distinct wording is reported.
    """
    rows_by_arm: dict[str, list] = {}
    for r in (raw_rows or []):
        rows_by_arm.setdefault(r.arm_id, []).append(r)

    def _field_texts(arm, field: str) -> list[str]:
        texts: list[str] = []
        for r in rows_by_arm.get(arm.arm_id, []):
            t = (getattr(r, field, "") or "").strip()
            if t and t not in texts:
                texts.append(t)
        if not texts:
            t = (getattr(arm, field, "") or "").strip()
            if t:
                texts.append(t)
        return texts

    # Multi-delivery metadata consistency (changed element, held fixed,
    # assignment method): differing wording across an arm's deliveries is
    # flagged; consistency is never claimed when the evidence differs.
    inconsistent: list[str] = []
    for arm in test.arms:
        for field in ("assignment_method", "changed_element", "held_fixed"):
            if len(_field_texts(arm, field)) > 1:
                inconsistent.append(f"{arm.arm_id} {field}")
    assignment_inconsistent = any(x.endswith("assignment_method") for x in inconsistent)
    changed_inconsistent = any(x.endswith("changed_element") for x in inconsistent)
    held_inconsistent = any(x.endswith("held_fixed") for x in inconsistent)

    arm_ids = [a.arm_id for a in test.arms]
    changed_texts = [t for a in test.arms for t in _field_texts(a, "changed_element")]
    varied = _changed_element_phrases(changed_texts)
    held, held_parsed = _held_fixed_phrases(
        test.arms, rows_by_arm, force_raw=held_inconsistent)
    randomized = (
        all(
            all(_assignment_randomness(t) == "randomized" for t in _field_texts(a, "assignment_method"))
            for a in test.arms
        )
        and not assignment_inconsistent
    )
    # Multiple variables differ only when the evidence names more than one
    # change-action phrase (e.g. "the headline changed" AND "the image
    # changed"). Control/treatment contrast wording ("the incumbent retains
    # the original...") describes one change from each side, not a second
    # variable; with no action phrase at all, differing descriptions are
    # still flagged conservatively.
    action_phrases = [p for p in varied if _ACTION_PHRASE_RE.search(p)]
    multi_variable = len(action_phrases) > 1 or (not action_phrases and len(varied) > 1)
    single_change: tuple[str, str] | None = None
    # Causal-attribution guard: ANY inconsistent multi-delivery metadata
    # (assignment_method, changed_element, or held_fixed) suppresses every
    # single-element isolation/causal claim.
    if not inconsistent:
        if len(action_phrases) == 1:
            single_change = ("change", action_phrases[0])
        elif len(varied) == 1:
            single_change = ("difference", varied[0])

    parts = [
        f"Comparison {test.comparison_id} (reported {test.reported_on}) compared "
        f"{', '.join(arm_ids)}."
    ]
    for arm in test.arms:
        changed_txt = " | ".join(_field_texts(arm, "changed_element")) or "not stated"
        method_txt = " | ".join(_field_texts(arm, "assignment_method")) or "not stated"
        parts.append(
            f"{arm.arm_id}: changed element \u2014 {changed_txt} "
            f"Assignment method \u2014 {method_txt} "
            f"Results \u2014 {_arm_result_sentence(arm, request)}."
        )
    if inconsistent:
        parts.append(
            "Design note: arm metadata is inconsistent across deliveries "
            f"({'; '.join(inconsistent)}); no consistency is claimed and no "
            "single-element attribution is made."
        )
    if multi_variable:
        parts.append(
            f"Design note: multiple variables differ ({'; '.join(varied)}), so the arm "
            f"results are associated with those changes and cannot be attributed to a "
            f"single creative element."
        )
    elif not randomized:
        parts.append(
            "Design note: the recorded assignment is not a randomized experiment, so the "
            "arm difference is an association only and is not attributed to the changed "
            "element."
        )
    elif varied and single_change:
        parts.append(
            f"Design note: the comparison isolates one {single_change[0]} "
            f"({single_change[1]}) under random assignment."
        )
    else:
        parts.append(
            "Design note: the recorded evidence does not isolate a single stated change "
            "for attribution."
        )
    if not held_parsed and held:
        parts.append("Held-fixed wording quoted verbatim from the arm evidence.")

    return {
        "status": "analyzed",
        "comparison_id": test.comparison_id,
        "arms": arm_ids,
        "varied": varied,
        "held_fixed": held,
        "finding": " ".join(parts),
    }


def _admissible_ab_rows(store: DatasetStore, request: MarketingRequest, comparison_id: str) -> list:
    """Raw A/B rows admissible for reporting metadata.

    Mirrors the evidence builder's temporal filters (_build_ab_tests_for_case)
    exactly: a row is admissible only when reported_on <= request.as_of AND
    its referenced delivery exists with delivery_date <= request.as_of.
    Future or invalid rows must never affect changed-element, held-fixed,
    assignment-method, or consistency claims.
    """
    rows: list = []
    for row in store.ab_tests_by_comparison.get(comparison_id, []):
        if row.reported_on > request.as_of:
            continue
        delivery = store.deliveries_by_id.get(row.delivery_id)
        if delivery is None or delivery.delivery_date > request.as_of:
            continue
        rows.append(row)
    return rows


def _comparisons(
    ev: CaseEvidence,
    request: MarketingRequest,
    rows_by_test: dict[str, list] | None = None,
) -> list[dict]:
    """Analyzed completed A/B tests plus a proposed comparison when asked.

    Each analyzed record reports every arm's primary and secondary results,
    its actual changed element and assignment method, and the held-fixed
    evidence shared by all arms. Comparisons that are not clean randomized
    experiments are kept and flagged, never discarded or over-claimed.
    ``rows_by_test`` supplies raw per-delivery rows for multi-delivery
    consistency checks.
    """
    rows: list[dict] = []
    for test in ev.ab_tests:
        rows.append(_analyzed_comparison_record(
            test, request, raw_rows=(rows_by_test or {}).get(test.comparison_id)))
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
        comparisons=_comparisons(ev, request, {
            t.comparison_id: _admissible_ab_rows(store, request, t.comparison_id)
            for t in ev.ab_tests
        }),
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
