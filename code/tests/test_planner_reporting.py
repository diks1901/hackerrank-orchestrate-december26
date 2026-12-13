"""Targeted tests for the creative-retention and A/B comparison reporting fixes.

Fixtures are synthetic (no case-id rules in production code; the one
real-data smoke uses a sample case as a read-only fixture, per the test
fixture convention).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from data_loader import DatasetStore
from planner import (
    _analyzed_comparison_record,
    _held_fixed_phrases,
    _recommend_from_segments,
    _segment_retention_pct,
    plan_case,
)
from schemas import (
    ABTestArmEvidence,
    ABTestComparison,
    MarketingRequest,
    VideoSegmentMetric,
)


def _seg(report_id: str, start: int, end: int, s0: int = 0, s1: int = 1000) -> VideoSegmentMetric:
    return VideoSegmentMetric(
        segment_report_id=report_id,
        delivery_id="delivery_t",
        segment_start_ms=s0,
        segment_end_ms=s1,
        playbacks_at_start=start,
        playbacks_at_end=end,
        reported_on="2026-06-01",
    )


def _request() -> MarketingRequest:
    return MarketingRequest(
        case_id="case_t",
        campaign_id="campaign_t",
        question="",
        as_of="2026-06-01",
        decision_deadline="2026-06-08",
        budget_usd=100.0,
        objective="cost_per_outcome",
        success_event="order",
        secondary_metric="uninstall_rate",
        secondary_operator="<=",
        secondary_limit_pct=10.0,
    )


def _arm(arm_id: str, *, method: str, changed: str, held: str, **overrides) -> ABTestArmEvidence:
    data = dict(
        arm_id=arm_id,
        delivery_ids=["delivery_t"],
        scope_ids=["scope_t"],
        ad_ids=[f"ad_{arm_id}"],
        assignment_method=method,
        changed_element=changed,
        held_fixed=held,
        reported_on="2026-06-03",
        total_spend_usd=72.0,
        total_qualifying_outcomes=12,
        primary_metric_value=6.0,
        primary_metric_status="confirmed",
        secondary_numerator=3,
        secondary_denominator=25,
        secondary_rate_pct=12.0,
        secondary_status="confirmed",
        secondary_meets_limit=False,
    )
    data.update(overrides)
    return ABTestArmEvidence(**data)


# ---------------------------------------------------------------------------
# 1. Video creative recommendation: retention ratio, not absolute loss
# ---------------------------------------------------------------------------


def test_retention_ratio_not_absolute_loss():
    # seg_strong: 90% retention (small absolute loss). seg_weak: 60% retention
    # (large absolute loss). Old absolute-loss ranking preferred seg_weak.
    segs = [_seg("seg_strong", start=100, end=90), _seg("seg_weak", start=1000, end=600)]
    rec = _recommend_from_segments("ad_t", segs)
    assert rec is not None
    assert rec["source_id"] == "seg_strong"
    assert rec["proposed_change"].index("seg_strong") < rec["proposed_change"].index("seg_weak")
    assert "90.00%" in rec["reason"] and "60.00%" in rec["reason"]
    assert rec["reference"] == "00:00\u201300:01"


def test_zero_start_segments_excluded_and_all_zero_safe():
    zero = _seg("seg_zero", start=0, end=0)
    half = _seg("seg_half", start=100, end=50)
    rec = _recommend_from_segments("ad_t", [zero, half])
    # only the measurable segment is used and cited
    assert rec is not None
    assert "seg_zero" not in json.dumps(rec)
    assert rec["source_id"] == "seg_half"
    # nothing measurable -> no recommendation at all (no invented content)
    assert _recommend_from_segments("ad_t", [zero]) is None
    assert _segment_retention_pct(zero) is None


def test_flat_retention_makes_no_reorder_claim():
    segs = [_seg("seg_a", start=100, end=80), _seg("seg_b", start=500, end=400)]
    rec = _recommend_from_segments("ad_t", segs)
    assert rec is not None
    assert "later in the cut" not in rec["proposed_change"]
    assert "Keep the current cut" in rec["proposed_change"]
    assert "80.00%" in rec["reason"]


def test_rationale_numbers_consistent_with_metric():
    segs = [_seg("seg_strong", start=200, end=140), _seg("seg_weak", start=200, end=60)]
    rec = _recommend_from_segments("ad_t", segs)
    assert rec is not None
    assert "kept 140 of 200 playbacks (70.00% retention)" in rec["reason"]
    assert "60 of 200 (30.00% retention)" in rec["reason"]
    for token in ("seg_strong", "seg_weak"):
        assert token in rec["reason"]


# ---------------------------------------------------------------------------
# 2. A/B comparison reporting: real evidence, arm results, design flags
# ---------------------------------------------------------------------------


def test_held_fixed_comes_from_arm_evidence_not_hardcoded_list():
    held = "Both arms shared budget, audience, and landing page. ran on feed."
    arms = [
        _arm("arm_1", method="assigned at random", changed="The copy changed.", held=held),
        _arm("arm_2", method="assigned at random", changed="The copy changed.", held=held),
    ]
    phrases, parsed = _held_fixed_phrases(arms)
    assert parsed is True
    assert phrases == ["audience", "budget", "landing page"]
    record = _analyzed_comparison_record(
        ABTestComparison(comparison_id="ab-test_t", reported_on="2026-06-03", arms=arms),
        _request(),
    )
    assert record["held_fixed"] == ["audience", "budget", "landing page"]
    # the previous hardcoded list must not reappear
    assert record["held_fixed"] != ["copy", "CTA", "offer", "audience", "placement", "spend"]

    # intersection semantics: only what every arm reports as shared
    arms2 = [
        _arm("arm_1", method="random", changed="The copy changed.",
             held="Both arms shared budget, audience, and landing page."),
        _arm("arm_2", method="random", changed="The copy changed.",
             held="Both arms shared budget and landing page."),
    ]
    phrases2, parsed2 = _held_fixed_phrases(arms2)
    assert parsed2 is True
    assert phrases2 == ["budget", "landing page"]

    # unparseable evidence -> quote the raw arm sentences, never a canned list
    arms3 = [
        _arm("arm_1", method="random", changed="The copy changed.", held="Everything differed per the notes."),
        _arm("arm_2", method="random", changed="The copy changed.", held="Everything differed per the notes."),
    ]
    phrases3, parsed3 = _held_fixed_phrases(arms3)
    assert parsed3 is False
    assert phrases3 == [
        "arm_1: Everything differed per the notes.",
        "arm_2: Everything differed per the notes.",
    ]


def test_multi_variable_comparison_flagged_and_neutral():
    arms = [
        _arm("arm_1", method="assigned at random",
             changed="The headline changed from A to B.",
             held="Both arms shared the budget."),
        _arm("arm_2", method="assigned at random",
             changed="The image changed from X to Y.",
             held="Both arms shared the budget."),
    ]
    record = _analyzed_comparison_record(
        ABTestComparison(comparison_id="ab-test_t", reported_on="2026-06-03", arms=arms),
        _request(),
    )
    finding = record["finding"]
    assert "multiple variables differ" in finding
    assert "cannot be attributed to a single creative element" in finding
    assert "isolates one change" not in finding
    assert record["varied"] == [
        "The headline changed from A to B.",
        "The image changed from X to Y.",
    ]


def test_arm_results_assignment_and_causality_guard():
    arms = [
        _arm("arm_1", method="assigned at random",
             changed="The attachment changed from video to text only.",
             held="Both arms shared the budget."),
        _arm("arm_2", method="Arm B was assigned manually by the account team.",
             changed="The attachment changed from video to text only.",
             held="Both arms shared the budget."),
    ]
    record = _analyzed_comparison_record(
        ABTestComparison(comparison_id="ab-test_t", reported_on="2026-06-03", arms=arms),
        _request(),
    )
    finding = record["finding"]
    # each arm's actual changed element and assignment method are included
    assert "The attachment changed from video to text only." in finding
    assert "Arm B was assigned manually by the account team." in finding
    # primary + secondary results with spend/outcomes and rate counts
    assert "cost per outcome 6.0 (confirmed)" in finding
    assert "spend $72 for 12 qualifying outcomes" in finding
    assert "uninstall rate 12% (3/25, confirmed)" in finding
    assert "missed the secondary limit" in finding
    # not a clean randomized experiment -> association only, still reported
    assert "not a randomized experiment" in finding
    assert "association only" in finding
    assert "isolates one change" not in finding
    assert record["status"] == "analyzed"

    # pending/unavailable results are named, never invented as numbers
    arm_pending = _arm(
        "arm_3", method="assigned at random", changed="The copy changed.",
        held="Both arms shared the budget.",
        primary_metric_value=None, primary_metric_status="pending",
        secondary_numerator=None, secondary_denominator=None,
        secondary_rate_pct=None, secondary_status="unavailable",
        secondary_meets_limit=None,
    )
    pending_finding = _analyzed_comparison_record(
        ABTestComparison(comparison_id="ab-test_p", reported_on="2026-06-03", arms=[arm_pending]),
        _request(),
    )["finding"]
    assert "cost per outcome unavailable (pending)" in pending_finding
    assert "uninstall rate unavailable" in pending_finding
    assert "secondary limit unresolved" in pending_finding


def test_single_variable_randomized_comparison_is_not_flagged():
    arms = [
        _arm("arm_1", method="Arm A drew its control group at random from the pool.",
             changed="The attachment changed from video to text only.",
             held="Both arms shared the budget."),
        _arm("arm_2", method="Arm B received a randomized share of the pool.",
             changed="The attachment changed from video to text only.",
             held="Both arms shared the budget."),
    ]
    record = _analyzed_comparison_record(
        ABTestComparison(comparison_id="ab-test_t", reported_on="2026-06-03", arms=arms),
        _request(),
    )
    finding = record["finding"]
    assert "multiple variables differ" not in finding
    assert "not a randomized experiment" not in finding
    assert "isolates one change (The attachment changed from video to text only.)" in finding


def test_control_treatment_wording_counts_as_one_variable():
    # Contrast wording per arm ("incumbent retains..." vs "caption adds...")
    # describes ONE change from each side — not two changed variables.
    arms = [
        _arm("arm_1", method="assigned at random",
             changed="The incumbent retains the original first sentence.",
             held="Both arms shared the budget."),
        _arm("arm_2", method="assigned at random",
             changed="The caption adds the new hook before the original first sentence.",
             held="Both arms shared the budget."),
    ]
    record = _analyzed_comparison_record(
        ABTestComparison(comparison_id="ab-test_t", reported_on="2026-06-03", arms=arms),
        _request(),
    )
    finding = record["finding"]
    assert "multiple variables differ" not in finding
    assert ("isolates one change (The caption adds the new hook before the original "
            "first sentence.)") in finding


# ---------------------------------------------------------------------------
# 3. Real-data smoke (sample case as read-only fixture)
# ---------------------------------------------------------------------------


def test_real_case_smoke_comparisons_and_creative():
    store = DatasetStore()
    req = next(r for r in store.sample_requests if r.case_id == "case_01")
    plan = plan_case(store, req)

    analyzed = [c for c in plan.comparisons if c["status"] == "analyzed"]
    assert analyzed, "sample case with completed A/B test should keep its comparison"
    for comp in analyzed:
        assert comp["finding"].count("changed element") >= len(comp["arms"])
        for arm_id in comp["arms"]:
            assert arm_id in comp["finding"]
        # held_fixed entries must be derived from recorded arm evidence
        assert comp["held_fixed"], "held_fixed should be derived, not empty"

    for rec in plan.creative_recommendations:
        assert "retention" in rec["reason"]
        assert "%" in rec["reason"]
        assert rec["source_id"].startswith("video-segment") or rec["source_id"]


# ---------------------------------------------------------------------------
# 4. Regression: randomization detection (negation + ambiguity)
# ---------------------------------------------------------------------------


def test_randomization_negation_is_never_randomized():
    for negated in (
        "This arm was not randomized.",
        "Non-randomized assignment was used for the treatment.",
        "Customers were not randomly assigned to the arms.",
    ):
        arms = [
            _arm("arm_1", method="assigned at random",
                 changed="The copy changed.", held="Both arms shared the budget."),
            _arm("arm_2", method=negated,
                 changed="The copy changed.", held="Both arms shared the budget."),
        ]
        record = _analyzed_comparison_record(
            ABTestComparison(comparison_id="ab-test_t", reported_on="2026-06-03", arms=arms),
            _request(),
        )
        finding = record["finding"]
        assert "not a randomized experiment" in finding, negated
        assert "association only" in finding, negated
        assert "isolates one change" not in finding, negated


def test_bare_random_wording_is_not_proof_of_randomization():
    # "random" in a non-assignment context must not be read as randomization.
    arms = [
        _arm("arm_1", method="assigned at random",
             changed="The copy changed.", held="Both arms shared the budget."),
        _arm("arm_2", method="Random audit windows were logged by the tool.",
             changed="The copy changed.", held="Both arms shared the budget."),
    ]
    record = _analyzed_comparison_record(
        ABTestComparison(comparison_id="ab-test_t", reported_on="2026-06-03", arms=arms),
        _request(),
    )
    finding = record["finding"]
    assert "not a randomized experiment" in finding
    assert "association only" in finding
    assert "isolates one change" not in finding


def test_all_positive_random_assignment_still_isolates():
    arms = [
        _arm("arm_1", method="Arm A was randomly assigned from the pool.",
             changed="The copy changed.", held="Both arms shared the budget."),
        _arm("arm_2", method="Arm B received a randomized share of the pool.",
             changed="The copy changed.", held="Both arms shared the budget."),
    ]
    record = _analyzed_comparison_record(
        ABTestComparison(comparison_id="ab-test_t", reported_on="2026-06-03", arms=arms),
        _request(),
    )
    assert "isolates one change (The copy changed.)" in record["finding"]
    assert "not a randomized experiment" not in record["finding"]


# ---------------------------------------------------------------------------
# 5. Regression: held-fixed fallback preserves ALL arms
# ---------------------------------------------------------------------------


def test_held_fixed_fallback_preserves_parseable_arms_too():
    arms = [
        _arm("arm_1", method="assigned at random", changed="The copy changed.",
             held="Both arms shared the budget."),
        _arm("arm_2", method="assigned at random", changed="The copy changed.",
             held="Everything differed per the notes."),
    ]
    phrases, parsed = _held_fixed_phrases(arms)
    assert parsed is False
    assert phrases == [
        "arm_1: Both arms shared the budget.",
        "arm_2: Everything differed per the notes.",
    ]


# ---------------------------------------------------------------------------
# 6. Regression: multi-delivery arm metadata consistency
# ---------------------------------------------------------------------------


def _row(arm_id: str, delivery_id: str, *, method: str, changed: str, held: str):
    from schemas import ABTestRow

    return ABTestRow(
        comparison_id="ab-test_t", arm_id=arm_id, delivery_id=delivery_id,
        assignment_method=method, changed_element=changed, held_fixed=held,
        reported_on="2026-06-01",
    )


def test_multi_delivery_inconsistent_assignment_flagged_not_isolated():
    rows = [
        _row("arm_1", "d1", method="assigned at random",
             changed="The copy changed.", held="Both arms shared the budget."),
        _row("arm_1", "d2", method="assigned by the account team",
             changed="The copy changed.", held="Both arms shared the budget."),
        _row("arm_2", "d3", method="assigned at random",
             changed="The copy changed.", held="Both arms shared the budget."),
    ]
    arms = [
        _arm("arm_1", method="assigned at random",
             changed="The copy changed.", held="Both arms shared the budget."),
        _arm("arm_2", method="assigned at random",
             changed="The copy changed.", held="Both arms shared the budget."),
    ]
    record = _analyzed_comparison_record(
        ABTestComparison(comparison_id="ab-test_t", reported_on="2026-06-03", arms=arms),
        _request(),
        raw_rows=rows,
    )
    finding = record["finding"]
    assert "inconsistent across deliveries (arm_1 assignment_method)" in finding
    assert "no consistency is claimed" in finding
    assert "not a randomized experiment" in finding
    assert "isolates one change" not in finding
    # both wordings are reported, none silently dropped
    assert "assigned at random" in finding and "assigned by the account team" in finding


def test_multi_delivery_inconsistent_changed_and_held_reported():
    rows = [
        _row("arm_1", "d1", method="assigned at random",
             changed="The copy changed.", held="Both arms shared the budget."),
        _row("arm_1", "d2", method="assigned at random",
             changed="The image changed.", held="Nothing alike per the notes."),
        _row("arm_2", "d3", method="assigned at random",
             changed="The copy changed.", held="Both arms shared the budget."),
    ]
    arms = [
        _arm("arm_1", method="assigned at random",
             changed="The copy changed.", held="Both arms shared the budget."),
        _arm("arm_2", method="assigned at random",
             changed="The copy changed.", held="Both arms shared the budget."),
    ]
    record = _analyzed_comparison_record(
        ABTestComparison(comparison_id="ab-test_t", reported_on="2026-06-03", arms=arms),
        _request(),
        raw_rows=rows,
    )
    finding = record["finding"]
    assert "inconsistent across deliveries (arm_1 changed_element; arm_1 held_fixed)" in finding
    assert "no consistency is claimed" in finding
    assert "isolates one change" not in finding
    # every distinct held-fixed wording is preserved verbatim
    assert record["held_fixed"] == [
        "arm_1: Both arms shared the budget.",
        "arm_1: Nothing alike per the notes.",
        "arm_2: Both arms shared the budget.",
    ]
    assert "Held-fixed wording quoted verbatim from the arm evidence." in finding


def test_multi_delivery_consistent_rows_not_flagged():
    rows = [
        _row("arm_1", "d1", method="assigned at random",
             changed="The copy changed.", held="Both arms shared the budget."),
        _row("arm_1", "d2", method="assigned at random",
             changed="The copy changed.", held="Both arms shared the budget."),
        _row("arm_2", "d3", method="assigned at random",
             changed="The copy changed.", held="Both arms shared the budget."),
    ]
    arms = [
        _arm("arm_1", method="assigned at random",
             changed="The copy changed.", held="Both arms shared the budget."),
        _arm("arm_2", method="assigned at random",
             changed="The copy changed.", held="Both arms shared the budget."),
    ]
    record = _analyzed_comparison_record(
        ABTestComparison(comparison_id="ab-test_t", reported_on="2026-06-03", arms=arms),
        _request(),
        raw_rows=rows,
    )
    finding = record["finding"]
    assert "inconsistent across deliveries" not in finding
    assert "isolates one change (The copy changed.)" in finding
    assert record["held_fixed"] == ["the budget"]


# ---------------------------------------------------------------------------
# 7. Regression: temporal cutoff for reporting metadata rows
# ---------------------------------------------------------------------------


def test_post_as_of_or_invalid_rows_cannot_change_comparison_output():
    from schemas import ABTestRow, DeliveryRecord

    store = DatasetStore()
    req = next(r for r in store.sample_requests if r.case_id == "case_01")
    comp_id = "ab-test_01"
    clean_rows = [
        c for c in plan_case(store, req).comparisons
        if c.get("comparison_id") == comp_id
    ]
    assert clean_rows, "fixture case must contain the comparison"

    def _inject_and_plan(row, delivery=None):
        if delivery is not None:
            store.deliveries_by_id[delivery.delivery_id] = delivery
        store.ab_tests_by_comparison[comp_id].append(row)
        try:
            plan = plan_case(store, req)
            return [c for c in plan.comparisons if c.get("comparison_id") == comp_id]
        finally:
            store.ab_tests_by_comparison[comp_id].remove(row)
            if delivery is not None:
                store.deliveries_by_id.pop(delivery.delivery_id, None)

    conflict = dict(
        comparison_id=comp_id,
        arm_id="arm_01",
        assignment_method="Non-randomized assignment was used.",
        changed_element="The headline changed from A to B.",
        held_fixed="Nothing alike per the notes.",
    )
    # 1) post-as_of row with conflicting assignment/creative metadata
    future_row = ABTestRow(delivery_id="delivery_01", reported_on="2099-01-01", **conflict)
    assert _inject_and_plan(future_row) == clean_rows

    # 2) row whose referenced delivery does not exist
    ghost_row = ABTestRow(delivery_id="delivery_ghost", reported_on=req.as_of, **conflict)
    assert _inject_and_plan(ghost_row) == clean_rows

    # 3) row whose referenced delivery is dated after as_of
    future_delivery = DeliveryRecord(
        delivery_id="delivery_future_x", scope_id="scope_110",
        delivery_date="2099-01-01", impressions=1, clicks=0,
        spend_usd=1.0, ad_id="ad_13",
    )
    late_row = ABTestRow(delivery_id="delivery_future_x", reported_on=req.as_of, **conflict)
    assert _inject_and_plan(late_row, future_delivery) == clean_rows


# ---------------------------------------------------------------------------
# 8. Regression: inconsistent held-fixed suppresses isolation/causal claims
# ---------------------------------------------------------------------------


def test_inconsistent_held_fixed_suppresses_isolation_claim():
    # Randomized assignment consistently recorded; same changed element across
    # deliveries; DIFFERENT held_fixed wording across deliveries.
    rows = [
        _row("arm_1", "d1", method="assigned at random",
             changed="The copy changed.", held="Both arms shared the budget."),
        _row("arm_1", "d2", method="assigned at random",
             changed="The copy changed.", held="Nothing alike per the notes."),
        _row("arm_2", "d3", method="assigned at random",
             changed="The copy changed.", held="Both arms shared the budget."),
    ]
    arms = [
        _arm("arm_1", method="assigned at random",
             changed="The copy changed.", held="Both arms shared the budget."),
        _arm("arm_2", method="assigned at random",
             changed="The copy changed.", held="Both arms shared the budget."),
    ]
    record = _analyzed_comparison_record(
        ABTestComparison(comparison_id="ab-test_t", reported_on="2026-06-03", arms=arms),
        _request(),
        raw_rows=rows,
    )
    finding = record["finding"]
    assert "inconsistent across deliveries (arm_1 held_fixed)" in finding
    assert "no consistency is claimed" in finding
    assert "no single-element attribution is made" in finding
    assert "isolates one change" not in finding
    assert "under random assignment" not in finding
