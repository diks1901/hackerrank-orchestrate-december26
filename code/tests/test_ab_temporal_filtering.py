"""Synthetic regression tests for A/B arm delivery-date cutoffs in evidence.py.

Every included A/B record must satisfy reported_on <= as_of and every included
arm delivery must satisfy delivery_date <= as_of, on both the in-map path and
the fallback path (deliveries not present in case_delivery_map). Future
deliveries must never contribute spend, outcomes or secondary metrics; a single
invalid delivery must not discard the whole comparison; multi-delivery
randomized arms (the ab-test_412 pattern) must keep pooling valid deliveries.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from evidence import _build_ab_tests_for_case, _build_delivery_evidence
from schemas import (
    ABTestRow,
    AdRecord,
    DeliveryRecord,
    MarketingRequest,
    OutcomeReport,
    SecondaryReport,
)

AS_OF = "2026-06-10"
DEADLINE = "2026-06-20"


def _fake_request(as_of: str = AS_OF) -> MarketingRequest:
    return MarketingRequest(
        case_id="case_fake",
        campaign_id="campaign_fake",
        question="Synthetic A/B temporal filtering fixture.",
        as_of=as_of,
        decision_deadline=DEADLINE,
        budget_usd=500.0,
        objective="cost_per_outcome",
        success_event="purchase",
        secondary_metric="uninstall_rate",
        secondary_operator="<=",
        secondary_limit_pct=10.0,
    )


def _fake_store() -> SimpleNamespace:
    return SimpleNamespace(
        deliveries_by_id={},
        ads_by_id={
            "ad_a": AdRecord(
                ad_id="ad_a", campaign_id="campaign_fake", ad_source="campaign", brand="brand"
            ),
            "ad_b": AdRecord(
                ad_id="ad_b", campaign_id="campaign_fake", ad_source="campaign", brand="brand"
            ),
        },
        outcome_reports_by_delivery={},
        secondary_reports_by_delivery={},
        video_segments_by_delivery={},
        comparisons_by_delivery={},
        ab_tests_by_comparison={},
    )


def _add_delivery(
    store: SimpleNamespace,
    delivery_id: str,
    delivery_date: str,
    ad_id: str = "ad_a",
    scope_id: str = "scope_1",
    spend: float = 100.0,
) -> DeliveryRecord:
    rec = DeliveryRecord(
        delivery_id=delivery_id,
        scope_id=scope_id,
        delivery_date=delivery_date,
        impressions=1000,
        clicks=50,
        spend_usd=spend,
        ad_id=ad_id,
    )
    store.deliveries_by_id[delivery_id] = rec
    return rec


def _add_outcome(
    store: SimpleNamespace,
    delivery_id: str,
    report_id: str,
    count: int | None,
    reported_on: str,
    definition: str | None = None,
) -> None:
    store.outcome_reports_by_delivery.setdefault(delivery_id, []).append(
        OutcomeReport(
            report_id=report_id,
            delivery_id=delivery_id,
            event="purchase",
            stage="outcome",
            count=count,
            reported_on=reported_on,
            measurement_definition=definition,
        )
    )


def _add_secondary(
    store: SimpleNamespace,
    delivery_id: str,
    report_id: str,
    numerator: int | None,
    denominator: int | None,
    reported_on: str,
) -> None:
    store.secondary_reports_by_delivery.setdefault(delivery_id, []).append(
        SecondaryReport(
            report_id=report_id,
            delivery_id=delivery_id,
            metric="uninstall_rate",
            numerator=numerator,
            denominator=denominator,
            window_days=7,
            reported_on=reported_on,
        )
    )


def _add_ab_row(
    store: SimpleNamespace,
    comparison_id: str,
    arm_id: str,
    delivery_id: str,
    reported_on: str,
) -> None:
    row = ABTestRow(
        comparison_id=comparison_id,
        arm_id=arm_id,
        delivery_id=delivery_id,
        assignment_method="randomized",
        changed_element="headline",
        held_fixed="audience",
        reported_on=reported_on,
    )
    store.ab_tests_by_comparison.setdefault(comparison_id, []).append(row)
    store.comparisons_by_delivery.setdefault(delivery_id, []).append(comparison_id)


def _in_map(store: SimpleNamespace, req: MarketingRequest, *delivery_ids: str) -> dict:
    """Build a case_delivery_map for the given (case-scope) deliveries."""
    return {
        did: _build_delivery_evidence(store, store.deliveries_by_id[did], req)
        for did in delivery_ids
    }


def test_future_delivery_excluded_from_ab_arm() -> None:
    """An arm delivery dated after as_of is excluded; the comparison survives.

    The future delivery sits in an arm next to a valid delivery: only the
    invalid delivery is dropped, and it is explicitly flagged. The future
    delivery is placed in case_delivery_map as well, proving the cutoff is
    checked for every arm delivery and not only on the fallback path.
    """
    store = _fake_store()
    req = _fake_request()
    _add_delivery(store, "d_valid", "2026-06-01", spend=80.0)
    _add_delivery(store, "d_ok2", "2026-06-02", spend=30.0)
    _add_delivery(store, "d_future", "2026-06-15", spend=90.0)
    _add_outcome(store, "d_valid", "o1", 5, "2026-06-05")
    _add_outcome(store, "d_ok2", "o2", 2, "2026-06-05")
    _add_outcome(store, "d_future", "o3", 7, "2026-06-16")
    _add_ab_row(store, "ab-x", "arm_01", "d_valid", "2026-06-06")
    _add_ab_row(store, "ab-x", "arm_02", "d_ok2", "2026-06-06")
    _add_ab_row(store, "ab-x", "arm_02", "d_future", "2026-06-06")

    case_delivery_map = _in_map(store, req, "d_valid", "d_ok2", "d_future")
    comps, flags = _build_ab_tests_for_case(store, case_delivery_map, req)
    assert len(comps) == 1, "comparison must not be discarded when one arm delivery is invalid"
    comp = comps[0]
    arm_01 = next(a for a in comp.arms if a.arm_id == "arm_01")
    arm_02 = next(a for a in comp.arms if a.arm_id == "arm_02")
    assert arm_01.delivery_ids == ["d_valid"]
    assert arm_01.total_spend_usd == 80.0
    assert arm_01.total_qualifying_outcomes == 5
    # The invalid delivery is gone: no spend, no outcomes from d_future.
    assert arm_02.delivery_ids == ["d_ok2"]
    assert arm_02.total_spend_usd == 30.0
    assert arm_02.total_qualifying_outcomes == 2
    assert set(arm_02.scope_ids) == {"scope_1"}
    # The excluded delivery is explicitly flagged.
    assert any(f.source_id == "d_future" and "after as_of" in f.detail for f in flags)


def test_fallback_delivery_checked_against_as_of() -> None:
    """Fallback deliveries (not in case_delivery_map) get the same date cutoff.

    The comparison is discovered through the in-map delivery d_link; the arm's
    two foreign deliveries go through the fallback builder, where the future
    one must still be excluded and flagged.
    """
    store = _fake_store()
    req = _fake_request()
    _add_delivery(store, "d_link", "2026-06-01", spend=10.0)
    _add_delivery(store, "d_foreign_ok", "2026-06-02", scope_id="scope_foreign", spend=40.0)
    _add_delivery(store, "d_foreign_future", "2026-06-30", scope_id="scope_foreign", spend=70.0)
    _add_outcome(store, "d_link", "o0", 1, "2026-06-05")
    _add_outcome(store, "d_foreign_ok", "o1", 4, "2026-06-05")
    _add_outcome(store, "d_foreign_future", "o2", 9, "2026-07-01")
    _add_ab_row(store, "ab-y", "arm_01", "d_link", "2026-06-06")
    _add_ab_row(store, "ab-y", "arm_02", "d_foreign_ok", "2026-06-06")
    _add_ab_row(store, "ab-y", "arm_02", "d_foreign_future", "2026-06-06")

    case_delivery_map = _in_map(store, req, "d_link")
    comps, flags = _build_ab_tests_for_case(store, case_delivery_map, req)
    assert len(comps) == 1
    comp = comps[0]
    arm_01 = next(a for a in comp.arms if a.arm_id == "arm_01")
    arm_02 = next(a for a in comp.arms if a.arm_id == "arm_02")
    assert arm_01.delivery_ids == ["d_link"]
    # The valid foreign delivery is kept via the fallback builder...
    assert arm_02.delivery_ids == ["d_foreign_ok"]
    assert arm_02.total_spend_usd == 40.0
    assert arm_02.total_qualifying_outcomes == 4
    # ...the future foreign delivery is excluded and flagged.
    assert arm_02.total_spend_usd != 110.0
    assert any(f.source_id == "d_foreign_future" and "after as_of" in f.detail for f in flags)


def test_future_outcome_and_secondary_reports_excluded() -> None:
    """Report-level cutoffs are retained inside arm deliveries (fallback path)."""
    store = _fake_store()
    req = _fake_request()
    _add_delivery(store, "d_link", "2026-06-01", spend=10.0)
    _add_delivery(store, "d1", "2026-06-01", scope_id="scope_foreign", spend=50.0)
    _add_outcome(store, "d_link", "o0", 1, "2026-06-05")
    # One measured snapshot before as_of and one future snapshot of the same
    # measurement: only the pre-cutoff snapshot may contribute.
    _add_outcome(store, "d1", "o_old", 3, "2026-06-04")
    _add_outcome(store, "d1", "o_future", 30, "2026-06-18")
    _add_secondary(store, "d1", "s_old", 1, 20, "2026-06-05")
    _add_secondary(store, "d1", "s_future", 19, 20, "2026-06-18")
    _add_ab_row(store, "ab-z", "arm_01", "d_link", "2026-06-06")
    _add_ab_row(store, "ab-z", "arm_02", "d1", "2026-06-06")

    case_delivery_map = _in_map(store, req, "d_link")
    comps, _ = _build_ab_tests_for_case(store, case_delivery_map, req)
    assert len(comps) == 1
    arm = next(a for a in comps[0].arms if a.arm_id == "arm_02")
    assert arm.total_qualifying_outcomes == 3
    assert arm.secondary_numerator == 1
    assert arm.secondary_denominator == 20
    assert arm.secondary_meets_limit is True
    assert arm.total_spend_usd == 50.0


def test_multi_delivery_randomized_arm_pooling_preserved() -> None:
    """Valid multi-delivery randomized arms keep pooling (ab-test_412 pattern)."""
    store = _fake_store()
    req = _fake_request()
    _add_delivery(store, "d1", "2026-06-01", spend=30.0)
    _add_delivery(store, "d2", "2026-06-02", spend=58.16)
    _add_delivery(store, "d3", "2026-06-03", spend=45.0)
    _add_outcome(store, "d1", "o1", 2, "2026-06-05")
    _add_outcome(store, "d2", "o2", 3, "2026-06-06")
    _add_outcome(store, "d3", "o3", 4, "2026-06-06")
    _add_ab_row(store, "ab-m", "arm_01", "d1", "2026-06-07")
    _add_ab_row(store, "ab-m", "arm_01", "d2", "2026-06-07")
    _add_ab_row(store, "ab-m", "arm_02", "d3", "2026-06-07")

    case_delivery_map = _in_map(store, req, "d1", "d2", "d3")
    comps, flags = _build_ab_tests_for_case(store, case_delivery_map, req)
    assert len(comps) == 1
    arm_01 = next(a for a in comps[0].arms if a.arm_id == "arm_01")
    assert set(arm_01.delivery_ids) == {"d1", "d2"}
    assert abs(arm_01.total_spend_usd - 88.16) <= 0.01
    assert arm_01.total_qualifying_outcomes == 5
    arm_02 = next(a for a in comps[0].arms if a.arm_id == "arm_02")
    assert arm_02.delivery_ids == ["d3"]
    assert arm_02.total_qualifying_outcomes == 4
    assert flags == []


def test_comparison_dropped_when_arm_has_only_future_deliveries() -> None:
    """A comparison whose arm lost every delivery is dropped and flagged whole."""
    store = _fake_store()
    req = _fake_request()
    _add_delivery(store, "d_ok", "2026-06-01", spend=10.0)
    _add_delivery(store, "d_future", "2026-07-01", spend=99.0)
    _add_outcome(store, "d_ok", "o1", 1, "2026-06-05")
    _add_ab_row(store, "ab-drop", "arm_01", "d_ok", "2026-06-06")
    _add_ab_row(store, "ab-drop", "arm_02", "d_future", "2026-06-06")

    case_delivery_map = _in_map(store, req, "d_ok")
    comps, flags = _build_ab_tests_for_case(store, case_delivery_map, req)
    assert comps == [], "a comparison without both arms cannot support a conclusion"
    assert any(f.source_id == "ab-drop" and "excluded" in f.detail for f in flags)
    assert any(f.source_id == "d_future" for f in flags)


def test_ab_records_reported_after_as_of_excluded() -> None:
    """A/B rows with reported_on > as_of never enter a comparison."""
    store = _fake_store()
    req = _fake_request()
    _add_delivery(store, "d1", "2026-06-01", spend=10.0)
    _add_ab_row(store, "ab-late", "arm_01", "d1", "2026-06-25")

    case_delivery_map = _in_map(store, req, "d1")
    comps, _ = _build_ab_tests_for_case(store, case_delivery_map, req)
    assert comps == []
