"""Focused regression tests for ad_limits temporal cutoffs and capacity rules using real records."""

from __future__ import annotations

import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from data_loader import DatasetStore
from evidence import build_case_evidence, compute_effective_cap, resolve_ad_limits
from schemas import AdLimit


def _get_req(store: DatasetStore, case_id: str):
    return next(
        r for r in store.sample_requests + store.scored_requests if r.case_id == case_id
    )


def _get_agg(ev, scope_id: str, ad_id: str):
    for sc in ev.eligible_scopes + ev.ineligible_scopes:
        if sc.scope.scope_id == scope_id:
            for agg in sc.ad_aggregates:
                if agg.ad_id == ad_id:
                    return agg
    raise AssertionError(f"Missing ({scope_id}, {ad_id}) in {ev.request.case_id}")


def test_future_effective_limit_after_deadline_never_unlocks_zero_active_capacity() -> None:
    """Real dataset trap: case_557 (scope_1017, ad_50) and case_576 (scope_1031, ad_58).

    ad-limit_430 / ad-limit_454 are reported <= as_of, with max_spend_usd > 0,
    but effective_on > decision_deadline. Current allocation must remain blocked ($0, cap=0).
    """
    store = DatasetStore()

    # case_557: as_of=2026-12-17, decision_deadline=2026-12-20
    # ad-limit_428 (eff=12-11, $125) -> ad-limit_429 (eff=12-16, $0, cap=0) -> ad-limit_430 (rep=12-17, eff=12-21, $125)
    ev557 = build_case_evidence(store, _get_req(store, "case_557"))
    agg557 = _get_agg(ev557, "scope_1017", "ad_50")
    assert agg557.scope_max_spend_usd == 125.0
    assert agg557.ad_limit is not None
    assert agg557.ad_limit.active_limit is not None
    assert agg557.ad_limit.active_limit.limit_id == "ad-limit_429"
    assert agg557.ad_max_spend_usd == 0.0
    assert agg557.remaining_capacity == 0
    assert agg557.effective_max_spend_usd == 0.0
    assert agg557.is_allocatable_cap is False
    assert [l.limit_id for l in agg557.ad_limit.effective_after_deadline] == ["ad-limit_430"]
    assert [l.limit_id for l in agg557.ad_limit.superseded_limits] == ["ad-limit_428"]

    # case_576: as_of=2026-04-08, decision_deadline=2026-04-11
    # ad-limit_452 (eff=04-02, $135) -> ad-limit_453 (eff=04-07, $0, cap=0) -> ad-limit_454 (rep=04-08, eff=04-12, $135)
    ev576 = build_case_evidence(store, _get_req(store, "case_576"))
    agg576 = _get_agg(ev576, "scope_1031", "ad_58")
    assert agg576.ad_limit is not None
    assert agg576.ad_limit.active_limit is not None
    assert agg576.ad_limit.active_limit.limit_id == "ad-limit_453"
    assert agg576.effective_max_spend_usd == 0.0
    assert agg576.is_allocatable_cap is False
    assert [l.limit_id for l in agg576.ad_limit.effective_after_deadline] == ["ad-limit_454"]


def test_future_effective_limit_does_not_expand_current_positive_cap() -> None:
    """Real dataset case_82 (scope_1381, ad_135): active=$72, future-cycle=$125."""
    store = DatasetStore()
    ev82 = build_case_evidence(store, _get_req(store, "case_82"))
    agg82 = _get_agg(ev82, "scope_1381", "ad_135")
    assert agg82.ad_limit is not None
    assert agg82.ad_limit.active_limit is not None
    assert agg82.ad_max_spend_usd == 72.0
    assert agg82.effective_max_spend_usd == 72.0
    assert agg82.is_allocatable_cap is True
    assert len(agg82.ad_limit.effective_after_deadline) == 1
    assert agg82.ad_limit.effective_after_deadline[0].max_spend_usd == 125.0


def test_reported_after_as_of_limits_strictly_excluded() -> None:
    """Real dataset case_71, case_91, case_113, case_59: limits with reported_on > as_of excluded."""
    store = DatasetStore()

    # case_91 & case_113: as_of=2026-04-07; ad-limit_50/47 reported 2026-04-08 ($40) must NOT override 2026-04-06
    ev91 = build_case_evidence(store, _get_req(store, "case_91"))
    agg91 = _get_agg(ev91, "scope_313", "ad_58")
    assert agg91.ad_limit is not None
    assert agg91.ad_limit.active_limit is not None
    assert agg91.ad_limit.active_limit.limit_id == "ad-limit_49"
    assert agg91.effective_max_spend_usd == 83.0

    ev113 = build_case_evidence(store, _get_req(store, "case_113"))
    agg113 = _get_agg(ev113, "scope_311", "ad_58")
    assert agg113.ad_limit is not None
    assert agg113.ad_limit.active_limit is not None
    assert agg113.ad_limit.active_limit.limit_id == "ad-limit_46"
    assert agg113.effective_max_spend_usd == 45.0

    # case_59: as_of=2026-07-24; ad-limit_738 reported 2026-07-25 excluded
    ev59 = build_case_evidence(store, _get_req(store, "case_59"))
    agg59 = _get_agg(ev59, "scope_340", "ad_101")
    assert agg59.ad_limit is not None
    assert agg59.ad_limit.active_limit is not None
    assert agg59.ad_limit.active_limit.limit_id == "ad-limit_737"
    assert agg59.ad_limit.effective_after_deadline == []


def test_multi_snapshot_supersession_and_independent_remaining_capacity() -> None:
    """Verify provisional->signed replacement (case_54) and independent capacity/spend (case_01, synthetic)."""
    store = DatasetStore()

    # case_54: ad-limit_714 ($156 provisional) superseded by ad-limit_713 ($150 signed)
    ev54 = build_case_evidence(store, _get_req(store, "case_54"))
    agg54 = _get_agg(ev54, "scope_336", "ad_41")
    assert agg54.ad_limit is not None
    assert agg54.ad_limit.active_limit is not None
    assert agg54.ad_limit.active_limit.limit_id == "ad-limit_713"
    assert agg54.ad_max_spend_usd == 150.0
    assert [l.limit_id for l in agg54.ad_limit.superseded_limits] == ["ad-limit_714"]

    # case_01: ad-limit_01 has both max_spend_usd=55.0 and remaining_capacity=12
    ev01 = build_case_evidence(store, _get_req(store, "case_01"))
    agg01 = _get_agg(ev01, "scope_110", "ad_12")
    assert agg01.scope_max_spend_usd == 70.0
    assert agg01.ad_max_spend_usd == 55.0
    assert agg01.effective_max_spend_usd == 55.0
    assert agg01.remaining_capacity == 12
    assert agg01.is_allocatable_cap is True

    # Synthetic independent check: remaining_capacity=0 blocks even if max_spend_usd is None or >0
    lim_zero_cap = AdLimit(
        limit_id="l_zero_cap",
        scope_id="sc",
        ad_id="ad",
        max_spend_usd=None,
        remaining_capacity=0,
        effective_on="2026-06-01",
        reported_on="2026-06-01",
        reason="Capacity exhausted.",
    )
    res_zero = resolve_ad_limits([lim_zero_cap], as_of="2026-06-05", decision_deadline="2026-06-07")
    assert res_zero is not None
    assert res_zero.ad_max_spend_usd is None
    assert res_zero.remaining_capacity == 0
    assert res_zero.is_spend_capped_zero is False
    assert res_zero.is_capacity_exhausted is True
    eff_cap_zero, is_alloc_zero = compute_effective_cap(100.0, res_zero)
    assert eff_cap_zero == 0.0
    assert is_alloc_zero is False

    # Synthetic check: ONLY future-effective limit exists (no active limit) -> never unlocks current cycle
    lim_future_only = AdLimit(
        limit_id="l_fut_only",
        scope_id="sc",
        ad_id="ad",
        max_spend_usd=100.0,
        remaining_capacity=None,
        effective_on="2026-06-10",
        reported_on="2026-06-05",
        reason="Future cycle capacity.",
    )
    res_fut = resolve_ad_limits([lim_future_only], as_of="2026-06-05", decision_deadline="2026-06-07")
    assert res_fut is not None
    assert res_fut.active_limit is None
    assert res_fut.has_future_cycle_release is True
    assert [l.limit_id for l in res_fut.effective_after_deadline] == ["l_fut_only"]
    eff_cap_fut, is_alloc_fut = compute_effective_cap(100.0, res_fut)
    assert eff_cap_fut == 0.0
    assert is_alloc_fut is False


def test_all_537_cases_ad_limit_invariants() -> None:
    """Ensure every active/future limit across all 537 cases obeys strict temporal and cap invariants."""
    store = DatasetStore()
    for req in store.sample_requests + store.scored_requests:
        ev = build_case_evidence(store, req)
        for sc in ev.eligible_scopes + ev.ineligible_scopes:
            for agg in sc.ad_aggregates:
                if agg.ad_limit is None:
                    continue
                lim = agg.ad_limit
                if lim.active_limit is not None:
                    assert lim.active_limit.reported_on <= req.as_of
                    assert lim.active_limit.effective_on <= req.as_of
                    assert lim.active_limit.effective_on <= req.decision_deadline
                else:
                    # Only future limits visible -> must clamp effective_max_spend_usd to 0.0
                    assert agg.effective_max_spend_usd == 0.0
                    assert agg.is_allocatable_cap is False
                if lim.is_capacity_exhausted or lim.is_spend_capped_zero:
                    assert agg.effective_max_spend_usd == 0.0
                    assert agg.is_allocatable_cap is False
                for fl in lim.effective_after_deadline:
                    assert fl.reported_on <= req.as_of
                    assert fl.effective_on > req.decision_deadline
