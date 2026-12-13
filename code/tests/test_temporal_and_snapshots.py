"""Tests for as_of cutoffs, snapshot precedence, effective_on, and pending states."""

from __future__ import annotations

import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from data_loader import DatasetStore
from evidence import (
    build_case_evidence,
    resolve_ad_limits,
    resolve_outcome_reports,
    resolve_secondary_report,
)
from schemas import AdLimit, OutcomeReport, SecondaryReport


def test_outcome_snapshot_cutoff_and_signed_precedence() -> None:
    reports = [
        OutcomeReport(
            report_id="r_cum",
            delivery_id="d1",
            event="ev",
            stage="outcome",
            count=23,
            reported_on="2026-01-26",
            measurement_definition="Signed seven-day reconciliation.",
        ),
        OutcomeReport(
            report_id="r_signed",
            delivery_id="d1",
            event="ev",
            stage="outcome",
            count=13,
            reported_on="2026-01-28",
            measurement_definition="Signed review replacing the cumulative snapshot.",
        ),
        OutcomeReport(
            report_id="r_dash",
            delivery_id="d1",
            event="ev",
            stage="outcome",
            count=27,
            reported_on="2026-01-29",
            measurement_definition="Operational dashboard export. Includes repeated household submissions.",
        ),
        OutcomeReport(
            report_id="r_future",
            delivery_id="d1",
            event="ev",
            stage="outcome",
            count=99,
            reported_on="2026-02-01",
            measurement_definition="Signed review.",
        ),
    ]
    primary, _ = resolve_outcome_reports(
        reports, success_event="ev", as_of="2026-01-30", decision_deadline="2026-02-02"
    )
    assert primary is not None
    assert primary.report_id == "r_signed"
    assert primary.count == 13
    assert primary.status == "confirmed"
    assert "r_future" not in primary.superseded_report_ids


def test_pending_and_zero_denom_secondary_reports() -> None:
    pending_rep = SecondaryReport(
        report_id="s1",
        delivery_id="d1",
        metric="uninstall_rate",
        numerator=None,
        denominator=25,
        window_days=7,
        reported_on="2026-06-05",
        settles_on="2026-06-08",
    )
    future_rep = SecondaryReport(
        report_id="s2",
        delivery_id="d1",
        metric="uninstall_rate",
        numerator=0,
        denominator=25,
        window_days=7,
        reported_on="2026-06-08",
        settles_on=None,
    )
    res = resolve_secondary_report(
        [pending_rep, future_rep],
        secondary_metric="uninstall_rate",
        operator="<=",
        limit_pct=10.0,
        as_of="2026-06-05",
        decision_deadline="2026-06-07",
    )
    assert res is not None
    assert res.status == "pending"
    assert res.rate_pct is None
    assert res.meets_limit is None
    assert res.settles_before_deadline is False

    zero_den = SecondaryReport(
        report_id="s3",
        delivery_id="d2",
        metric="uninstall_rate",
        numerator=0,
        denominator=0,
        window_days=7,
        reported_on="2026-06-05",
        settles_on=None,
    )
    res_zero = resolve_secondary_report(
        [zero_den],
        secondary_metric="uninstall_rate",
        operator="<=",
        limit_pct=10.0,
        as_of="2026-06-05",
        decision_deadline="2026-06-07",
    )
    assert res_zero is not None
    assert res_zero.status == "unavailable"
    assert res_zero.meets_limit is None


def test_ad_limits_effective_on_cutoff() -> None:
    limits = [
        AdLimit(
            limit_id="l1",
            scope_id="sc1",
            ad_id="ad1",
            max_spend_usd=125.0,
            remaining_capacity=None,
            effective_on="2026-12-11",
            reported_on="2026-12-11",
            reason="Provisional.",
        ),
        AdLimit(
            limit_id="l2",
            scope_id="sc1",
            ad_id="ad1",
            max_spend_usd=0.0,
            remaining_capacity=0,
            effective_on="2026-12-16",
            reported_on="2026-12-16",
            reason="Updated ops approval: 0.",
        ),
        AdLimit(
            limit_id="l3",
            scope_id="sc1",
            ad_id="ad1",
            max_spend_usd=125.0,
            remaining_capacity=None,
            effective_on="2026-12-21",
            reported_on="2026-12-17",
            reason="Next release.",
        ),
    ]
    resolved = resolve_ad_limits(limits, as_of="2026-12-17", decision_deadline="2026-12-20")
    assert resolved is not None
    assert resolved.active_limit is not None
    assert resolved.active_limit.limit_id == "l2"
    assert resolved.active_limit.max_spend_usd == 0.0
    assert resolved.ad_max_spend_usd == 0.0
    assert resolved.remaining_capacity == 0
    assert resolved.is_spend_capped_zero is True
    assert resolved.is_capacity_exhausted is True
    assert resolved.has_future_cycle_release is True
    assert [l.limit_id for l in resolved.effective_after_deadline] == ["l3"]
    assert resolved.effective_between_as_of_and_deadline == []
    assert [l.limit_id for l in resolved.superseded_limits] == ["l1"]


def test_no_future_leakage_across_all_537_requests() -> None:
    store = DatasetStore()
    for req in store.sample_requests + store.scored_requests:
        ev = build_case_evidence(store, req)
        as_of = req.as_of
        for scope_ev in ev.eligible_scopes + ev.ineligible_scopes:
            for dev in scope_ev.deliveries:
                assert dev.delivery.delivery_date <= as_of
                if dev.primary_outcome:
                    assert dev.primary_outcome.reported_on <= as_of
                for f in dev.funnel_reports:
                    assert f.reported_on <= as_of
                if dev.secondary_report:
                    assert dev.secondary_report.reported_on <= as_of
                for seg in dev.video_segments:
                    assert seg.reported_on <= as_of
            for agg in scope_ev.ad_aggregates:
                if agg.ad_limit and agg.ad_limit.active_limit:
                    assert agg.ad_limit.active_limit.reported_on <= as_of
                    assert agg.ad_limit.active_limit.effective_on <= as_of
                    assert agg.ad_limit.active_limit.effective_on <= req.decision_deadline
                if agg.ad_limit:
                    for fl in agg.ad_limit.effective_between_as_of_and_deadline:
                        assert fl.reported_on <= as_of
                        assert as_of < fl.effective_on <= req.decision_deadline
                    for fl in agg.ad_limit.effective_after_deadline:
                        assert fl.reported_on <= as_of
                        assert fl.effective_on > req.decision_deadline
        for comp in ev.ab_tests:
            assert comp.reported_on <= as_of
            for arm in comp.arms:
                assert arm.reported_on <= as_of
                arm_spend = 0.0
                for did in arm.delivery_ids:
                    rec = store.deliveries_by_id[did]
                    assert rec.delivery_date <= as_of, (req.case_id, comp.comparison_id, did)
                    arm_spend += rec.spend_usd
                assert abs(arm.total_spend_usd - round(arm_spend, 2)) <= 0.01, (
                    req.case_id, comp.comparison_id, arm.arm_id
                )


def test_multi_delivery_ab_test_arm_pooling() -> None:
    store = DatasetStore()
    req = next(r for r in store.scored_requests if r.case_id == "case_412")
    ev = build_case_evidence(store, req)
    comp = next((c for c in ev.ab_tests if c.comparison_id == "ab-test_412"), None)
    assert comp is not None
    arm_02 = next(a for a in comp.arms if a.arm_id == "arm_02")
    assert set(arm_02.delivery_ids) == {"delivery_536", "delivery_537"}
    assert abs(arm_02.total_spend_usd - 880.16) <= 0.01
