"""Regression tests for the deterministic economics engine.

Real-data checks (NV-1: case_12/case_27 worked rows; NV-3: the six signed
per-unit cases) run through the evidence engine with exact Decimal arithmetic.
NV-2 and MC-2 use synthetic fixtures for positive/zero/negative outcomes,
zero spend, missing history and indivisible-block behavior. MC-3 uses the
case_293/case_442 fixed-option fixtures - transcribed from the real question
texts, which the tests verify - with caps read from the real SQLite records.
No production code references a case id.
"""

from __future__ import annotations

import csv
import json
import sys
from decimal import Decimal
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from data_loader import DatasetStore
from economics import (
    D,
    FixedOption,
    OptionConstraints,
    SpendCap,
    SpendLeg,
    confirmed_outcome_count,
    evaluate_fixed_options,
    floor_ratio,
    historical_net_value,
    parse_nv3_signed_terms,
    parse_signed_booking_quote,
    parse_signed_finance_term,
    projected_indivisible_booking,
    reservation_net_value,
    select_reservation_block,
    select_signed_contribution_winner,
    select_signed_term,
    signed_per_unit_net_contribution,
    term_is_current_approved,
)
from evidence import build_case_evidence, resolve_ad_limits

# ---------------------------------------------------------------------------
# General engineering requirements
# ---------------------------------------------------------------------------


def test_decimal_helpers_and_floor_rules() -> None:
    assert D(None) is None
    assert D("19") == Decimal("19")
    assert D(0.55) == Decimal("0.55")  # str() conversion keeps literal value
    assert floor_ratio(Decimal("5895"), Decimal("200")) == 29
    assert floor_ratio(Decimal("2000"), Decimal("100")) == 20
    try:
        floor_ratio(Decimal("1"), Decimal("0"))
        raise AssertionError("zero denominator must raise")
    except ValueError:
        pass


# ---------------------------------------------------------------------------
# NV-1 - historical net value
# ---------------------------------------------------------------------------


def _agg_lookup(ev):
    return {
        (agg.scope_id, agg.ad_id): agg
        for sev in ev.eligible_scopes
        for agg in sev.ad_aggregates
    }


def test_nv1_case_12_and_27_exact_arithmetic() -> None:
    """Reproduce case_12: 436 and 343; case_27: 727 and 536 exactly."""
    store = DatasetStore()
    reqs = {r.case_id: r for r in store.sample_requests}

    ev12 = build_case_evidence(store, reqs["case_12"])
    agg = _agg_lookup(ev12)
    res = historical_net_value(
        qualifying_outcomes=agg[("scope_46", "ad_51")].total_qualifying_outcomes,
        outcome_value_usd=reqs["case_12"].outcome_value_usd,
        observed_spend_usd=agg[("scope_46", "ad_51")].total_spend_usd,
    )
    assert res.status == "confirmed"
    assert res.value == Decimal("436"), "19 x 26 - 58 = 436 exactly"
    assert res.components["gross_value"] == Decimal("494")
    assert res.components["observed_spend_usd"] == Decimal("58.0")

    res = historical_net_value(
        qualifying_outcomes=agg[("scope_46", "ad_53")].total_qualifying_outcomes,
        outcome_value_usd=reqs["case_12"].outcome_value_usd,
        observed_spend_usd=agg[("scope_46", "ad_53")].total_spend_usd,
    )
    assert res.value == Decimal("343"), "16 x 26 - 73 = 343 exactly"

    ev27 = build_case_evidence(store, reqs["case_27"])
    agg = _agg_lookup(ev27)
    res = historical_net_value(
        qualifying_outcomes=agg[("scope_26", "ad_126")].total_qualifying_outcomes,
        outcome_value_usd=reqs["case_27"].outcome_value_usd,
        observed_spend_usd=agg[("scope_26", "ad_126")].total_spend_usd,
    )
    assert res.value == Decimal("727"), "19 x 42 - 71 = 727 exactly"
    res = historical_net_value(
        qualifying_outcomes=agg[("scope_07", "ad_123")].total_qualifying_outcomes,
        outcome_value_usd=reqs["case_27"].outcome_value_usd,
        observed_spend_usd=agg[("scope_07", "ad_123")].total_spend_usd,
    )
    assert res.value == Decimal("536"), "14 x 42 - 52 = 536 exactly"


def test_nv1_all_worked_rows_match_sample_decision_metrics() -> None:
    """Every worked NV-1 decision metric in case_12 and case_27 reproduces exactly."""
    store = DatasetStore()
    expected = {
        row["case_id"]: row
        for row in csv.DictReader(open(store.config.sample_output_csv, encoding="utf-8"))
    }
    for cid in ("case_12", "case_27"):
        req = next(r for r in store.sample_requests if r.case_id == cid)
        ev = build_case_evidence(store, req)
        agg = _agg_lookup(ev)
        for m in json.loads(expected[cid]["decision_metrics_json"]):
            key = (m["scope"]["scope_id"], m["ad_variant_id"])
            a = agg[key]
            res = historical_net_value(
                qualifying_outcomes=a.total_qualifying_outcomes,
                outcome_value_usd=req.outcome_value_usd,
                observed_spend_usd=a.total_spend_usd,
            )
            assert res.status == m["primary"]["status"]
            assert res.value == Decimal(str(m["primary"]["value"])), (cid, key)
            assert a.total_spend_usd == float(m["spend_usd"])
            assert a.total_qualifying_outcomes == m["qualifying_outcomes"]


def test_nv1_zero_outcomes_and_missing_values() -> None:
    zero = historical_net_value(
        qualifying_outcomes=0,
        outcome_value_usd=Decimal("26"),
        observed_spend_usd=Decimal("58"),
    )
    assert zero.value == Decimal("-58"), "a measured zero is 0, not missing"
    assert zero.status == "confirmed"

    missing_value = historical_net_value(
        qualifying_outcomes=5,
        outcome_value_usd=None,
        observed_spend_usd=Decimal("58"),
    )
    assert missing_value.value is None and missing_value.status == "unavailable"

    missing_count = historical_net_value(
        qualifying_outcomes=None,
        outcome_value_usd=Decimal("26"),
        observed_spend_usd=Decimal("58"),
    )
    assert missing_count.value is None and missing_count.status == "unavailable"

    pending = historical_net_value(
        qualifying_outcomes=None,
        outcome_value_usd=Decimal("26"),
        observed_spend_usd=Decimal("58"),
        outcome_status="pending",
    )
    assert pending.value is None and pending.status == "pending"


# ---------------------------------------------------------------------------
# NV-2 - reservation with incentive
# ---------------------------------------------------------------------------


def test_nv2_positive_net_value() -> None:
    res = reservation_net_value(
        reservation_price=Decimal("135"),
        historical_outcomes=160,
        historical_spend=Decimal("1024.2"),
        signed_contribution_per_unit=Decimal("9.20"),
        incentive_cost_per_unit=Decimal("0.55"),
        secondary_meets_limit=True,
    )
    assert res.status == "projected"
    assert res.components["projected_outcomes"] == 21  # floor(135*160/1024.2)
    assert res.components["net_contribution_per_unit"] == Decimal("8.65")
    assert res.value == Decimal("46.65"), "21 x (9.20 - 0.55) - 135 = 46.65"
    assert res.is_fundable is True


def test_nv2_zero_and_negative_net_value() -> None:
    zero = reservation_net_value(
        reservation_price=Decimal("100"),
        historical_outcomes=10,
        historical_spend=Decimal("100"),
        signed_contribution_per_unit=Decimal("10"),
        incentive_cost_per_unit=Decimal("0"),
        secondary_meets_limit=True,
    )
    assert zero.components["projected_outcomes"] == 10
    assert zero.value == Decimal("0")
    assert zero.is_fundable is False, "only strictly positive net value is funded"

    negative = reservation_net_value(
        reservation_price=Decimal("100"),
        historical_outcomes=10,
        historical_spend=Decimal("100"),
        signed_contribution_per_unit=Decimal("5"),
        incentive_cost_per_unit=Decimal("0"),
        secondary_meets_limit=True,
    )
    assert negative.value == Decimal("-50")
    assert negative.is_fundable is False


def test_nv2_incentive_subtracted_exactly_once() -> None:
    res = reservation_net_value(
        reservation_price=Decimal("135"),
        historical_outcomes=220,
        historical_spend=Decimal("1024.2"),
        signed_contribution_per_unit=Decimal("6.30"),
        incentive_cost_per_unit=Decimal("0.55"),
        secondary_meets_limit=True,
    )
    assert res.components["projected_outcomes"] == 28  # floor(135*220/1024.2)
    projected = Decimal(28)
    assert res.components["total_contribution"] == projected * Decimal("6.30")
    assert res.components["total_incentive"] == projected * Decimal("0.55")
    assert res.value == projected * (Decimal("6.30") - Decimal("0.55")) - Decimal("135")
    assert res.value == Decimal("26.00")


def test_nv2_conservative_missing_pending_and_zero_spend() -> None:
    zero_spend = reservation_net_value(
        reservation_price=Decimal("135"),
        historical_outcomes=10,
        historical_spend=Decimal("0"),
        signed_contribution_per_unit=Decimal("9.20"),
        incentive_cost_per_unit=Decimal("0.55"),
    )
    assert zero_spend.status == "unavailable" and zero_spend.value is None
    assert zero_spend.is_fundable is False

    missing = reservation_net_value(
        reservation_price=Decimal("135"),
        historical_outcomes=None,
        historical_spend=None,
        signed_contribution_per_unit=Decimal("9.20"),
        incentive_cost_per_unit=Decimal("0.55"),
    )
    assert missing.status == "unavailable" and missing.value is None

    pending = reservation_net_value(
        reservation_price=Decimal("135"),
        historical_outcomes=160,
        historical_spend=Decimal("1024.2"),
        signed_contribution_per_unit=Decimal("9.20"),
        incentive_cost_per_unit=Decimal("0.55"),
        evidence_status="pending",
    )
    assert pending.status == "pending" and pending.value is None

    sec_fail = reservation_net_value(
        reservation_price=Decimal("135"),
        historical_outcomes=160,
        historical_spend=Decimal("1024.2"),
        signed_contribution_per_unit=Decimal("9.20"),
        incentive_cost_per_unit=Decimal("0.55"),
        secondary_meets_limit=False,
    )
    assert sec_fail.value == Decimal("46.65")
    assert sec_fail.is_fundable is False, "settled secondary rate must pass"


def test_nv2_at_most_one_complete_block() -> None:
    a = reservation_net_value(
        reservation_price=Decimal("135"),
        historical_outcomes=160,
        historical_spend=Decimal("1024.2"),
        signed_contribution_per_unit=Decimal("9.20"),
        incentive_cost_per_unit=Decimal("0.55"),
        secondary_meets_limit=True,
    )
    b = reservation_net_value(
        reservation_price=Decimal("135"),
        historical_outcomes=220,
        historical_spend=Decimal("1024.2"),
        signed_contribution_per_unit=Decimal("6.30"),
        incentive_cost_per_unit=Decimal("0.55"),
        secondary_meets_limit=True,
    )
    pick = select_reservation_block([("opt_b", b), ("opt_a", a)])
    assert pick is not None
    assert pick[0] == "opt_a" and pick[1].value == Decimal("46.65")

    # Non-positive net value is never funded; nothing -> None (budget stays open).
    neg = reservation_net_value(
        reservation_price=Decimal("135"),
        historical_outcomes=10,
        historical_spend=Decimal("1024.2"),
        signed_contribution_per_unit=Decimal("6.30"),
        incentive_cost_per_unit=Decimal("0.55"),
        secondary_meets_limit=True,
    )
    assert select_reservation_block([("neg", neg)]) is None


def test_nv2_signed_term_selection_rejects_unapproved_revisions() -> None:
    """Real ad-limit rows: signed terms win; the next-cycle revision is rejected."""
    terms = [
        parse_signed_finance_term(
            "ad-limit_737",
            "Signed account finance terms for this full $135 booking. Contribution is "
            "$9.20 per qualifying order, after merchandise and fulfillment costs and "
            "before the per-order incentive. Use these terms for this reservation only.",
            "2026-07-23",
        ),
        parse_signed_finance_term(
            "ad-limit_738",
            "Next-cycle finance revision: contribution $11.45 before incentive. "
            "Not approved for the current booking.",
            "2026-07-25",
        ),
        parse_signed_finance_term(
            "ad-limit_739",
            "Signed account finance terms for this full $135 booking. Contribution is "
            "$6.30 per qualifying order, after merchandise and fulfillment costs and "
            "before the per-order incentive. Use these terms for this reservation only.",
            "2026-07-23",
        ),
    ]
    assert [t.source_id for t in terms if t] == ["ad-limit_737", "ad-limit_738", "ad-limit_739"]
    rejected = terms[1]
    assert rejected is not None and rejected.approved is False
    assert rejected.per_unit_contribution == Decimal("11.45")
    assert term_is_current_approved("Next allocation window after the current booking closes.") is False

    # Selection runs per (scope, ad) candidate group, as the evidence arrives.
    ad_101_terms = [t for t in terms if t and t.source_id in ("ad-limit_737", "ad-limit_738")]
    chosen = select_signed_term(ad_101_terms, as_of="2026-07-24")
    assert chosen is not None and chosen.source_id == "ad-limit_737"
    assert chosen.per_unit_contribution == Decimal("9.20")
    assert chosen.reservation_price == Decimal("135")
    ad_102_terms = [t for t in terms if t and t.source_id == "ad-limit_739"]
    chosen2 = select_signed_term(ad_102_terms, as_of="2026-07-24")
    assert chosen2 is not None and chosen2.per_unit_contribution == Decimal("6.30")
    # A term effective after the cutoff is not currently usable either.
    assert select_signed_term([t for t in terms if t and t.source_id == "ad-limit_738"], as_of="2026-07-24") is None


# ---------------------------------------------------------------------------
# NV-3 - signed per-unit contribution
# ---------------------------------------------------------------------------

NV3_CASES = {
    # case: (winner ad, {ad: (units, spend, expected gross, expected net)})
    "case_36": ("ad_09", {"ad_09": (280, "1340.64", "6160", "4819.36"), "ad_11": (224, "1340.64", "5600", "4259.36")}),
    "case_532": ("ad_11", {"ad_09": (240, "1261.56", "4320", "3058.44"), "ad_11": (192, "1261.56", "4800", "3538.44")}),
    "case_44": ("ad_50", {"ad_50": (200, "775.1", "4400", "3624.9"), "ad_51": (160, "775.1", "4000", "3224.9")}),
    "case_569": ("ad_51", {"ad_50": (260, "921.05", "4680", "3758.95"), "ad_51": (208, "921.05", "5200", "4278.95")}),
    "case_158": ("ad_123", {"ad_123": (220, "996.93", "4840", "3843.07"), "ad_124": (176, "996.93", "4400", "3403.07")}),
    "case_296": ("ad_124", {"ad_123": (240, "1090.08", "4320", "3229.92"), "ad_124": (192, "1090.08", "4800", "3709.92")}),
}


def test_nv3_real_cases_gross_spend_net_and_winner_flips() -> None:
    store = DatasetStore()
    for cid, (winner, expected) in NV3_CASES.items():
        req = next(r for r in store.scored_requests if r.case_id == cid)
        parsed = parse_nv3_signed_terms(req.question)
        assert parsed is not None, cid
        effective_on, terms = parsed
        assert effective_on <= req.as_of, cid
        assert set(terms) == set(expected), cid

        ev = build_case_evidence(store, req)
        agg = _agg_lookup(ev)
        results = []
        for ad_id, (units, spend, gross, net) in expected.items():
            a = agg[(a_scope := next(k for k in agg if k[1] == ad_id)[0], ad_id)]
            assert a.total_qualifying_outcomes == units, (cid, ad_id)
            assert Decimal(str(a.total_spend_usd)) == Decimal(spend), (cid, ad_id)
            assert a.secondary_meets_limit is True, (cid, ad_id)
            res = signed_per_unit_net_contribution(
                qualifying_units=a.total_qualifying_outcomes,
                signed_contribution_per_unit=terms[ad_id],
                historical_cohort_spend=a.total_spend_usd,
            )
            assert res.status == "confirmed", (cid, ad_id)
            assert res.components["gross_contribution"] == Decimal(gross), (cid, ad_id)
            assert res.components["historical_cohort_spend"] == Decimal(spend), (cid, ad_id)
            assert res.value == Decimal(net), (cid, ad_id)
            # Nothing subtracted twice: net = gross - spend exactly once.
            assert res.value == res.components["gross_contribution"] - res.components["historical_cohort_spend"]
            assert res.assumptions and "inference" in res.assumptions[0]
            results.append((ad_id, res))

        pick = select_signed_contribution_winner(results)
        assert pick is not None and pick[0] == winner, (cid, pick[0] if pick else None)


def test_nv3_contribution_flip_case_36_vs_case_532() -> None:
    """The winner follows the signed contribution comparison and flips."""
    store = DatasetStore()
    winners = {}
    for cid in ("case_36", "case_532"):
        req = next(r for r in store.scored_requests if r.case_id == cid)
        _, terms = parse_nv3_signed_terms(req.question)
        ev = build_case_evidence(store, req)
        agg = _agg_lookup(ev)
        results = [
            (
                ad_id,
                signed_per_unit_net_contribution(
                    qualifying_units=agg[(scope_id, ad_id)].total_qualifying_outcomes,
                    signed_contribution_per_unit=terms[ad_id],
                    historical_cohort_spend=agg[(scope_id, ad_id)].total_spend_usd,
                ),
            )
            for (scope_id, ad_id) in sorted(agg)
        ]
        pick = select_signed_contribution_winner(results)
        assert pick is not None
        winners[cid] = pick[0]
    assert winners["case_36"] == "ad_09"
    assert winners["case_532"] == "ad_11"
    assert winners["case_36"] != winners["case_532"], "the $22->$18 term change must flip the winner"


# ---------------------------------------------------------------------------
# MC-1 - historical confirmed qualifying outcomes
# ---------------------------------------------------------------------------


def test_mc1_confirmed_counts_only() -> None:
    ok = confirmed_outcome_count(qualifying_outcomes=7, outcome_status="confirmed")
    assert ok.value == Decimal("7") and ok.status == "confirmed"

    zero = confirmed_outcome_count(qualifying_outcomes=0, outcome_status="confirmed")
    assert zero.value == Decimal("0"), "a measured zero stays zero"

    pending = confirmed_outcome_count(qualifying_outcomes=None, outcome_status="pending")
    assert pending.value is None and pending.status == "pending"

    unavailable = confirmed_outcome_count(qualifying_outcomes=None, outcome_status="unavailable")
    assert unavailable.value is None and unavailable.status == "unavailable"

    partial = confirmed_outcome_count(qualifying_outcomes=5, outcome_status="partial_window")
    assert partial.value is None and partial.status == "partial_window", (
        "partial-window evidence is not a confirmed count"
    )


# ---------------------------------------------------------------------------
# MC-2 - projected indivisible bookings
# ---------------------------------------------------------------------------


def test_mc2_projection_rounds_down_to_whole_outcomes() -> None:
    res = projected_indivisible_booking(
        quoted_booking_price=Decimal("131"),
        historical_outcomes=45,
        historical_spend=Decimal("200"),
        secondary_meets_limit=True,
    )
    assert res.components["projected_outcomes"] == 29  # floor(131*45/200) = floor(29.475)
    assert res.value == Decimal("29")
    assert res.status == "projected", "a projection is never reported as confirmed"
    assert res.is_fundable is True

    exact = projected_indivisible_booking(
        quoted_booking_price=Decimal("100"),
        historical_outcomes=20,
        historical_spend=Decimal("100"),
        secondary_meets_limit=True,
    )
    assert exact.value == Decimal("20"), "an exact integer ratio is not rounded down again"

    just_under = projected_indivisible_booking(
        quoted_booking_price=Decimal("62"),
        historical_outcomes=30,
        historical_spend=Decimal("100"),
        secondary_meets_limit=True,
    )
    assert just_under.value == Decimal("18")  # floor(18.6)


def test_mc2_unreliable_projections_are_not_funded() -> None:
    zero_spend = projected_indivisible_booking(
        quoted_booking_price=Decimal("131"),
        historical_outcomes=45,
        historical_spend=Decimal("0"),
        secondary_meets_limit=True,
    )
    assert zero_spend.status == "unavailable" and zero_spend.value is None
    assert zero_spend.is_fundable is False

    missing = projected_indivisible_booking(
        quoted_booking_price=Decimal("131"),
        historical_outcomes=None,
        historical_spend=Decimal("200"),
        secondary_meets_limit=True,
    )
    assert missing.status == "unavailable" and missing.is_fundable is False

    pending = projected_indivisible_booking(
        quoted_booking_price=Decimal("131"),
        historical_outcomes=45,
        historical_spend=Decimal("200"),
        evidence_status="pending",
        secondary_meets_limit=None,
    )
    assert pending.status == "pending" and pending.is_fundable is False

    sec_fail = projected_indivisible_booking(
        quoted_booking_price=Decimal("131"),
        historical_outcomes=45,
        historical_spend=Decimal("200"),
        secondary_meets_limit=False,
    )
    assert sec_fail.value == Decimal("29") and sec_fail.status == "projected"
    assert sec_fail.is_fundable is False, "the settled secondary rate must pass"

    over_cap = projected_indivisible_booking(
        quoted_booking_price=Decimal("150"),
        historical_outcomes=45,
        historical_spend=Decimal("200"),
        secondary_meets_limit=True,
        active_max_spend_usd=Decimal("131"),
    )
    assert over_cap.is_fundable is False, "the signed quote must fit the active cap"


def test_mc2_signed_quote_extraction_rejects_provisional_rows() -> None:
    signed = parse_signed_booking_quote(
        "ad-limit_713",
        "Signed indivisible booking for the next flight: $150 total, one market and ad. "
        "This is the full block price, not a per-arm test fee. Capacity is already "
        "included in the quote. No partial placement.",
        "2026-03-25",
    )
    assert signed is not None
    assert signed.reservation_price == Decimal("150") and signed.approved is True

    provisional = parse_signed_booking_quote(
        "ad-limit_714",
        "Earlier provisional booking quote. The signed quote supersedes it.",
        "2026-03-23",
    )
    assert provisional is None, "provisional quotes are not signed quotes"


# ---------------------------------------------------------------------------
# MC-3 - fixed booking options (case_293 / case_442 fixtures)
# ---------------------------------------------------------------------------


def _starbucks_fixtures():
    """Fixed options transcribed from the case_293/case_442 question text."""
    seattle_video = FixedOption(
        option_id="seattle_video",
        price=Decimal("60"),
        projected_outcomes=12,
        legs=[SpendLeg(market="Seattle", ad_id="ad_13", spend=Decimal("60"))],
        secondary_events=3,
        secondary_exposures=20,
        market_secondary={"Seattle": (3, 20)},
        conflicts_with=["two_market_bundle"],
    )
    boston_text = FixedOption(
        option_id="boston_text",
        price=Decimal("60"),
        projected_outcomes=8,
        legs=[SpendLeg(market="Boston", ad_id="ad_12", spend=Decimal("60"))],
        secondary_events=1,
        secondary_exposures=20,
        market_secondary={"Boston": (1, 20)},
        conflicts_with=["two_market_bundle"],
    )
    bundle = FixedOption(
        option_id="two_market_bundle",
        price=Decimal("100"),
        projected_outcomes=17,
        legs=[
            SpendLeg(market="Seattle", ad_id="ad_13", spend=Decimal("42")),
            SpendLeg(market="Boston", ad_id="ad_12", spend=Decimal("58")),
        ],
        secondary_events=2,
        secondary_exposures=30,
        market_secondary={"Seattle": (1, 12), "Boston": (1, 18)},
        conflicts_with=["seattle_video", "boston_text"],
    )
    return [seattle_video, boston_text, bundle]


def _real_caps_and_question(case_id: str):
    """Scope caps and current ad caps from the real SQLite records."""
    store = DatasetStore()
    req = next(r for r in store.scored_requests if r.case_id == case_id)
    caps = []
    for scope in store.scopes_by_case[case_id]:
        if scope.max_spend_usd is not None:
            caps.append(
                SpendCap(market=scope.region, max_spend=D(scope.max_spend_usd), source_id=scope.scope_id)
            )
        for (sid, ad_id), limit_rows in store.ad_limits_by_pair.items():
            if sid != scope.scope_id:
                continue
            resolved = resolve_ad_limits(
                limit_rows, as_of=req.as_of, decision_deadline=req.decision_deadline
            )
            if resolved and resolved.ad_max_spend_usd is not None:
                caps.append(
                    SpendCap(
                        market=scope.region,
                        ad_id=ad_id,
                        max_spend=D(resolved.ad_max_spend_usd),
                        source_id=resolved.active_limit.limit_id if resolved.active_limit else "",
                    )
                )
    return req, caps


def test_mc3_fixture_numbers_match_the_real_questions() -> None:
    """The fixtures are transcriptions of the real question text, not invented."""
    store = DatasetStore()
    q293 = next(r for r in store.scored_requests if r.case_id == "case_293").question
    q442 = next(r for r in store.scored_requests if r.case_id == "case_442").question
    for q in (q293, q442):
        assert "spend $60 on ad_13 in Seattle for 12 qualifying orders from 20 installs with 3 expected uninstalls" in q
        assert "spend $60 on ad_12 in Boston for 8 qualifying orders from 20 installs with 1 expected uninstall" in q
        assert "spend $42 on Seattle ad_13 for 10 qualifying orders and $58 on Boston ad_12 for 7" in q
        assert "1 uninstall from 12 Seattle installs and 1 from 18 Boston installs" in q
        assert "Buy each option at most once" in q
        assert "The bundle overlaps both standalone buys" in q
        assert "cannot be prorated" in q
    assert "account-wide 10% rate" in q293
    assert "12% uninstall cap in every funded market" in q442


def test_mc3_case_293_both_standalones_win_at_exact_equality() -> None:
    req, caps = _real_caps_and_question("case_293")
    # Real caps: Seattle scope $80, Boston scope $64, ad_13 active cap $62.
    scope_caps = {c.market: c.max_spend for c in caps if c.ad_id is None}
    ad_caps = {(c.market, c.ad_id): c.max_spend for c in caps if c.ad_id is not None}
    assert scope_caps == {"Seattle": Decimal("80"), "Boston": Decimal("64")}
    assert ad_caps[("Seattle", "ad_13")] == Decimal("62")
    assert ("Boston", "ad_12") not in ad_caps

    constraints = OptionConstraints(
        budget=D(req.budget_usd),
        caps=caps,
        secondary_operator=req.secondary_operator,
        secondary_limit_pct=D(req.secondary_limit_pct),
    )
    result = evaluate_fixed_options(_starbucks_fixtures(), constraints)

    by_ids = {tuple(e.option_ids): e for e in result.evaluations}
    both = by_ids[("boston_text", "seattle_video")]
    assert both.is_valid, both.invalid_reasons
    assert both.combined_events == 4 and both.combined_exposures == 40
    assert both.combined_rate_pct == Decimal("10.00"), "4/40 = 10.0% exactly"
    assert both.combined_meets_limit is True, "exact equality passes under <="
    assert both.total_price == Decimal("120") and both.unallocated_budget == Decimal("0")

    assert by_ids[("seattle_video",)].is_valid is False, "3/20 = 15% > 10% account-wide"
    assert by_ids[("seattle_video", "two_market_bundle")].is_valid is False, "overlap"
    assert by_ids[("boston_text", "two_market_bundle")].is_valid is False, "overlap"

    assert result.best is not None
    assert set(result.best.option_ids) == {"seattle_video", "boston_text"}
    assert result.best.projected_outcomes == 20
    assert result.best.total_price == Decimal("120")


def test_mc3_case_442_per_market_cap_forces_the_bundle() -> None:
    req, caps = _real_caps_and_question("case_442")
    constraints = OptionConstraints(
        budget=D(req.budget_usd),
        caps=caps,
        secondary_operator=req.secondary_operator,
        secondary_limit_pct=D(req.secondary_limit_pct),
        per_market_operator="<=",
        per_market_limit_pct=Decimal("12"),
    )
    result = evaluate_fixed_options(_starbucks_fixtures(), constraints)

    by_ids = {tuple(e.option_ids): e for e in result.evaluations}
    both = by_ids[("boston_text", "seattle_video")]
    assert both.is_valid is False, "Seattle is at 3/20 = 15% > 12% per-market cap"
    assert any("Seattle" in r and "12" in r for r in both.invalid_reasons)
    assert both.combined_meets_limit is True, "combined 4/40 still meets 10%; the market cap is the binding rule"

    assert by_ids[("seattle_video",)].is_valid is False, "15% > 12% and > 10%"

    bundle = by_ids[("two_market_bundle",)]
    assert bundle.is_valid, bundle.invalid_reasons
    assert bundle.per_market_rates_pct["Seattle"] == Decimal("8.33")  # 1/12
    assert bundle.per_market_rates_pct["Boston"] == Decimal("5.56")  # 1/18
    assert bundle.combined_rate_pct == Decimal("6.67")  # 2/30
    assert bundle.total_price == Decimal("100") and bundle.unallocated_budget == Decimal("20")

    assert result.best is not None
    assert result.best.option_ids == ["two_market_bundle"]
    assert result.best.projected_outcomes == 17
    assert result.best.total_price == Decimal("100")
