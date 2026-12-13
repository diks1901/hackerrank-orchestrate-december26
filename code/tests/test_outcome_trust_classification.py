"""Regression-test inventory for outcome measurement trust classification.

Every distinct measurement_definition string in the real outcome database is
classified here against the documented inventory (category, trust tier,
expected status, contribution to the qualifying outcome metric). The category
matchers below are written from the published inventory using exact strings and
distinctive prefixes, independently of the marker tuples used in evidence.py,
so the two must agree on every row. Semantic tests pin the documented
precedence rules on real record IDs and on synthetic rows carrying the real
measurement strings.
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from data_loader import DatasetStore
from evidence import (
    _roll_up_outcomes,
    classify_outcome_measurement,
    resolve_outcome_reports,
)
from schemas import OutcomeReport, ResolvedOutcome

OUTCOME_DB = CODE_DIR.parent / "dataset" / "outcome_reports.sqlite"

# category -> (trust tier, expected status, can contribute to qualifying outcome)
CATEGORY_EXPECTATIONS: dict[str, tuple[int, str, bool]] = {
    "ordinary_settled": (2, "confirmed", True),
    "signed_final": (3, "confirmed", True),
    "open_review_pending": (2, "pending", False),
    "migration_pending": (2, "pending", False),
    "dashboard_placeholder": (1, "unavailable", False),
    "operational_dashboard_export": (1, "unavailable", False),
    "provisional_draft": (1, "unavailable", False),
    "planning_deck_attribution": (1, "unavailable", False),
    "incomplete_final_day": (2, "partial_window", False),
    "partial_export": (2, "partial_window", False),
    "old_dash_denominator_partial": (2, "partial_window", False),
    "old_dash_numerator_ordinary": (2, "confirmed", False),
}

# Representative exact strings that must exist in the database.
REPRESENTATIVE_STRINGS: dict[str, str] = {
    "signed_final": "Final unique qualifying outcomes after reconciliation.",
    "open_review_pending": "Qualification review still open for this cohort.",
    "migration_pending": (
        "First verified campaign publication per eligible marketer. "
        "Migration reconciliation pending."
    ),
    "dashboard_placeholder": (
        "Dashboard placeholder. The signed qualifying outcome report controls the decision."
    ),
    "operational_dashboard_export": (
        "Operational dashboard export. Rolling 14-day request submissions at refresh "
        "time. Includes repeated household submissions and pending model checks."
    ),
    "provisional_draft": (
        "Provisional browser-session completions. Previews and migrated drafts may "
        "appear more than once."
    ),
    "planning_deck_attribution": (
        "Planning deck labels this result as ad_97 across two delivery records. This "
        "is a planning attribution. Confirm the served creative and qualifying count "
        "in the delivery and outcome reports."
    ),
    "incomplete_final_day": (
        "Session denominator for this dashboard. The final day is incomplete."
    ),
    "partial_export": (
        "Engaged sessions. The final day is a partial export. "
        "Reporting window 2026-11-12 through 2026-11-18."
    ),
    "old_dash_denominator_partial": (
        "Denominator for the old dashboard engagement rate. The export covers one "
        "complete day and only the first six hours of the following day."
    ),
    "old_dash_numerator_ordinary": (
        "Numerator for the old dashboard engagement rate. A session counted after "
        "10 seconds on the page."
    ),
}


def _category(defn: str | None) -> str:
    """Test-side category assignment from the published inventory."""
    if defn is None:
        return "ordinary_settled"
    if defn.startswith("Planning deck labels this result as ad_"):
        return "planning_deck_attribution"
    if defn == REPRESENTATIVE_STRINGS["dashboard_placeholder"]:
        return "dashboard_placeholder"
    if defn.startswith("Operational dashboard export."):
        return "operational_dashboard_export"
    if defn.startswith("Provisional browser-session completions."):
        return "provisional_draft"
    if defn == "Qualification review still open for this cohort.":
        return "open_review_pending"
    if defn.startswith("First verified campaign publication per eligible marketer."):
        return "migration_pending"
    if defn == "Session denominator for this dashboard. The final day is incomplete.":
        return "incomplete_final_day"
    if defn.startswith("Engaged sessions. The final day is a partial export."):
        return "partial_export"
    if defn.startswith("Denominator for the old dashboard engagement rate."):
        return "old_dash_denominator_partial"
    if defn.startswith("Numerator for the old dashboard engagement rate."):
        return "old_dash_numerator_ordinary"
    if defn.startswith("Final unique qualifying outcomes"):
        return "signed_final"
    if defn.startswith("Final attributed outcome for the randomized placement pilot."):
        return "signed_final"
    if defn.startswith("Signed "):
        return "signed_final"
    if defn.startswith("Reconciled unique qualifying sandbox publications"):
        return "signed_final"
    return "ordinary_settled"


# Phrases that indicate a trust-relevant category; none may appear in the
# unexamined residual, so a new trust phrase in the data forces an explicit
# inventory update instead of silently classifying as ordinary settled.
# Word boundaries keep ordinary words like "assigned" from matching "signed".
_TRUST_PATTERNS = (
    r"\bdashboard\b",
    r"\bplaceholder\b",
    r"\bplanning\b",
    r"\bprovisional\b",
    r"\bpartial\b",
    r"\bincomplete\b",
    r"\bpending\b",
    r"\bsigned\b",
    r"\bfinal\b",
    r"reconcil",
    r"six hours",
    r"\bexport\b",
    r"\bmigration\b",
    r"\bdeck\b",
    r"\battribution\b",
)


def _load_db_rows() -> list[tuple[str | None, bool]]:
    """Distinct (measurement_definition, count is NULL) pairs from the database."""
    conn = sqlite3.connect(f"file:{OUTCOME_DB}?mode=ro", uri=True)
    try:
        rows = conn.execute(
            "SELECT DISTINCT measurement_definition, count IS NULL FROM outcome_reports"
        ).fetchall()
    finally:
        conn.close()
    return [(r[0], bool(r[1])) for r in rows]


def test_trust_inventory_covers_every_distinct_measurement_definition() -> None:
    pairs = _load_db_rows()
    assert len(pairs) >= 100, "inventory scan must actually read the database"
    seen_categories: set[str] = set()
    for defn, count_is_null in pairs:
        cat = _category(defn)
        seen_categories.add(cat)
        tier, status, _ = CATEGORY_EXPECTATIONS[cat]
        # A measured value (including a measured zero) uses count=0; a NULL
        # count stays None. Classification must not confuse the two.
        report = OutcomeReport(
            report_id="r",
            delivery_id="d",
            event="ev",
            stage="outcome",
            count=None if count_is_null else 0,
            reported_on="2026-01-01",
            measurement_definition=defn,
        )
        got_tier, got_status = classify_outcome_measurement(report)
        assert (got_tier, got_status) == (tier, status), (
            f"category {cat}: {defn!r} (count_is_null={count_is_null}) -> "
            f"({got_tier}, {got_status}), expected ({tier}, {status})"
        )
    # Every documented category is exercised by the real data.
    assert seen_categories == set(CATEGORY_EXPECTATIONS), (
        f"category coverage mismatch: {seen_categories}"
    )


def test_representative_strings_exist_in_database() -> None:
    pairs = _load_db_rows()
    defs = {d for d, _ in pairs}
    for cat, text in REPRESENTATIVE_STRINGS.items():
        assert text in defs, f"representative string for {cat} missing from database: {text!r}"


def test_residual_ordinary_strings_carry_no_trust_keywords() -> None:
    """Anything unexamined must not contain a trust phrase (explicit inventory)."""
    import re

    for defn, _ in _load_db_rows():
        if _category(defn) != "ordinary_settled":
            continue
        low = (defn or "").lower()
        hits = [p for p in _TRUST_PATTERNS if re.search(p, low)]
        assert not hits, f"unclassified trust phrase {hits} in ordinary string {defn!r}"


def test_dashboard_placeholder_does_not_override_signed_outcome() -> None:
    """A placeholder (even newer) never overrides a signed qualifying outcome."""
    signed_text = "Signed review replacing the cumulative snapshot."
    placeholder_text = REPRESENTATIVE_STRINGS["dashboard_placeholder"]
    reports = [
        OutcomeReport(
            report_id="r_signed",
            delivery_id="d1",
            event="ev",
            stage="outcome",
            count=13,
            reported_on="2026-01-28",
            measurement_definition=signed_text,
        ),
        OutcomeReport(
            report_id="r_placeholder",
            delivery_id="d1",
            event="ev",
            stage="outcome",
            count=27,
            reported_on="2026-01-29",
            measurement_definition=placeholder_text,
        ),
    ]
    primary, _ = resolve_outcome_reports(
        reports, success_event="ev", as_of="2026-01-30", decision_deadline="2026-02-05"
    )
    assert primary is not None
    assert primary.report_id == "r_signed"
    assert primary.count == 13
    assert primary.status == "confirmed"
    assert "r_placeholder" in primary.superseded_report_ids


def test_operational_export_never_a_confirmed_qualifying_outcome() -> None:
    """Alone in its group, an operational export resolves as unavailable."""
    reports = [
        OutcomeReport(
            report_id="r_export",
            delivery_id="d1",
            event="ev",
            stage="outcome",
            count=27,
            reported_on="2026-01-29",
            measurement_definition=REPRESENTATIVE_STRINGS["operational_dashboard_export"],
        ),
    ]
    primary, _ = resolve_outcome_reports(
        reports, success_event="ev", as_of="2026-01-30", decision_deadline="2026-02-05"
    )
    assert primary is not None
    assert primary.report_id == "r_export"
    assert primary.count == 27, "original record is preserved"
    assert primary.status == "unavailable"

    # Real delivery_923 rows: at as_of 2026-01-29 the later operational export
    # (count 27) must not override the signed seven-day reconciliation (23).
    store = DatasetStore()
    rows = [
        r
        for r in store.outcome_reports_by_delivery["delivery_923"]
        if r.event == "confirmed_eligible_kit_request" and r.stage == "outcome"
    ]
    primary, _ = resolve_outcome_reports(
        rows,
        success_event="confirmed_eligible_kit_request",
        as_of="2026-01-29",
        decision_deadline="2026-02-05",
    )
    assert primary is not None
    assert primary.report_id == "outcome-report_1879"
    assert primary.count == 23
    assert primary.status == "confirmed"
    assert "outcome-report_5212" in primary.superseded_report_ids

    # Real delivery_1061 rows: the export (2026-01-29, count 27) is the newest
    # snapshot, yet the signed review (2026-01-28, count 13) controls.
    rows = [
        r
        for r in store.outcome_reports_by_delivery["delivery_1061"]
        if r.event == "confirmed_eligible_kit_request" and r.stage == "outcome"
    ]
    primary, _ = resolve_outcome_reports(
        rows,
        success_event="confirmed_eligible_kit_request",
        as_of="2026-01-29",
        decision_deadline="2026-02-05",
    )
    assert primary is not None
    assert primary.report_id == "outcome-report_2200"
    assert primary.count == 13
    assert "outcome-report_5211" in primary.superseded_report_ids


def test_partial_window_evidence_never_silently_confirmed() -> None:
    for text in (
        REPRESENTATIVE_STRINGS["incomplete_final_day"],
        REPRESENTATIVE_STRINGS["partial_export"],
        REPRESENTATIVE_STRINGS["old_dash_denominator_partial"],
    ):
        report = OutcomeReport(
            report_id="r",
            delivery_id="d",
            event="ev",
            stage="funnel",
            count=100,
            reported_on="2026-01-01",
            measurement_definition=text,
        )
        assert classify_outcome_measurement(report) == (2, "partial_window"), text

    partial = ResolvedOutcome(
        report_id="p",
        event="ev",
        stage="outcome",
        count=4,
        reported_on="2026-01-01",
        status="partial_window",
    )
    confirmed = ResolvedOutcome(
        report_id="c",
        event="ev",
        stage="outcome",
        count=6,
        reported_on="2026-01-01",
        status="confirmed",
    )
    assert _roll_up_outcomes([partial]) == (4, "partial_window")
    assert _roll_up_outcomes([partial, confirmed]) == (10, "partial_window")


def test_planning_deck_attribution_is_not_a_confirmed_qualifying_outcome() -> None:
    report = OutcomeReport(
        report_id="r_plan",
        delivery_id="d",
        event="ev",
        stage="funnel",
        count=5,
        reported_on="2026-01-01",
        measurement_definition=REPRESENTATIVE_STRINGS["planning_deck_attribution"],
    )
    tier, status = classify_outcome_measurement(report)
    assert (tier, status) == (1, "unavailable")
    # The record is preserved in funnel semantics and can never resolve as the
    # qualifying outcome (stage stays funnel; status stays unavailable).
    primary, funnel = resolve_outcome_reports(
        [report], success_event="ev", as_of="2026-01-02", decision_deadline="2026-01-10"
    )
    assert primary is None
    assert [f.report_id for f in funnel] == ["r_plan"]
    assert funnel[0].count == 5
    assert funnel[0].status == "unavailable"


def test_measured_zero_and_null_are_not_confused() -> None:
    zero = OutcomeReport(
        report_id="r_zero",
        delivery_id="d",
        event="ev",
        stage="outcome",
        count=0,
        reported_on="2026-01-01",
        measurement_definition=None,
    )
    assert classify_outcome_measurement(zero) == (2, "confirmed")
    primary, _ = resolve_outcome_reports(
        [zero], success_event="ev", as_of="2026-01-02", decision_deadline="2026-01-10"
    )
    assert primary is not None
    assert primary.count == 0, "a measured zero must stay zero"
    assert primary.status == "confirmed"
    assert _roll_up_outcomes([primary]) == (0, "confirmed")

    null = OutcomeReport(
        report_id="r_null",
        delivery_id="d",
        event="ev",
        stage="outcome",
        count=None,
        reported_on="2026-01-01",
        measurement_definition=None,
    )
    assert classify_outcome_measurement(null) == (2, "pending")
    primary, _ = resolve_outcome_reports(
        [null], success_event="ev", as_of="2026-01-02", decision_deadline="2026-01-10"
    )
    assert primary is not None
    assert primary.count is None, "a null count must stay null"
    assert primary.status == "pending"
    assert _roll_up_outcomes([primary]) == (None, "pending")


def test_migration_pending_then_reconciled_on_real_delivery() -> None:
    """Real delivery_698 snapshot sequence: pending -> reconciled."""
    store = DatasetStore()
    rows = [
        r
        for r in store.outcome_reports_by_delivery["delivery_698"]
        if r.event == "verified_first_sandbox_campaign_published" and r.stage == "outcome"
    ]
    pending_first, _ = resolve_outcome_reports(
        rows,
        success_event="verified_first_sandbox_campaign_published",
        as_of="2026-08-28",
        decision_deadline="2026-09-15",
    )
    assert pending_first is not None
    assert pending_first.report_id == "outcome-report_5213"
    assert pending_first.count is None
    assert pending_first.status == "pending"
    assert pending_first.settles_on == "2026-09-01"

    settled, _ = resolve_outcome_reports(
        rows,
        success_event="verified_first_sandbox_campaign_published",
        as_of="2026-09-01",
        decision_deadline="2026-09-15",
    )
    assert settled is not None
    assert settled.report_id == "outcome-report_5214"
    assert settled.count == 17
    assert settled.status == "confirmed"
    assert "outcome-report_5213" in settled.superseded_report_ids


def test_funnel_and_qualifying_outcome_semantics_stay_distinct() -> None:
    """A funnel record never becomes the qualifying outcome, even with signed wording."""
    reports = [
        OutcomeReport(
            report_id="r_funnel_signed",
            delivery_id="d1",
            event="ev",
            stage="funnel",
            count=40,
            reported_on="2026-01-28",
            measurement_definition="Signed review replacing the cumulative snapshot.",
        ),
        OutcomeReport(
            report_id="r_outcome_plain",
            delivery_id="d1",
            event="ev",
            stage="outcome",
            count=7,
            reported_on="2026-01-27",
            measurement_definition=None,
        ),
    ]
    primary, funnel = resolve_outcome_reports(
        reports, success_event="ev", as_of="2026-01-30", decision_deadline="2026-02-05"
    )
    assert primary is not None
    assert primary.report_id == "r_outcome_plain"
    assert [f.report_id for f in funnel] == ["r_funnel_signed"]
    assert funnel[0].count == 40


def test_roll_up_status_precedence() -> None:
    """pending > unavailable/missing; unavailable counts never leak into totals."""
    pending = ResolvedOutcome(
        report_id="p", event="ev", stage="outcome", count=None,
        reported_on="2026-01-01", status="pending",
    )
    unavailable = ResolvedOutcome(
        report_id="u", event="ev", stage="outcome", count=27,
        reported_on="2026-01-01", status="unavailable",
    )
    confirmed = ResolvedOutcome(
        report_id="c", event="ev", stage="outcome", count=6,
        reported_on="2026-01-01", status="confirmed",
    )
    assert _roll_up_outcomes([pending, unavailable]) == (None, "pending")
    assert _roll_up_outcomes([unavailable, confirmed]) == (None, "unavailable")
    assert _roll_up_outcomes([None, confirmed]) == (None, "unavailable")
    assert _roll_up_outcomes([confirmed, confirmed]) == (12, "confirmed")
