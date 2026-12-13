"""Deterministic economics for marketing plan decisions.

This module implements the financial archetypes of the challenge as pure,
independently testable calculations:

- NV-1: historical net value (confirmed outcomes x value - observed spend).
- NV-2: reservation with incentive (whole-outcome projection, one block).
- NV-3: signed per-unit contribution (gross / spend / net preserved separately;
  the net reporting formula is a documented Phase 3 inference, not official).
- MC-1: historical confirmed qualifying outcome counts.
- MC-2: projected indivisible bookings (whole-outcome projection, one block).
- MC-3: fixed booking options (generic combination evaluator).

Engineering rules enforced here:

- Monetary arithmetic uses ``decimal.Decimal`` only.
- Floor rounding is used only where the official question explicitly requires
  whole-outcome projection (NV-2 and MC-2 wording: "round down"/"Round the
  projected count down to a whole outcome").
- A ratio is never computed with a zero denominator.
- Status semantics match the evidence engine: ``confirmed``, ``pending``,
  ``unavailable`` and ``projected``. Missing numbers stay ``None``; measured
  zeros stay ``0``.
- Every calculation returns a structured result with inputs, outputs, status
  and an explanation string; formulas are recorded verbatim.
- All functions here are deterministic. No LLM performs arithmetic or decides
  financial eligibility anywhere in this pipeline.
- No production rule references a case id; real cases appear only as test
  fixtures in code/tests/test_economics.py.
"""

from __future__ import annotations

import re
from decimal import Decimal, ROUND_FLOOR
from itertools import combinations
from typing import Iterable

from pydantic import BaseModel, Field

from schemas import MetricStatus

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def D(value: int | float | str | Decimal | None) -> Decimal | None:
    """Convert to Decimal without binary-float contamination (None stays None)."""
    if value is None:
        return None
    if isinstance(value, Decimal):
        return value
    return Decimal(str(value))


def _require(value: Decimal | None, name: str) -> Decimal:
    if value is None:
        raise ValueError(f"{name} is required but missing")
    return value


def floor_ratio(numerator: Decimal, denominator: Decimal) -> int:
    """floor(numerator / denominator) for whole-outcome projections.

    Never computes a ratio with a zero (or negative) denominator: callers must
    validate the denominator first (see the projection functions).
    """
    if denominator <= 0:
        raise ValueError("denominator must be positive to compute a ratio")
    return int((numerator / denominator).to_integral_value(rounding=ROUND_FLOOR))


# ---------------------------------------------------------------------------
# Structured results
# ---------------------------------------------------------------------------


class EconomicsResult(BaseModel):
    """One deterministic economic calculation with full audit detail."""

    archetype: str
    status: MetricStatus
    unit: str
    value: Decimal | None = None
    components: dict[str, Decimal | int | None] = Field(default_factory=dict)
    inputs: dict[str, Decimal | int | str | None] = Field(default_factory=dict)
    formula: str = ""
    explanation: str = ""
    assumptions: list[str] = Field(default_factory=list)
    is_fundable: bool | None = None


class SignedTerm(BaseModel):
    """One signed finance/booking term, as extracted from a record or question."""

    source_id: str
    effective_on: str
    approved: bool = True
    reservation_price: Decimal | None = None
    per_unit_contribution: Decimal | None = None
    note: str = ""


# ---------------------------------------------------------------------------
# NV-1 - historical net value
# ---------------------------------------------------------------------------

NV1_FORMULA = "net_value = confirmed_qualifying_outcomes * outcome_value_usd - observed_spend_usd"


def historical_net_value(
    *,
    qualifying_outcomes: int | None,
    outcome_value_usd: Decimal | int | float | str | None,
    observed_spend_usd: Decimal | int | float | str,
    outcome_status: MetricStatus = "confirmed",
) -> EconomicsResult:
    """NV-1: historical net value from confirmed qualifying outcomes only.

    - Only confirmed qualifying outcomes contribute; ``pending`` and
      ``unavailable`` evidence yields no value (status preserved).
    - A measured zero outcome count is a valid input: value = -spend.
    - Missing outcome value or counts are never replaced by zero.
    """
    value = D(outcome_value_usd)
    spend = D(observed_spend_usd)
    assert spend is not None
    inputs = {
        "qualifying_outcomes": qualifying_outcomes,
        "outcome_value_usd": value,
        "observed_spend_usd": spend,
        "evidence_status": outcome_status,
    }
    if outcome_status == "pending" or (qualifying_outcomes is None and outcome_status == "pending"):
        return EconomicsResult(
            archetype="nv1_historical_net_value",
            status="pending",
            unit="USD",
            value=None,
            inputs=inputs,
            formula=NV1_FORMULA,
            explanation="Outcome evidence is pending settlement; no net value can be confirmed yet.",
        )
    if qualifying_outcomes is None or outcome_status in ("unavailable",):
        return EconomicsResult(
            archetype="nv1_historical_net_value",
            status="unavailable",
            unit="USD",
            value=None,
            inputs=inputs,
            formula=NV1_FORMULA,
            explanation="Qualifying outcome count is unavailable; missing numbers are not treated as zero.",
        )
    if value is None:
        return EconomicsResult(
            archetype="nv1_historical_net_value",
            status="unavailable",
            unit="USD",
            value=None,
            inputs=inputs,
            formula=NV1_FORMULA,
            explanation="outcome_value_usd is missing; missing numbers are not treated as zero.",
        )
    net = (Decimal(qualifying_outcomes) * value) - spend
    status: MetricStatus = "confirmed" if outcome_status == "confirmed" else outcome_status
    return EconomicsResult(
        archetype="nv1_historical_net_value",
        status=status,
        unit="USD",
        value=net,
        components={
            "qualifying_outcomes": qualifying_outcomes,
            "gross_value": Decimal(qualifying_outcomes) * value,
            "observed_spend_usd": spend,
            "net_value": net,
        },
        inputs=inputs,
        formula=NV1_FORMULA,
        explanation=(
            f"{qualifying_outcomes} confirmed qualifying outcomes x ${value} - "
            f"${spend} observed spend = ${net}."
        ),
    )


# ---------------------------------------------------------------------------
# NV-2 - reservation with incentive
# ---------------------------------------------------------------------------

NV2_FORMULA = (
    "projected_outcomes = floor(reservation_price * historical_outcomes / historical_spend); "
    "net_value = projected_outcomes * (signed_contribution - incentive_cost_per_unit) - reservation_price"
)


def reservation_net_value(
    *,
    reservation_price: Decimal | int | float | str,
    historical_outcomes: int | None,
    historical_spend: Decimal | int | float | str | None,
    signed_contribution_per_unit: Decimal | int | float | str | None,
    incentive_cost_per_unit: Decimal | int | float | str | None,
    evidence_status: MetricStatus = "confirmed",
    secondary_status: MetricStatus = "confirmed",
    secondary_meets_limit: bool | None = None,
) -> EconomicsResult:
    """NV-2: projected net value of one complete reservation block.

    - projected_outcomes = floor(price * outcomes / spend) (question wording:
      "project whole qualifying outcomes ... and rounding down").
    - net = projected * (contribution - incentive) - price. The signed
      contribution is stated BEFORE incentives, so the incentive is subtracted
      exactly once per projected unit, and the price exactly once.
    - At most one complete block is ever evaluated here; blocks are never
      prorated or stacked (the caller may pick at most one block).
    - Zero/non-positive spend, missing history or missing terms yield
      ``unavailable``; pending evidence yields ``pending``.
    - The projected value is reported with status ``projected`` and is fundable
      only when net > 0 and the settled historical secondary rate passes.
    """
    price = _require(D(reservation_price), "reservation_price")
    outcomes = historical_outcomes
    spend = D(historical_spend)
    contrib = D(signed_contribution_per_unit)
    incentive = D(incentive_cost_per_unit)
    inputs = {
        "reservation_price": price,
        "historical_outcomes": outcomes,
        "historical_spend": spend,
        "signed_contribution_per_unit": contrib,
        "incentive_cost_per_unit": incentive,
        "evidence_status": evidence_status,
        "secondary_status": secondary_status,
        "secondary_meets_limit": secondary_meets_limit,
    }

    if evidence_status == "pending" or secondary_status == "pending":
        return EconomicsResult(
            archetype="nv2_reservation_net_value",
            status="pending",
            unit="USD",
            value=None,
            inputs=inputs,
            formula=NV2_FORMULA,
            explanation="Historical or secondary evidence is pending settlement; the projection cannot be settled yet.",
            is_fundable=False,
        )
    if outcomes is None or spend is None or contrib is None or incentive is None:
        return EconomicsResult(
            archetype="nv2_reservation_net_value",
            status="unavailable",
            unit="USD",
            value=None,
            inputs=inputs,
            formula=NV2_FORMULA,
            explanation="Missing history or signed terms; missing numbers are not treated as zero.",
            is_fundable=False,
        )
    if spend <= 0:
        return EconomicsResult(
            archetype="nv2_reservation_net_value",
            status="unavailable",
            unit="USD",
            value=None,
            inputs=inputs,
            formula=NV2_FORMULA,
            explanation="Historical spend is zero or negative; a ratio with a zero denominator is never computed.",
            is_fundable=False,
        )

    projected = floor_ratio(price * Decimal(outcomes), spend)
    net_per_unit = contrib - incentive
    total_contribution = Decimal(projected) * contrib
    total_incentive = Decimal(projected) * incentive
    net = total_contribution - total_incentive - price
    secondary_settled = secondary_status == "confirmed"
    fundable = bool(net > 0 and secondary_settled and secondary_meets_limit is True)
    return EconomicsResult(
        archetype="nv2_reservation_net_value",
        status="projected",
        unit="USD",
        value=net,
        components={
            "projected_outcomes": projected,
            "contribution_per_unit": contrib,
            "incentive_per_unit": incentive,
            "net_contribution_per_unit": net_per_unit,
            "total_contribution": total_contribution,
            "total_incentive": total_incentive,
            "reservation_price": price,
            "net_value": net,
        },
        inputs=inputs,
        formula=NV2_FORMULA,
        explanation=(
            f"floor(${price} x {outcomes} / ${spend}) = {projected} projected outcomes; "
            f"{projected} x (${contrib} - ${incentive}) - ${price} = ${net}."
        ),
        is_fundable=fundable,
    )


def select_reservation_block(
    candidates: Iterable[tuple[str, EconomicsResult]],
) -> tuple[str, EconomicsResult] | None:
    """Pick at most one complete reservation block: the highest positive net value.

    Blocks with non-positive net value, unsettled/unavailable evidence, or a
    failing settled secondary rate are never funded. The result is at most ONE
    block (or None), never a prorated or stacked combination.
    """
    fundable = [
        (cid, res)
        for cid, res in candidates
        if res.is_fundable is True and res.value is not None and res.value > 0
    ]
    if not fundable:
        return None
    fundable.sort(key=lambda kv: (-kv[1].value, kv[0]))
    return fundable[0]


# ---------------------------------------------------------------------------
# Signed term selection and deterministic text extraction
# ---------------------------------------------------------------------------

_REJECT_TERM_MARKERS = (
    "not approved",
    "next-cycle",
    "next cycle",
    "next allocation window",
    "provisional",
)


def term_is_current_approved(reason: str) -> bool:
    """False for next-cycle, provisional or explicitly unapproved revisions."""
    low = reason.lower()
    return not any(marker in low for marker in _REJECT_TERM_MARKERS)


def select_signed_term(terms: list[SignedTerm], *, as_of: str) -> SignedTerm | None:
    """Select the currently approved signed term effective on or before as_of.

    Rejects unapproved and next-cycle revisions and any term whose effective
    date falls after the evidence cutoff. Ties resolve deterministically by
    (effective_on, source_id).
    """
    usable = [
        t
        for t in terms
        if t.approved and t.effective_on <= as_of and t.per_unit_contribution is not None
    ]
    if not usable:
        return None
    usable.sort(key=lambda t: (t.effective_on, t.source_id))
    return usable[-1]


_FINANCE_TERM_RE = re.compile(
    r"Signed account finance terms for this full \$(?P<price>[\d.]+) booking\.\s*"
    r"Contribution is \$(?P<per_unit>[\d.]+) per qualifying order",
    re.IGNORECASE,
)

# Revision-style rows carry only a contribution amount; they are parsed as
# candidates so the approval check can reject them explicitly.
_FINANCE_REVISION_RE = re.compile(
    r"finance revision: contribution \$(?P<per_unit>[\d.]+) before incentive",
    re.IGNORECASE,
)


def parse_signed_finance_term(source_id: str, reason: str, effective_on: str) -> SignedTerm | None:
    """Extract one finance term candidate from an ad-limit reason string.

    Returns the signed-account term when present, otherwise a revision
    candidate. Whether the term may be used is decided by the ``approved``
    flag (see term_is_current_approved) and the effective-date check in
    select_signed_term - never silently.
    """
    match = _FINANCE_TERM_RE.search(reason)
    if match:
        return SignedTerm(
            source_id=source_id,
            effective_on=effective_on,
            approved=term_is_current_approved(reason),
            reservation_price=Decimal(match.group("price")),
            per_unit_contribution=Decimal(match.group("per_unit")),
            note=reason,
        )
    revision = _FINANCE_REVISION_RE.search(reason)
    if revision:
        return SignedTerm(
            source_id=source_id,
            effective_on=effective_on,
            approved=term_is_current_approved(reason),
            reservation_price=None,
            per_unit_contribution=Decimal(revision.group("per_unit")),
            note=reason,
        )
    return None


# ---------------------------------------------------------------------------
# NV-3 - signed per-unit contribution
# ---------------------------------------------------------------------------

NV3_FORMULA = (
    "gross_contribution = qualifying_units * signed_contribution_per_unit; "
    "net_contribution = gross_contribution - historical_cohort_spend"
)
NV3_ASSUMPTION = (
    "Reported net value = gross contribution - historical cohort spend is the "
    "documented Phase 3 inference; the exact reported-value formula is not "
    "confirmed official. Gross contribution and historical spend are preserved "
    "separately so the evaluator can audit alternative formulas."
)


def signed_per_unit_net_contribution(
    *,
    qualifying_units: int | None,
    signed_contribution_per_unit: Decimal | int | float | str | None,
    historical_cohort_spend: Decimal | int | float | str | None,
    outcome_status: MetricStatus = "confirmed",
) -> EconomicsResult:
    """NV-3: contribution from retained eligible units under signed per-unit terms.

    Preserves gross contribution, historical cohort spend and the resulting net
    value as separate components; nothing is subtracted twice.
    """
    units = qualifying_units
    per_unit = D(signed_contribution_per_unit)
    spend = D(historical_cohort_spend)
    inputs = {
        "qualifying_units": units,
        "signed_contribution_per_unit": per_unit,
        "historical_cohort_spend": spend,
        "evidence_status": outcome_status,
    }
    if outcome_status == "pending":
        return EconomicsResult(
            archetype="nv3_signed_per_unit_contribution",
            status="pending",
            unit="USD",
            value=None,
            inputs=inputs,
            formula=NV3_FORMULA,
            assumptions=[NV3_ASSUMPTION],
            explanation="Qualifying unit evidence is pending settlement.",
        )
    if units is None or per_unit is None or spend is None:
        return EconomicsResult(
            archetype="nv3_signed_per_unit_contribution",
            status="unavailable",
            unit="USD",
            value=None,
            inputs=inputs,
            formula=NV3_FORMULA,
            assumptions=[NV3_ASSUMPTION],
            explanation="Missing units, signed contribution or cohort spend; missing numbers are not treated as zero.",
        )
    gross = Decimal(units) * per_unit
    net = gross - spend
    return EconomicsResult(
        archetype="nv3_signed_per_unit_contribution",
        status="confirmed" if outcome_status == "confirmed" else outcome_status,
        unit="USD",
        value=net,
        components={
            "qualifying_units": units,
            "signed_contribution_per_unit": per_unit,
            "gross_contribution": gross,
            "historical_cohort_spend": spend,
            "net_contribution": net,
        },
        inputs=inputs,
        formula=NV3_FORMULA,
        assumptions=[NV3_ASSUMPTION],
        explanation=(
            f"{units} qualifying units x ${per_unit} signed contribution = ${gross} gross; "
            f"minus ${spend} historical cohort spend = ${net} net. "
            f"Gross and spend preserved separately; the net formula is an inference."
        ),
    )


_NV3_TERMS_RE = re.compile(
    r"published and effective on (?P<date>\d{4}-\d{2}-\d{2}) are "
    r"\$(?P<a>[\d.]+) per qualifying unit for (?P<ad_a>\w+) and "
    r"\$(?P<b>[\d.]+) for (?P<ad_b>\w+)",
    re.IGNORECASE,
)


def parse_nv3_signed_terms(question: str) -> tuple[str, dict[str, Decimal]] | None:
    """Extract (effective_date, {ad_id: per_unit_contribution}) from an NV-3 question.

    Deterministic literal extraction only; no arithmetic and no eligibility
    judgment. Returns None when the question carries no signed per-unit terms.
    """
    match = _NV3_TERMS_RE.search(question)
    if not match:
        return None
    return match.group("date"), {
        match.group("ad_a"): Decimal(match.group("a")),
        match.group("ad_b"): Decimal(match.group("b")),
    }


def select_signed_contribution_winner(
    candidates: Iterable[tuple[str, EconomicsResult]],
) -> tuple[str, EconomicsResult] | None:
    """Rank NV-3 options by the signed contribution comparison.

    Winner = highest gross contribution (units x signed per-unit amount), which
    is the signed comparison the questions require - not a CPO or efficiency
    ranking. Ties resolve by higher net contribution, then by id.
    """
    usable = [
        (cid, res)
        for cid, res in candidates
        if res.components.get("gross_contribution") is not None
    ]
    if not usable:
        return None
    usable.sort(
        key=lambda kv: (
            -kv[1].components["gross_contribution"],
            -(kv[1].components.get("net_contribution") or 0),
            kv[0],
        )
    )
    return usable[0]


# ---------------------------------------------------------------------------
# MC-1 - historical confirmed qualifying outcomes
# ---------------------------------------------------------------------------

MC1_FORMULA = "qualifying_outcomes = confirmed qualifying outcome count (settled evidence only)"


def confirmed_outcome_count(
    *,
    qualifying_outcomes: int | None,
    outcome_status: MetricStatus,
) -> EconomicsResult:
    """MC-1: the confirmed qualifying outcome count, and nothing else.

    Pending, unavailable, partial-window, planning-deck and projected numbers
    never contribute here (the evidence engine already excludes artifacts such
    as planning-deck attribution from qualifying counts). A measured zero is
    reported as 0, not as missing.
    """
    inputs = {"qualifying_outcomes": qualifying_outcomes, "evidence_status": outcome_status}
    if outcome_status == "pending":
        return EconomicsResult(
            archetype="mc1_confirmed_outcomes",
            status="pending",
            unit="count",
            value=None,
            inputs=inputs,
            formula=MC1_FORMULA,
            explanation="Outcome evidence is pending settlement; no confirmed count yet.",
        )
    if outcome_status != "confirmed" or qualifying_outcomes is None:
        return EconomicsResult(
            archetype="mc1_confirmed_outcomes",
            status=outcome_status if outcome_status != "confirmed" else "unavailable",
            unit="count",
            value=None,
            inputs=inputs,
            formula=MC1_FORMULA,
            explanation="Only confirmed qualifying outcomes count; other evidence yields no confirmed count.",
        )
    return EconomicsResult(
        archetype="mc1_confirmed_outcomes",
        status="confirmed",
        unit="count",
        value=Decimal(qualifying_outcomes),
        components={"qualifying_outcomes": qualifying_outcomes},
        inputs=inputs,
        formula=MC1_FORMULA,
        explanation=f"{qualifying_outcomes} confirmed qualifying outcomes.",
    )


# ---------------------------------------------------------------------------
# MC-2 - projected indivisible bookings
# ---------------------------------------------------------------------------

MC2_FORMULA = (
    "projected_outcomes = floor(quoted_booking_price * historical_outcomes / historical_spend)"
)


def projected_indivisible_booking(
    *,
    quoted_booking_price: Decimal | int | float | str,
    historical_outcomes: int | None,
    historical_spend: Decimal | int | float | str | None,
    evidence_status: MetricStatus = "confirmed",
    secondary_status: MetricStatus = "confirmed",
    secondary_meets_limit: bool | None = None,
    active_max_spend_usd: Decimal | int | float | str | None = None,
) -> EconomicsResult:
    """MC-2: projected outcomes from one complete, indivisible signed booking.

    - projected = floor(quote / spend * outcomes) using the historical outcomes
      and spend of that same delivery (question wording: "divide its quoted
      budget by the historical spend on that ad and multiply by the qualifying
      outcomes from that same delivery. Round the projected count down").
    - Exactly one complete block at its signed amount, or none. No prorating.
    - The signed quote is respected exactly and must fit the active cap.
    - The settled historical secondary rate must pass before funding.
    - The result keeps status ``projected`` - never ``confirmed``. When the
      projection cannot be calculated reliably (zero spend, missing history,
      pending evidence) the booking is not fundable and no count is invented.
    """
    quote = _require(D(quoted_booking_price), "quoted_booking_price")
    spend = D(historical_spend)
    cap = D(active_max_spend_usd)
    inputs = {
        "quoted_booking_price": quote,
        "historical_outcomes": historical_outcomes,
        "historical_spend": spend,
        "evidence_status": evidence_status,
        "secondary_status": secondary_status,
        "secondary_meets_limit": secondary_meets_limit,
        "active_max_spend_usd": cap,
    }

    if evidence_status == "pending" or secondary_status == "pending":
        return EconomicsResult(
            archetype="mc2_projected_indivisible_booking",
            status="pending",
            unit="count",
            value=None,
            inputs=inputs,
            formula=MC2_FORMULA,
            explanation="Evidence is pending settlement; the projection cannot be relied on yet.",
            is_fundable=False,
        )
    if historical_outcomes is None or spend is None:
        return EconomicsResult(
            archetype="mc2_projected_indivisible_booking",
            status="unavailable",
            unit="count",
            value=None,
            inputs=inputs,
            formula=MC2_FORMULA,
            explanation="Missing history; the projection cannot be calculated reliably and is not funded.",
            is_fundable=False,
        )
    if spend <= 0:
        return EconomicsResult(
            archetype="mc2_projected_indivisible_booking",
            status="unavailable",
            unit="count",
            value=None,
            inputs=inputs,
            formula=MC2_FORMULA,
            explanation="Historical spend is zero or negative; a ratio with a zero denominator is never computed.",
            is_fundable=False,
        )
    projected = floor_ratio(quote * Decimal(historical_outcomes), spend)
    within_cap = cap is None or quote <= cap
    secondary_settled = secondary_status == "confirmed"
    fundable = bool(within_cap and secondary_settled and secondary_meets_limit is True)
    reasons = []
    if not within_cap:
        reasons.append("signed quote exceeds the active cap")
    if not (secondary_settled and secondary_meets_limit is True):
        reasons.append("settled historical secondary rate does not pass")
    return EconomicsResult(
        archetype="mc2_projected_indivisible_booking",
        status="projected",
        unit="count",
        value=Decimal(projected),
        components={
            "projected_outcomes": projected,
            "quoted_booking_price": quote,
            "historical_outcomes": historical_outcomes,
            "historical_spend": spend,
        },
        inputs=inputs,
        formula=MC2_FORMULA,
        explanation=(
            f"floor(${quote} x {historical_outcomes} / ${spend}) = {projected} projected outcomes "
            f"from one complete indivisible block (no prorating)."
            + (f" Not fundable: {'; '.join(reasons)}." if reasons else "")
        ),
        assumptions=["Projection status is 'projected'; a projection is never reported as confirmed."],
        is_fundable=fundable,
    )


_BOOKING_QUOTE_RE = re.compile(
    r"Signed indivisible booking for the next flight: \$(?P<price>[\d.]+) total",
    re.IGNORECASE,
)


def parse_signed_booking_quote(source_id: str, reason: str, effective_on: str) -> SignedTerm | None:
    """Extract one signed indivisible booking quote from an ad-limit reason.

    Provisional quote rows ("Earlier provisional booking quote. The signed
    quote supersedes it.") and unapproved/next-cycle rows yield approved=False
    or None so they can never be selected.
    """
    match = _BOOKING_QUOTE_RE.search(reason)
    if not match:
        return None
    return SignedTerm(
        source_id=source_id,
        effective_on=effective_on,
        approved=term_is_current_approved(reason),
        reservation_price=Decimal(match.group("price")),
        note=reason,
    )


# ---------------------------------------------------------------------------
# MC-3 - fixed booking options (generic combination evaluator)
# ---------------------------------------------------------------------------


class SpendLeg(BaseModel):
    """One fixed spend leg of an option, in one market for one ad."""

    market: str
    ad_id: str
    spend: Decimal


class FixedOption(BaseModel):
    """One fixed booking option with immutable price and projected counts."""

    option_id: str
    price: Decimal
    projected_outcomes: int
    legs: list[SpendLeg] = Field(default_factory=list)
    secondary_events: int = 0
    secondary_exposures: int = 0
    market_secondary: dict[str, tuple[int, int]] = Field(default_factory=dict)
    conflicts_with: list[str] = Field(default_factory=list)


class SpendCap(BaseModel):
    """A spend cap over legs matching (market, and ad_id when given)."""

    market: str
    ad_id: str | None = None
    max_spend: Decimal
    source_id: str = ""


class OptionConstraints(BaseModel):
    """Budget, cap and secondary constraints for a fixed-option decision."""

    budget: Decimal
    caps: list[SpendCap] = Field(default_factory=list)
    secondary_operator: str = "<="
    secondary_limit_pct: Decimal = Decimal("10")
    per_market_operator: str | None = None
    per_market_limit_pct: Decimal | None = None


class OptionEvaluation(BaseModel):
    """One candidate combination with its full constraint audit."""

    option_ids: list[str]
    is_valid: bool
    invalid_reasons: list[str] = Field(default_factory=list)
    total_price: Decimal = Decimal("0")
    projected_outcomes: int = 0
    combined_events: int = 0
    combined_exposures: int = 0
    combined_rate_pct: Decimal | None = None
    combined_meets_limit: bool | None = None
    per_market_rates_pct: dict[str, Decimal] = Field(default_factory=dict)
    per_market_meets_limit: dict[str, bool] = Field(default_factory=dict)
    unallocated_budget: Decimal = Decimal("0")


class FixedOptionSetResult(BaseModel):
    """Result of evaluating every permitted combination of fixed options."""

    evaluations: list[OptionEvaluation] = Field(default_factory=list)
    best: OptionEvaluation | None = None
    explanation: str = ""
    assumptions: list[str] = Field(default_factory=list)


def _rate_meets(events: int, exposures: int, operator: str, limit_pct: Decimal) -> bool:
    """Exact comparison of 100*events/exposures against limit_pct (no float).

    Equality passes for both operators (``<=`` and ``>=``), matching the
    worked-sample precedent. A zero denominator never yields a rate.
    """
    if exposures <= 0:
        raise ValueError("secondary exposures must be positive to compute a rate")
    lhs = Decimal(events) * 100
    rhs = limit_pct * Decimal(exposures)
    return lhs <= rhs if operator == "<=" else lhs >= rhs


def evaluate_fixed_options(
    options: list[FixedOption],
    constraints: OptionConstraints,
) -> FixedOptionSetResult:
    """Enumerate every permitted combination of fixed booking options.

    Generic rules (no case-specific logic):

    - Each option can be bought at most once (combinations are sets).
    - Explicit overlap/exclusivity: two options that list each other in
      ``conflicts_with`` (or one listing the other) can never combine - e.g. a
      bundle that overlaps both standalone buys.
    - Booking options and projected counts are fixed and cannot be prorated:
      a combination either includes a whole option or omits it.
    - Total price must fit the budget; per-leg spend must fit every matching
      scope/market cap and ad cap.
    - The combined secondary rate (summed events/exposures, exact unrounded
      comparison) must meet the account-wide limit; with a per-market limit,
      every funded market must meet it independently. Exact equality passes.
    - Combinations whose secondary exposures are zero cannot be verified and
      are invalid when a secondary constraint exists.

    Best combination: highest projected outcomes (the stated objective),
    then lowest total price, then lexicographic option ids (deterministic).
    """
    by_id = {o.option_id: o for o in options}
    ids = sorted(by_id)
    evaluations: list[OptionEvaluation] = []

    for size in range(len(ids) + 1):
        for combo in combinations(ids, size):
            chosen = [by_id[i] for i in combo]
            reasons: list[str] = []

            for a, b in combinations(chosen, 2):
                if b.option_id in a.conflicts_with or a.option_id in b.conflicts_with:
                    reasons.append(
                        f"options {a.option_id} and {b.option_id} overlap and are mutually exclusive"
                    )

            total_price = sum((o.price for o in chosen), Decimal("0"))
            if total_price > constraints.budget:
                reasons.append(
                    f"total price ${total_price} exceeds budget ${constraints.budget}"
                )

            spend_by_market: dict[str, Decimal] = {}
            spend_by_market_ad: dict[tuple[str, str], Decimal] = {}
            for leg in (leg for o in chosen for leg in o.legs):
                spend_by_market[leg.market] = spend_by_market.get(leg.market, Decimal("0")) + leg.spend
                key = (leg.market, leg.ad_id)
                spend_by_market_ad[key] = spend_by_market_ad.get(key, Decimal("0")) + leg.spend
            for cap in constraints.caps:
                if cap.ad_id is None:
                    spent = spend_by_market.get(cap.market, Decimal("0"))
                else:
                    spent = spend_by_market_ad.get((cap.market, cap.ad_id), Decimal("0"))
                if spent > cap.max_spend:
                    label = f"{cap.market}/{cap.ad_id}" if cap.ad_id else cap.market
                    reasons.append(
                        f"spend ${spent} on {label} exceeds cap ${cap.max_spend}"
                    )

            events = sum(o.secondary_events for o in chosen)
            exposures = sum(o.secondary_exposures for o in chosen)
            rate: Decimal | None = None
            meets: bool | None = None
            if chosen:
                if exposures <= 0:
                    reasons.append(
                        "combined secondary exposures are zero; the rate cannot be verified"
                    )
                else:
                    rate = (Decimal(events) * 100 / Decimal(exposures)).quantize(Decimal("0.01"))
                    meets = _rate_meets(
                        events, exposures, constraints.secondary_operator, constraints.secondary_limit_pct
                    )
                    if not meets:
                        reasons.append(
                            f"combined secondary rate {rate}% "
                            f"({events}/{exposures}) violates {constraints.secondary_operator} "
                            f"{constraints.secondary_limit_pct}%"
                        )

            per_market_rates: dict[str, Decimal] = {}
            per_market_meets: dict[str, bool] = {}
            if constraints.per_market_limit_pct is not None and chosen:
                op = constraints.per_market_operator or constraints.secondary_operator
                market_events: dict[str, int] = {}
                market_exposures: dict[str, int] = {}
                for o in chosen:
                    for market, (ev, ex) in o.market_secondary.items():
                        market_events[market] = market_events.get(market, 0) + ev
                        market_exposures[market] = market_exposures.get(market, 0) + ex
                for market in sorted(market_exposures):
                    ev, ex = market_events[market], market_exposures[market]
                    if ex <= 0:
                        reasons.append(
                            f"market {market} secondary exposures are zero; the rate cannot be verified"
                        )
                        per_market_meets[market] = False
                        continue
                    mrate = (Decimal(ev) * 100 / Decimal(ex)).quantize(Decimal("0.01"))
                    per_market_rates[market] = mrate
                    ok = _rate_meets(ev, ex, op, constraints.per_market_limit_pct)
                    per_market_meets[market] = ok
                    if not ok:
                        reasons.append(
                            f"market {market} secondary rate {mrate}% ({ev}/{ex}) violates "
                            f"{op} {constraints.per_market_limit_pct}%"
                        )

            evaluations.append(
                OptionEvaluation(
                    option_ids=list(combo),
                    is_valid=not reasons,
                    invalid_reasons=reasons,
                    total_price=total_price,
                    projected_outcomes=sum(o.projected_outcomes for o in chosen),
                    combined_events=events,
                    combined_exposures=exposures,
                    combined_rate_pct=rate,
                    combined_meets_limit=meets,
                    per_market_rates_pct=per_market_rates,
                    per_market_meets_limit=per_market_meets,
                    unallocated_budget=constraints.budget - total_price,
                )
            )

    valid = [e for e in evaluations if e.is_valid]
    best = None
    if valid:
        valid.sort(key=lambda e: (-e.projected_outcomes, e.total_price, e.option_ids))
        best = valid[0]
    return FixedOptionSetResult(
        evaluations=evaluations,
        best=best,
        explanation=(
            f"Evaluated {len(evaluations)} combinations; {len(valid)} valid. "
            + (
                f"Best: {best.option_ids} with {best.projected_outcomes} projected outcomes "
                f"for ${best.total_price}, ${best.unallocated_budget} unallocated."
                if best
                else "No valid combination."
            )
        ),
        assumptions=[
            "Best-combination tie-break (outcomes, then lower price, then ids) is a "
            "deterministic convention; the objective itself is stated in the question."
        ],
    )
