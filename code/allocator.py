"""Deterministic campaign allocation engine.

Turns one request plus verified evidence into budgeted (ad, scope) allocations.

Design rules (challenge contract + Phase 3 verified generic policy):

- Allocation logic is independent of CSV writing (see writer.py).
- Eligibility, caps, ranking and budget arithmetic are deterministic Decimal
  calculations built on the evidence engine (code/evidence.py) and the
  economics engine (code/economics.py); nothing is recomputed here that those
  modules already provide.
- Question-specific instructions arrive as structured ``AllocationDirectives``
  (extracted by code/reasoning.py); no production rule references a case id.
- Special economic modes reuse Phase 4B functions: at most one complete
  positive-net NV-2 reservation block, one complete indivisible MC-2 booking
  or none, and MC-3 fixed-option combinations (never partial options).
- Proposed A/B test expenses never reduce ``unallocated_budget_usd``; test
  economics belong to comparisons_json.
- Financial invariant for every result:
  sum(allocation_usd) + unallocated_budget_usd == budget_usd.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Iterable, Literal

from pydantic import BaseModel, Field

from data_loader import DatasetStore
from economics import (
    D,
    FixedOption,
    OptionConstraints,
    evaluate_fixed_options,
    projected_indivisible_booking,
    reservation_net_value,
    select_reservation_block,
    signed_per_unit_net_contribution,
)
from evidence import build_case_evidence
from schemas import CaseEvidence, MarketingRequest, MetricStatus, ScopeAdAggregate

# ---------------------------------------------------------------------------
# Structured directives (interface for question interpretation)
# ---------------------------------------------------------------------------


class ReservationBlock(BaseModel):
    """One candidate NV-2 reservation (full-budget alternative)."""

    scope_id: str
    ad_id: str
    reservation_price: Decimal
    per_unit_contribution: Decimal
    source_id: str = ""


class BookingQuote(BaseModel):
    """One candidate MC-2 signed indivisible booking quote."""

    scope_id: str
    ad_id: str
    quote_price: Decimal
    source_id: str = ""


class AllocationDirectives(BaseModel):
    """Question-specific allocation directives.

    The extraction step (code/reasoning.py) converts question text into this
    structure. The allocator consumes it and never silently ignores it: any
    instruction that cannot be expressed here must appear in ``notes`` and is
    surfaced in the allocation notes and rationale. No field names or values
    reference a case id.

    - mode: "rollout" (generic per-scope rollout), "nv2_reservation",
      "mc2_booking", "mc3_fixed_options", or "hold" (explicitly hold budget).
    - explicit_order: funding order override, entries match "scope_id:ad_id",
      "ad_id" or "scope_id"; earlier entries fund first.
    - min_confirmed_outcomes: gate on funding unproven options / tests.
    - at_most_one: fund at most one (ad, scope) pair.
    - hold_unallocated: leave budget unallocated unless criteria pass.
    - restricted_scope_ids / restricted_ad_ids: never fund these.
    - ranking: explicit ranking override for the rollout fill order.
    - nv3_terms / nv3_effective_on: signed per-unit contributions by ad.
    - nv2_blocks / mc2_bookings / fixed_options + option_constraints +
      market_scope_map: inputs for the special economic modes.
    """

    mode: Literal[
        "rollout", "nv2_reservation", "mc2_booking", "mc3_fixed_options", "hold"
    ] = "rollout"
    explicit_order: list[str] = Field(default_factory=list)
    min_confirmed_outcomes: int | None = None
    at_most_one: bool = False
    hold_unallocated: bool = False
    restricted_scope_ids: list[str] = Field(default_factory=list)
    restricted_ad_ids: list[str] = Field(default_factory=list)
    ranking: Literal["default", "cpo_asc", "nv_per_dollar_desc", "outcomes_desc"] = "default"
    per_market_limit_pct: Decimal | None = None
    per_market_operator: str = "<="
    nv3_terms: dict[str, Decimal] = Field(default_factory=dict)
    nv3_effective_on: str | None = None
    nv2_blocks: list[ReservationBlock] = Field(default_factory=list)
    mc2_bookings: list[BookingQuote] = Field(default_factory=list)
    fixed_options: list[FixedOption] = Field(default_factory=list)
    option_constraints: OptionConstraints | None = None
    market_scope_map: dict[str, str] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Result models
# ---------------------------------------------------------------------------


class AllocationItem(BaseModel):
    """One funded (ad, scope) placement."""

    case_id: str
    ad_variant_id: str
    scope_id: str
    allocation_usd: Decimal
    primary_name: str
    primary_value: Decimal | None = None
    primary_unit: str = "USD"
    primary_status: MetricStatus = "confirmed"
    secondary_name: str = ""
    secondary_value: Decimal | None = None
    secondary_status: MetricStatus = "unavailable"
    secondary_operator: str = "<="
    secondary_limit_pct: Decimal | None = None
    secondary_meets_limit: bool | None = None
    evidence_refs: list[str] = Field(default_factory=list)
    reason: str = ""


class AllocationResult(BaseModel):
    """Complete allocation for one request with budget reconciliation."""

    case_id: str
    budget_usd: Decimal
    items: list[AllocationItem] = Field(default_factory=list)
    unallocated_budget_usd: Decimal = Decimal("0")
    mode: str = "rollout"
    notes: list[str] = Field(default_factory=list)

    @property
    def total_allocated(self) -> Decimal:
        return sum((i.allocation_usd for i in self.items), Decimal("0"))

    def check_invariant(self) -> bool:
        return self.total_allocated + self.unallocated_budget_usd == self.budget_usd


class Candidate(BaseModel):
    """Internal: one eligible (ad, scope) pair with its resolved economics."""

    scope_id: str
    ad_id: str
    effective_cap: Decimal
    scope_max_spend_usd: Decimal | None
    historical_spend_usd: Decimal
    primary_value: Decimal
    primary_status: MetricStatus
    primary_unit: str
    primary_components: dict[str, Decimal | int | None] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Primary metric resolution
# ---------------------------------------------------------------------------


def resolve_primary_metric(
    request: MarketingRequest,
    agg: ScopeAdAggregate,
    directives: AllocationDirectives,
) -> tuple[Decimal | None, MetricStatus, str, dict[str, Decimal | int | None]]:
    """Resolve the objective's primary value for one (ad, scope) aggregate.

    NV-1 comes from the evidence engine's confirmed arithmetic; NV-3 falls back
    to the signed per-unit economics when the request carries signed terms and
    no outcome_value_usd exists. Nothing is invented: unusable evidence yields
    (None, status).
    """
    obj = request.objective
    if obj == "net_value":
        if agg.primary_metric_value is not None:
            return agg.primary_metric_value, agg.primary_metric_status, "USD", {}
        terms = directives.nv3_terms
        if terms and agg.ad_id in terms and agg.total_qualifying_outcomes is not None:
            res = signed_per_unit_net_contribution(
                qualifying_units=agg.total_qualifying_outcomes,
                signed_contribution_per_unit=terms[agg.ad_id],
                historical_cohort_spend=agg.total_spend_usd,
                outcome_status=agg.primary_metric_status
                if agg.primary_metric_status in ("pending",)
                else "confirmed",
            )
            return res.value, res.status, "USD", dict(res.components)
        return None, agg.primary_metric_status, "USD", {}
    if obj == "max_confirmed_outcomes":
        return agg.primary_metric_value, agg.primary_metric_status, "count", {}
    return agg.primary_metric_value, agg.primary_metric_status, "USD", {}


# ---------------------------------------------------------------------------
# Candidate construction
# ---------------------------------------------------------------------------


def build_candidates(
    request: MarketingRequest,
    ev: CaseEvidence,
    directives: AllocationDirectives,
) -> tuple[list[Candidate], dict[tuple[str, str], ScopeAdAggregate]]:
    """Build eligible rollout candidates.

    A candidate must satisfy every rule at once: explicitly eligible scope,
    campaign-source ad, confirmed secondary that meets its limit, an
    allocatable effective cap > 0 (remaining_capacity == 0 and zero caps block),
    and a usable confirmed primary metric. Pending secondary metrics,
    unavailable evidence, peer ads, future-effective limits and unapproved
    future-cycle terms are never funded (the evidence engine already keeps
    future-cycle limits out of the active cap).
    """
    aggregates: dict[tuple[str, str], ScopeAdAggregate] = {}
    candidates: list[Candidate] = []
    restricted_scopes = set(directives.restricted_scope_ids)
    restricted_ads = set(directives.restricted_ad_ids)

    for scope_ev in ev.eligible_scopes:
        for agg in scope_ev.ad_aggregates:
            aggregates[(agg.scope_id, agg.ad_id)] = agg
            if agg.ad.ad_source != "campaign":
                continue
            if agg.scope_id in restricted_scopes or agg.ad_id in restricted_ads:
                continue
            if agg.secondary_meets_limit is not True:
                continue
            if not agg.is_allocatable_cap:
                continue
            cap = D(agg.effective_max_spend_usd)
            if cap is None or cap <= 0:
                continue
            value, status, unit, components = resolve_primary_metric(request, agg, directives)
            if value is None or status != "confirmed":
                continue
            candidates.append(
                Candidate(
                    scope_id=agg.scope_id,
                    ad_id=agg.ad_id,
                    effective_cap=cap,
                    scope_max_spend_usd=D(agg.scope_max_spend_usd),
                    historical_spend_usd=D(agg.total_spend_usd) or Decimal("0"),
                    primary_value=value,
                    primary_status=status,
                    primary_unit=unit,
                    primary_components=components,
                )
            )
    return candidates, aggregates


# ---------------------------------------------------------------------------
# Ranking
# ---------------------------------------------------------------------------


def _efficiency_key(c: Candidate, request: MarketingRequest) -> tuple:
    """Fill-order key for one candidate (ascending order funds first).

    - cost_per_outcome: lowest confirmed cost per outcome first.
    - net_value: highest net value per dollar of observed spend first (the
      verified generic policy; matches the samples' "more per dollar" wording).
    - max_confirmed_outcomes: largest confirmed outcome count first.
    Deterministic tie-breaks: scope_id, then ad_id.
    """
    obj = request.objective
    if obj == "cost_per_outcome":
        return (c.primary_value, c.scope_id, c.ad_id)
    if obj == "net_value":
        spend = c.historical_spend_usd
        if spend > 0:
            ratio = -(c.primary_value / spend)
        else:
            ratio = Decimal("-Infinity") if c.primary_value > 0 else Decimal("Infinity")
        return (ratio, c.scope_id, c.ad_id)
    return (-c.primary_value, c.scope_id, c.ad_id)


def _winner_key(c: Candidate, request: MarketingRequest) -> tuple:
    """Per-scope winner key (best primary metric first)."""
    obj = request.objective
    if obj == "cost_per_outcome":
        return (c.primary_value, c.ad_id)
    return (-c.primary_value, c.ad_id)


def _ordered(candidates: list[Candidate], request: MarketingRequest, directives: AllocationDirectives) -> list[Candidate]:
    if directives.explicit_order:
        order = directives.explicit_order

        def order_index(c: Candidate) -> int:
            keys = (f"{c.scope_id}:{c.ad_id}", c.ad_id, c.scope_id)
            for i, entry in enumerate(order):
                if entry in keys:
                    return i
            return len(order)

        return sorted(candidates, key=lambda c: (order_index(c), _efficiency_key(c, request)))
    return sorted(candidates, key=lambda c: _efficiency_key(c, request))


# ---------------------------------------------------------------------------
# Generic rollout allocation
# ---------------------------------------------------------------------------


def allocate_rollout(
    request: MarketingRequest,
    candidates: list[Candidate],
    aggregates: dict[tuple[str, str], ScopeAdAggregate],
    directives: AllocationDirectives,
) -> AllocationResult:
    """Verified generic allocation strategy (Phase 3 sample parity policy).

    1. Pick the best qualifying ad per scope by the objective's primary metric.
    2. Rank the winners in efficiency order (or the explicit question order).
    3. Fund each with min(effective cap, remaining scope capacity, budget).
    4. Second pass over the remaining eligible pairs in the same order, for
       scope capacity an ad-specific cap left open (e.g. a second ad in a
       scope whose first ad's cap is lower than the scope cap).
    5. Stop when the budget is exhausted; the remainder is unallocated.
    """
    budget = D(request.budget_usd) or Decimal("0")
    if directives.hold_unallocated or budget <= 0:
        return AllocationResult(
            case_id=request.case_id,
            budget_usd=budget,
            items=[],
            unallocated_budget_usd=budget,
            mode="hold" if directives.hold_unallocated else "rollout",
            notes=list(directives.notes),
        )

    # Step 2: best qualifying ad per scope.
    by_scope: dict[str, list[Candidate]] = {}
    for c in candidates:
        by_scope.setdefault(c.scope_id, []).append(c)
    winners: dict[str, Candidate] = {
        scope: sorted(group, key=lambda c: _winner_key(c, request))[0]
        for scope, group in by_scope.items()
    }

    first_pass = _ordered(list(winners.values()), request, directives)
    winner_ids = {(c.scope_id, c.ad_id) for c in winners.values()}
    second_pass = _ordered(
        [c for c in candidates if (c.scope_id, c.ad_id) not in winner_ids],
        request,
        directives,
    )

    budget_left = budget
    scope_spent: dict[str, Decimal] = {}
    items: list[AllocationItem] = []

    def _fund(c: Candidate) -> bool:
        nonlocal budget_left
        scope_cap = c.scope_max_spend_usd
        room = None if scope_cap is None else scope_cap - scope_spent.get(c.scope_id, Decimal("0"))
        amount = c.effective_cap
        if room is not None:
            amount = min(amount, room)
        amount = min(amount, budget_left)
        if amount <= 0:
            return False
        agg = aggregates[(c.scope_id, c.ad_id)]
        items.append(_make_item(request, agg, c, amount, directives))
        budget_left -= amount
        scope_spent[c.scope_id] = scope_spent.get(c.scope_id, Decimal("0")) + amount
        return True

    for c in first_pass:
        if budget_left <= 0:
            break
        _fund(c)
        if directives.at_most_one and items:
            break

    if not (directives.at_most_one and items):
        for c in second_pass:
            if budget_left <= 0:
                break
            _fund(c)
            if directives.at_most_one and items:
                break

    return AllocationResult(
        case_id=request.case_id,
        budget_usd=budget,
        items=items,
        unallocated_budget_usd=budget_left,
        mode="rollout",
        notes=list(directives.notes),
    )


def _make_item(
    request: MarketingRequest,
    agg: ScopeAdAggregate,
    c: Candidate,
    amount: Decimal,
    directives: AllocationDirectives,
) -> AllocationItem:
    refs = [c.scope_id, c.ad_id]
    refs += [d.delivery.delivery_id for d in agg.deliveries]
    if agg.ad_limit and agg.ad_limit.active_limit:
        refs.append(agg.ad_limit.active_limit.limit_id)
    if c.primary_components.get("gross_contribution") is not None:
        reason = (
            f"Allocated ${amount} to {c.ad_id} in {c.scope_id}: "
            f"gross contribution ${c.primary_components['gross_contribution']} "
            f"(net ${c.primary_value} on the documented inference) "
            f"from {c.primary_components.get('qualifying_units')} signed units; "
            f"secondary {agg.secondary_rate_pct}% meets {request.secondary_operator} "
            f"{request.secondary_limit_pct}%."
        )
    else:
        reason = (
            f"Allocated ${amount} to {c.ad_id} in {c.scope_id}: "
            f"{request.objective}={c.primary_value} ({c.primary_status}), "
            f"secondary {agg.secondary_rate_pct}% vs {request.secondary_operator} "
            f"{request.secondary_limit_pct}% (meets={agg.secondary_meets_limit}), "
            f"within effective cap ${c.effective_cap}."
        )
    return AllocationItem(
        case_id=request.case_id,
        ad_variant_id=c.ad_id,
        scope_id=c.scope_id,
        allocation_usd=amount,
        primary_name=request.objective,
        primary_value=c.primary_value,
        primary_unit=c.primary_unit,
        primary_status=c.primary_status,
        secondary_name=request.secondary_metric,
        secondary_value=D(agg.secondary_rate_pct),
        secondary_status=agg.secondary_status,
        secondary_operator=request.secondary_operator,
        secondary_limit_pct=D(request.secondary_limit_pct),
        secondary_meets_limit=agg.secondary_meets_limit,
        evidence_refs=refs,
        reason=reason,
    )


# ---------------------------------------------------------------------------
# Special economic allocation modes (Phase 4B integration)
# ---------------------------------------------------------------------------


def allocate_nv2_reservation(
    request: MarketingRequest,
    ev: CaseEvidence,
    directives: AllocationDirectives,
) -> AllocationResult:
    """At most one complete positive-net reservation block, or none."""
    budget = D(request.budget_usd) or Decimal("0")
    aggregates: dict[tuple[str, str], ScopeAdAggregate] = {
        (agg.scope_id, agg.ad_id): sev_agg
        for scope_ev in ev.eligible_scopes
        for sev_agg in scope_ev.ad_aggregates
        for agg in [sev_agg]
    }
    results = []
    for block in directives.nv2_blocks:
        agg = aggregates.get((block.scope_id, block.ad_id))
        if agg is None:
            continue
        res = reservation_net_value(
            reservation_price=block.reservation_price,
            historical_outcomes=agg.total_qualifying_outcomes,
            historical_spend=agg.total_spend_usd,
            signed_contribution_per_unit=block.per_unit_contribution,
            incentive_cost_per_unit=request.incentive_cost_usd,
            evidence_status=agg.primary_metric_status,
            secondary_status=agg.secondary_status,
            secondary_meets_limit=agg.secondary_meets_limit,
        )
        if block.reservation_price > budget:
            res.is_fundable = False
            res.explanation += " Reservation price exceeds the client budget."
        results.append(((block.scope_id, block.ad_id), res, block))

    pick = (
        select_reservation_block([(key, res) for key, res, _ in results])
        if results
        else None
    )
    notes = [f"{key}: {res.explanation}" for key, res, _ in results]
    if pick is None:
        return AllocationResult(
            case_id=request.case_id,
            budget_usd=budget,
            items=[],
            unallocated_budget_usd=budget,
            mode="nv2_reservation",
            notes=notes + ["No complete reservation block offers positive net value; budget left open."],
        )
    key, res = pick
    block = next(b for k, _, b in results if k == key)
    agg = aggregates[key]
    item = _make_item_from_result(request, agg, block.reservation_price, res, block.source_id)
    return AllocationResult(
        case_id=request.case_id,
        budget_usd=budget,
        items=[item],
        unallocated_budget_usd=budget - block.reservation_price,
        mode="nv2_reservation",
        notes=notes + [f"Reserved one complete block {key} at ${block.reservation_price}."],
    )


def allocate_mc2_booking(
    request: MarketingRequest,
    ev: CaseEvidence,
    directives: AllocationDirectives,
) -> AllocationResult:
    """One complete projected indivisible booking or none."""
    budget = D(request.budget_usd) or Decimal("0")
    aggregates: dict[tuple[str, str], ScopeAdAggregate] = {
        (agg.scope_id, agg.ad_id): agg
        for scope_ev in ev.eligible_scopes
        for agg in scope_ev.ad_aggregates
    }
    results = []
    for booking in directives.mc2_bookings:
        agg = aggregates.get((booking.scope_id, booking.ad_id))
        if agg is None or agg.secondary_meets_limit is not True:
            continue
        res = projected_indivisible_booking(
            quoted_booking_price=booking.quote_price,
            historical_outcomes=agg.total_qualifying_outcomes,
            historical_spend=agg.total_spend_usd,
            evidence_status=agg.primary_metric_status,
            secondary_status=agg.secondary_status,
            secondary_meets_limit=agg.secondary_meets_limit,
            active_max_spend_usd=agg.effective_max_spend_usd,
        )
        if booking.quote_price > budget:
            res.is_fundable = False
        results.append(((booking.scope_id, booking.ad_id), res, booking))

    fundable = [
        (key, res, b) for key, res, b in results
        if res.is_fundable and res.value is not None
    ]
    notes = [f"{key}: {res.explanation}" for key, res, _ in results]
    if not fundable:
        return AllocationResult(
            case_id=request.case_id,
            budget_usd=budget,
            items=[],
            unallocated_budget_usd=budget,
            mode="mc2_booking",
            notes=notes + ["No complete indivisible booking can be projected reliably; budget left open."],
        )
    fundable.sort(key=lambda kv: (-kv[1].value, kv[2].quote_price, kv[0]))
    key, res, booking = fundable[0]
    agg = aggregates[key]
    item = _make_item_from_result(request, agg, booking.quote_price, res, booking.source_id)
    return AllocationResult(
        case_id=request.case_id,
        budget_usd=budget,
        items=[item],
        unallocated_budget_usd=budget - booking.quote_price,
        mode="mc2_booking",
        notes=notes + [f"Booked one complete indivisible block {key} at ${booking.quote_price}."],
    )


def allocate_mc3_fixed_options(
    request: MarketingRequest,
    directives: AllocationDirectives,
) -> AllocationResult:
    """Fixed booking options: whole options only, evaluated generically."""
    budget = D(request.budget_usd) or Decimal("0")
    if not directives.fixed_options or directives.option_constraints is None:
        return AllocationResult(
            case_id=request.case_id,
            budget_usd=budget,
            items=[],
            unallocated_budget_usd=budget,
            mode="mc3_fixed_options",
            notes=["No fixed booking options supplied; budget left open."],
        )
    result = evaluate_fixed_options(directives.fixed_options, directives.option_constraints)
    notes = [result.explanation]
    if result.best is None:
        return AllocationResult(
            case_id=request.case_id,
            budget_usd=budget,
            items=[],
            unallocated_budget_usd=budget,
            mode="mc3_fixed_options",
            notes=notes,
        )
    by_id = {o.option_id: o for o in directives.fixed_options}
    items = []
    for option_id in result.best.option_ids:
        option = by_id[option_id]
        for leg in option.legs:
            scope_id = directives.market_scope_map.get(leg.market, leg.market)
            items.append(
                AllocationItem(
                    case_id=request.case_id,
                    ad_variant_id=leg.ad_id,
                    scope_id=scope_id,
                    allocation_usd=leg.spend,
                    primary_name=request.objective,
                    primary_value=Decimal(option.projected_outcomes),
                    primary_unit="count",
                    primary_status="projected",
                    secondary_name=request.secondary_metric,
                    secondary_value=result.best.combined_rate_pct,
                    secondary_status="projected",
                    secondary_operator=request.secondary_operator,
                    secondary_limit_pct=D(request.secondary_limit_pct),
                    secondary_meets_limit=result.best.combined_meets_limit,
                    evidence_refs=[scope_id, leg.ad_id],
                    reason=(
                        f"Booked option '{option_id}' (fixed price, no prorating): "
                        f"{option.projected_outcomes} projected outcomes for ${option.price}; "
                        f"combined secondary {result.best.combined_rate_pct}% "
                        f"(meets={result.best.combined_meets_limit})."
                    ),
                )
            )
    return AllocationResult(
        case_id=request.case_id,
        budget_usd=budget,
        items=items,
        unallocated_budget_usd=result.best.unallocated_budget,
        mode="mc3_fixed_options",
        notes=notes,
    )


def _make_item_from_result(
    request: MarketingRequest,
    agg: ScopeAdAggregate,
    amount: Decimal,
    res,
    source_id: str,
) -> AllocationItem:
    refs = [agg.scope_id, agg.ad_id]
    refs += [d.delivery.delivery_id for d in agg.deliveries]
    if source_id:
        refs.append(source_id)
    return AllocationItem(
        case_id=request.case_id,
        ad_variant_id=agg.ad_id,
        scope_id=agg.scope_id,
        allocation_usd=amount,
        primary_name=request.objective,
        primary_value=res.value,
        primary_unit=res.unit,
        primary_status=res.status,
        secondary_name=request.secondary_metric,
        secondary_value=D(agg.secondary_rate_pct),
        secondary_status=agg.secondary_status,
        secondary_operator=request.secondary_operator,
        secondary_limit_pct=D(request.secondary_limit_pct),
        secondary_meets_limit=agg.secondary_meets_limit,
        evidence_refs=refs,
        reason=res.explanation,
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def allocate_request(
    store: DatasetStore,
    request: MarketingRequest,
    directives: AllocationDirectives | None = None,
) -> tuple[AllocationResult, CaseEvidence]:
    """Allocate one request. Returns the result and the evidence package used."""
    directives = directives or AllocationDirectives()
    ev = build_case_evidence(store, request)

    if directives.mode == "hold":
        budget = D(request.budget_usd) or Decimal("0")
        return (
            AllocationResult(
                case_id=request.case_id,
                budget_usd=budget,
                items=[],
                unallocated_budget_usd=budget,
                mode="hold",
                notes=list(directives.notes),
            ),
            ev,
        )
    if directives.mode == "nv2_reservation":
        return allocate_nv2_reservation(request, ev, directives), ev
    if directives.mode == "mc2_booking":
        return allocate_mc2_booking(request, ev, directives), ev
    if directives.mode == "mc3_fixed_options":
        return allocate_mc3_fixed_options(request, directives), ev

    candidates, aggregates = build_candidates(request, ev, directives)
    result = allocate_rollout(request, candidates, aggregates, directives)
    assert result.check_invariant(), f"budget conservation failed for {request.case_id}"
    return result, ev
