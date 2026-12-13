"""Case-specific temporal evidence retrieval and deterministic metric resolution."""

from __future__ import annotations

from collections import defaultdict

from data_loader import DatasetStore
from schemas import (
    ABTestArmEvidence,
    ABTestComparison,
    AdLimit,
    CaseEvidence,
    CaseScope,
    DeliveryEvidence,
    DeliveryRecord,
    EvidenceRef,
    MarketingRequest,
    MetricStatus,
    OutcomeReport,
    PeerBenchmarkEvidence,
    ResolvedAdLimit,
    ResolvedOutcome,
    ResolvedSecondary,
    ScopeAdAggregate,
    ScopeEvidence,
    SecondaryReport,
)


# ---------------------------------------------------------------------------
# Outcome measurement trust classification
# ---------------------------------------------------------------------------
# Category markers are checked in the documented precedence order inside
# classify_outcome_measurement(). The categories map onto the four consistent
# metric statuses:
#   - "pending":         a measurement that is not final yet (no count, or an
#                        explicitly open review / pending reconciliation).
#   - "partial_window":  a measured value from a known-incomplete reporting
#                        window; usable only flagged as partial, never silently
#                        confirmed.
#   - "unavailable":     no usable qualifying measurement (missing report, or a
#                        record whose number cannot serve as one: dashboard
#                        placeholder, operational dashboard export, planning-deck
#                        attribution, provisional draft).
#   - "confirmed":       signed/final/reconciled or ordinary settled evidence
#                        that can contribute to the qualifying outcome metric.

# Non-contributing artifacts. These strings frequently reference the signed
# report they defer to (e.g. "Dashboard placeholder. The signed qualifying
# outcome report controls the decision."), so artifact markers must be checked
# before signed markers.
_ARTIFACT_OUTCOME_MARKERS = (
    "dashboard placeholder",
    "operational dashboard export",
    "planning deck",
    "planning attribution",
    "provisional",
)

# Explicitly pending settlements.
_PENDING_OUTCOME_MARKERS = (
    "migration reconciliation pending",
    "qualification review still open",
)

# Signed / final / reconciled evidence; outranks ordinary snapshots (tier 3).
_SIGNED_OUTCOME_MARKERS = (
    "signed review",
    "signed seven-day",
    "signed return reconciliation",
    "reconciled",
    "final unique",
    "final attributed",
)

# Incomplete reporting windows. "first six hours" covers the old-dashboard
# export that spans one complete day plus only part of the next one. Note that
# merely containing the word "dashboard" is NOT partial-window evidence (e.g.
# the old-dashboard numerator is an ordinary settled funnel measurement).
_PARTIAL_WINDOW_OUTCOME_MARKERS = (
    "partial export",
    "final day is incomplete",
    "first six hours",
)


def classify_outcome_measurement(report: OutcomeReport) -> tuple[int, MetricStatus]:
    """Classify one outcome report as (trust tier, metric status).

    Trust tiers: 3 = signed/final/reconciled, 2 = ordinary settled (default,
    including NULL definitions), 1 = non-contributing artifact. The original
    record (count, definition, report_id) is always preserved by the resolver;
    classification only decides precedence and whether the number can
    contribute to the qualifying outcome metric.
    """
    defn = (report.measurement_definition or "").lower()

    # 1. Non-contributing artifacts: never a qualifying measurement, whatever
    #    their count or wording (placeholders defer to the signed report).
    if any(marker in defn for marker in _ARTIFACT_OUTCOME_MARKERS):
        return 1, "unavailable"

    # 2. Not final yet: no count, or an explicitly open review / pending
    #    migration reconciliation. A measured zero is a count (not pending).
    if report.count is None or any(marker in defn for marker in _PENDING_OUTCOME_MARKERS):
        return 2, "pending"

    # 3. Signed / final / reconciled evidence.
    if any(marker in defn for marker in _SIGNED_OUTCOME_MARKERS):
        return 3, "confirmed"

    # 4. Incomplete reporting windows: measured, but never silently confirmed.
    if any(marker in defn for marker in _PARTIAL_WINDOW_OUTCOME_MARKERS):
        return 2, "partial_window"

    # 5. Ordinary settled report (includes NULL measurement_definition).
    return 2, "confirmed"


def _outcome_trust_tier(report: OutcomeReport) -> int:
    return classify_outcome_measurement(report)[0]


def _outcome_status(report: OutcomeReport) -> MetricStatus:
    return classify_outcome_measurement(report)[1]


def resolve_outcome_reports(
    reports: list[OutcomeReport],
    success_event: str,
    as_of: str,
    decision_deadline: str,
) -> tuple[ResolvedOutcome | None, list[ResolvedOutcome]]:
    """Resolve primary outcome report and funnel reports visible on or before as_of."""
    visible = [r for r in reports if r.reported_on <= as_of]
    grouped: dict[tuple[str, str], list[OutcomeReport]] = defaultdict(list)
    for rep in visible:
        grouped[(rep.event, rep.stage)].append(rep)

    primary_outcome: ResolvedOutcome | None = None
    funnel_reports: list[ResolvedOutcome] = []

    for (event, stage), group in sorted(grouped.items()):
        ranked = sorted(
            group,
            key=lambda r: (_outcome_trust_tier(r), r.reported_on, r.report_id),
            reverse=True,
        )
        chosen = ranked[0]
        superseded = [r.report_id for r in ranked[1:]]
        settles_before = (
            chosen.settles_on <= decision_deadline if chosen.settles_on is not None else None
        )
        resolved = ResolvedOutcome(
            report_id=chosen.report_id,
            event=chosen.event,
            stage=chosen.stage,
            count=chosen.count,
            reported_on=chosen.reported_on,
            settles_on=chosen.settles_on,
            settles_before_deadline=settles_before,
            measurement_definition=chosen.measurement_definition,
            status=_outcome_status(chosen),
            superseded_report_ids=superseded,
        )
        if stage == "outcome" and event == success_event:
            primary_outcome = resolved
        elif stage == "funnel":
            funnel_reports.append(resolved)

    return primary_outcome, funnel_reports


def resolve_secondary_report(
    reports: list[SecondaryReport],
    secondary_metric: str,
    operator: str,
    limit_pct: float,
    as_of: str,
    decision_deadline: str,
) -> ResolvedSecondary | None:
    """Resolve the latest secondary metric report visible on or before as_of."""
    matching = [
        r for r in reports if r.metric == secondary_metric and r.reported_on <= as_of
    ]
    if not matching:
        return None

    ranked = sorted(matching, key=lambda r: (r.reported_on, r.report_id), reverse=True)
    chosen = ranked[0]
    superseded = [r.report_id for r in ranked[1:]]
    settles_before = (
        chosen.settles_on <= decision_deadline if chosen.settles_on is not None else None
    )

    if chosen.numerator is None:
        return ResolvedSecondary(
            report_id=chosen.report_id,
            metric=chosen.metric,
            numerator=None,
            denominator=chosen.denominator,
            rate_pct=None,
            window_days=chosen.window_days,
            reported_on=chosen.reported_on,
            settles_on=chosen.settles_on,
            settles_before_deadline=settles_before,
            status="pending",
            operator=operator,  # type: ignore[arg-type]
            limit_pct=limit_pct,
            meets_limit=None,
            superseded_report_ids=superseded,
        )

    if chosen.denominator is None or chosen.denominator == 0:
        return ResolvedSecondary(
            report_id=chosen.report_id,
            metric=chosen.metric,
            numerator=chosen.numerator,
            denominator=chosen.denominator,
            rate_pct=None,
            window_days=chosen.window_days,
            reported_on=chosen.reported_on,
            settles_on=chosen.settles_on,
            settles_before_deadline=settles_before,
            status="unavailable",
            operator=operator,  # type: ignore[arg-type]
            limit_pct=limit_pct,
            meets_limit=None,
            superseded_report_ids=superseded,
        )

    exact_rate = 100.0 * chosen.numerator / chosen.denominator
    rate_pct = round(exact_rate, 2)
    meets = exact_rate <= limit_pct if operator == "<=" else exact_rate >= limit_pct
    return ResolvedSecondary(
        report_id=chosen.report_id,
        metric=chosen.metric,
        numerator=chosen.numerator,
        denominator=chosen.denominator,
        rate_pct=rate_pct,
        window_days=chosen.window_days,
        reported_on=chosen.reported_on,
        settles_on=chosen.settles_on,
        settles_before_deadline=settles_before,
        status="confirmed",
        operator=operator,  # type: ignore[arg-type]
        limit_pct=limit_pct,
        meets_limit=meets,
        superseded_report_ids=superseded,
    )


def resolve_ad_limits(
    limits: list[AdLimit],
    as_of: str,
    decision_deadline: str,
) -> ResolvedAdLimit | None:
    """Resolve active and future-effective ad limits visible on or before as_of.

    Date semantics:
    - reported_on <= as_of: report is visible at the evidence cutoff.
    - effective_on <= as_of (and <= decision_deadline): limit applies to current allocation.
    - as_of < effective_on <= decision_deadline: deferred within window, not active at as_of.
    - effective_on > decision_deadline: future-cycle limit; never unlocks current allocation.
    """
    visible = [lim for lim in limits if lim.reported_on <= as_of]
    if not visible:
        return None

    active_candidates = sorted(
        [
            lim
            for lim in visible
            if lim.effective_on <= as_of and lim.effective_on <= decision_deadline
        ],
        key=lambda l: (l.effective_on, l.reported_on, l.limit_id),
        reverse=True,
    )
    between_limits = sorted(
        [
            lim
            for lim in visible
            if as_of < lim.effective_on <= decision_deadline
        ],
        key=lambda l: (l.effective_on, l.reported_on, l.limit_id),
    )
    after_deadline_limits = sorted(
        [lim for lim in visible if lim.effective_on > decision_deadline],
        key=lambda l: (l.effective_on, l.reported_on, l.limit_id),
    )

    active = active_candidates[0] if active_candidates else None
    superseded = active_candidates[1:] if len(active_candidates) > 1 else []
    ad_max_spend = active.max_spend_usd if active is not None else None
    rem_cap = active.remaining_capacity if active is not None else None

    return ResolvedAdLimit(
        active_limit=active,
        effective_between_as_of_and_deadline=between_limits,
        effective_after_deadline=after_deadline_limits,
        superseded_limits=superseded,
        ad_max_spend_usd=ad_max_spend,
        remaining_capacity=rem_cap,
        is_spend_capped_zero=(ad_max_spend is not None and ad_max_spend <= 0.0),
        is_capacity_exhausted=(rem_cap is not None and rem_cap <= 0),
        has_future_cycle_release=(len(between_limits) + len(after_deadline_limits) > 0),
    )


def compute_effective_cap(
    scope_max_spend_usd: float | None,
    resolved_limit: ResolvedAdLimit | None,
) -> tuple[float | None, bool]:
    """Compute effective USD cap and allocatability, verifying spend cap and capacity independently."""
    if resolved_limit is None:
        is_alloc = scope_max_spend_usd is None or scope_max_spend_usd > 0.0
        return scope_max_spend_usd, is_alloc

    # Visible limits exist only for future dates (effective_on > as_of / decision_deadline):
    # future-cycle capacity must never unlock current allocation.
    if resolved_limit.active_limit is None:
        return 0.0, False

    # Independent remaining_capacity == 0 blocks allocation even if spend cap > 0 or None.
    if resolved_limit.is_capacity_exhausted:
        return 0.0, False

    cap_candidates: list[float] = []
    if scope_max_spend_usd is not None:
        cap_candidates.append(scope_max_spend_usd)
    if resolved_limit.ad_max_spend_usd is not None:
        cap_candidates.append(resolved_limit.ad_max_spend_usd)
    effective_cap = min(cap_candidates) if cap_candidates else None

    rem_cap = resolved_limit.remaining_capacity
    is_alloc = (effective_cap is None or effective_cap > 0.0) and (
        rem_cap is None or rem_cap > 0
    )
    return effective_cap, is_alloc


def compute_primary_metric(
    request: MarketingRequest,
    spend_usd: float,
    outcomes: int | None,
    outcome_status: MetricStatus,
) -> tuple[float | int | None, str, MetricStatus]:
    """Compute primary metric value, unit, and status from spend and outcome counts."""
    obj = request.objective
    if obj == "cost_per_outcome":
        if outcomes is None:
            return None, "USD", outcome_status
        if outcomes == 0:
            return None, "USD", "unavailable"
        return round(spend_usd / outcomes, 2), "USD", outcome_status

    if obj == "max_confirmed_outcomes":
        if outcomes is None:
            return None, "count", outcome_status
        return outcomes, "count", outcome_status

    # obj == "net_value"
    if outcomes is None:
        return None, "USD", outcome_status
    if request.outcome_value_usd is not None:
        val = round(outcomes * request.outcome_value_usd - spend_usd, 2)
        return val, "USD", outcome_status
    return None, "USD", "unavailable"


def _roll_up_outcomes(
    outcomes: list[ResolvedOutcome | None],
) -> tuple[int | None, MetricStatus]:
    """Roll up per-delivery resolved outcomes with consistent status semantics.

    - "pending" wins first: the aggregate is not final while any delivery is
      awaiting settlement.
    - A missing report or a non-contributing "unavailable" record (placeholder,
      operational export, planning attribution, provisional draft) makes the
      total unknown -> (None, "unavailable"); its count never leaks into the sum.
    - Otherwise measured counts ("confirmed" and "partial_window") sum, and any
      partial window keeps the aggregate flagged "partial_window" so partial
      evidence never silently becomes confirmed. Counts are preserved verbatim
      (a measured zero stays zero).
    """
    if any(o is not None and o.status == "pending" for o in outcomes):
        return None, "pending"
    if any(o is None or o.status == "unavailable" for o in outcomes):
        return None, "unavailable"
    total = sum(o.count for o in outcomes if o is not None and o.count is not None)
    status: MetricStatus = (
        "partial_window"
        if any(o is not None and o.status == "partial_window" for o in outcomes)
        else "confirmed"
    )
    return total, status


def _build_delivery_evidence(
    store: DatasetStore,
    delivery: DeliveryRecord,
    request: MarketingRequest,
) -> DeliveryEvidence:
    ad = store.ads_by_id[delivery.ad_id]
    raw_outcomes = store.outcome_reports_by_delivery.get(delivery.delivery_id, [])
    primary_outcome, funnel_reports = resolve_outcome_reports(
        raw_outcomes,
        success_event=request.success_event,
        as_of=request.as_of,
        decision_deadline=request.decision_deadline,
    )
    raw_secondary = store.secondary_reports_by_delivery.get(delivery.delivery_id, [])
    secondary_report = resolve_secondary_report(
        raw_secondary,
        secondary_metric=request.secondary_metric,
        operator=request.secondary_operator,
        limit_pct=request.secondary_limit_pct,
        as_of=request.as_of,
        decision_deadline=request.decision_deadline,
    )

    if primary_outcome is None:
        p_val, p_unit, p_status = (
            None,
            "count" if request.objective == "max_confirmed_outcomes" else "USD",
            "unavailable",
        )
    else:
        p_val, p_unit, p_status = compute_primary_metric(
            request=request,
            spend_usd=delivery.spend_usd,
            outcomes=primary_outcome.count,
            outcome_status=primary_outcome.status,
        )

    segments = sorted(
        [
            seg
            for seg in store.video_segments_by_delivery.get(delivery.delivery_id, [])
            if seg.reported_on <= request.as_of
        ],
        key=lambda s: (s.segment_start_ms, s.segment_end_ms),
    )

    return DeliveryEvidence(
        delivery=delivery,
        ad=ad,
        primary_outcome=primary_outcome,
        funnel_reports=funnel_reports,
        secondary_report=secondary_report,
        primary_metric_name=request.objective,
        primary_metric_value=p_val,
        primary_metric_unit=p_unit,
        primary_metric_status=p_status,
        video_segments=segments,
    )


def _aggregate_scope_ad(
    store: DatasetStore,
    scope: CaseScope,
    ad_id: str,
    deliveries: list[DeliveryEvidence],
    request: MarketingRequest,
) -> ScopeAdAggregate:
    ad = store.ads_by_id[ad_id]
    total_spend = round(sum(d.delivery.spend_usd for d in deliveries), 2)

    total_outcomes, agg_outcome_status = _roll_up_outcomes(
        [d.primary_outcome for d in deliveries]
    )

    p_val, p_unit, p_status = compute_primary_metric(
        request=request,
        spend_usd=total_spend,
        outcomes=total_outcomes,
        outcome_status=agg_outcome_status,
    )

    sec_reports = [d.secondary_report for d in deliveries]
    if any(sr is None for sr in sec_reports):
        sec_num, sec_den, sec_rate, sec_status, sec_meets = None, None, None, "unavailable", None
    elif any(sr is not None and sr.status == "pending" for sr in sec_reports):
        sec_num, sec_den, sec_rate, sec_status, sec_meets = None, None, None, "pending", None
    elif any(sr is not None and sr.status == "unavailable" for sr in sec_reports):
        sec_num, sec_den, sec_rate, sec_status, sec_meets = None, None, None, "unavailable", None
    else:
        sec_num = sum(sr.numerator for sr in sec_reports if sr and sr.numerator is not None)
        sec_den = sum(sr.denominator for sr in sec_reports if sr and sr.denominator is not None)
        if sec_den == 0:
            sec_rate, sec_status, sec_meets = None, "unavailable", None
        else:
            exact_rate = 100.0 * sec_num / sec_den
            sec_rate = round(exact_rate, 2)
            sec_status = "confirmed"
            sec_meets = (
                exact_rate <= request.secondary_limit_pct
                if request.secondary_operator == "<="
                else exact_rate >= request.secondary_limit_pct
            )

    raw_limits = store.ad_limits_by_pair.get((scope.scope_id, ad_id), [])
    resolved_limit = resolve_ad_limits(
        raw_limits,
        as_of=request.as_of,
        decision_deadline=request.decision_deadline,
    )

    ad_max_spend: float | None = resolved_limit.ad_max_spend_usd if resolved_limit else None
    remaining_cap: int | None = resolved_limit.remaining_capacity if resolved_limit else None
    effective_cap, is_allocatable_cap = compute_effective_cap(
        scope.max_spend_usd, resolved_limit
    )

    return ScopeAdAggregate(
        scope_id=scope.scope_id,
        ad_id=ad_id,
        ad=ad,
        deliveries=deliveries,
        total_spend_usd=total_spend,
        total_qualifying_outcomes=total_outcomes,
        primary_metric_name=request.objective,
        primary_metric_value=p_val,
        primary_metric_unit=p_unit,
        primary_metric_status=p_status,
        secondary_numerator=sec_num,
        secondary_denominator=sec_den,
        secondary_rate_pct=sec_rate,
        secondary_status=sec_status,  # type: ignore[arg-type]
        secondary_meets_limit=sec_meets,
        ad_limit=resolved_limit,
        scope_max_spend_usd=scope.max_spend_usd,
        ad_max_spend_usd=ad_max_spend,
        effective_max_spend_usd=effective_cap,
        remaining_capacity=remaining_cap,
        is_allocatable_cap=is_allocatable_cap,
    )


def _build_ab_tests_for_case(
    store: DatasetStore,
    case_delivery_map: dict[str, DeliveryEvidence],
    request: MarketingRequest,
) -> tuple[list[ABTestComparison], list[EvidenceRef]]:
    """Build A/B comparisons visible at as_of, plus explicit exclusion flags.

    Every included A/B record satisfies reported_on <= as_of and every included
    arm delivery satisfies delivery_date <= as_of (both in-map deliveries and
    fallback deliveries outside case_delivery_map). An invalid delivery is
    excluded from its arm and explicitly flagged in the returned EvidenceRef
    list; a comparison whose arm loses all of its deliveries is dropped whole
    (a comparison without both arms cannot support a conclusion) and flagged as
    well. Multi-delivery randomized arms keep pooling their valid deliveries.
    """
    comparison_ids: set[str] = set()
    for did in case_delivery_map:
        comparison_ids.update(store.comparisons_by_delivery.get(did, []))

    results: list[ABTestComparison] = []
    exclusion_refs: list[EvidenceRef] = []
    flagged_ids: set[str] = set()

    def _flag(source_id: str, detail: str) -> None:
        if source_id not in flagged_ids:
            flagged_ids.add(source_id)
            exclusion_refs.append(EvidenceRef(source_id=source_id, detail=detail))

    for comp_id in sorted(comparison_ids):
        rows = [
            row
            for row in store.ab_tests_by_comparison.get(comp_id, [])
            if row.reported_on <= request.as_of
        ]
        if not rows:
            continue

        arms_grouped: dict[str, list] = defaultdict(list)
        for row in rows:
            arms_grouped[row.arm_id].append(row)

        arm_evidences: list[ABTestArmEvidence] = []
        included_rows: list = []
        dropped_comparison = False
        for arm_id in sorted(arms_grouped):
            arm_rows = arms_grouped[arm_id]
            # Delivery-date cutoff for every arm delivery (in-map and fallback):
            # a delivery dated after as_of must never contribute spend, outcomes
            # or secondary metrics to a comparison.
            valid_rows = []
            for row in arm_rows:
                delivery = store.deliveries_by_id.get(row.delivery_id)
                if delivery is not None and delivery.delivery_date <= request.as_of:
                    valid_rows.append(row)
                else:
                    when = delivery.delivery_date if delivery is not None else "unknown"
                    _flag(
                        row.delivery_id,
                        f"Excluded from A/B comparison {comp_id}, arm {arm_id}: delivery "
                        f"{row.delivery_id} has delivery_date {when} after as_of {request.as_of}.",
                    )
            if not valid_rows:
                _flag(
                    comp_id,
                    f"A/B comparison {comp_id} excluded from evidence: arm {arm_id} has no "
                    f"deliveries on or before as_of {request.as_of}.",
                )
                dropped_comparison = True
                break
            included_rows.extend(valid_rows)
            dids = [r.delivery_id for r in valid_rows]
            deliv_evs = [
                case_delivery_map[did]
                if did in case_delivery_map
                else _build_delivery_evidence(store, store.deliveries_by_id[did], request)
                for did in dids
            ]
            total_spend = round(sum(d.delivery.spend_usd for d in deliv_evs), 2)
            tot_out, p_status = _roll_up_outcomes([d.primary_outcome for d in deliv_evs])
            p_val, _, p_status = compute_primary_metric(
                request=request,
                spend_usd=total_spend,
                outcomes=tot_out,
                outcome_status=p_status,  # type: ignore[arg-type]
            )

            sec_reps = [d.secondary_report for d in deliv_evs]
            if any(sr is None for sr in sec_reps):
                s_num, s_den, s_rate, s_status, s_meets = None, None, None, "unavailable", None
            elif any(sr and sr.status == "pending" for sr in sec_reps):
                s_num, s_den, s_rate, s_status, s_meets = None, None, None, "pending", None
            elif any(sr and sr.status == "unavailable" for sr in sec_reps):
                s_num, s_den, s_rate, s_status, s_meets = None, None, None, "unavailable", None
            else:
                s_num = sum(sr.numerator for sr in sec_reps if sr and sr.numerator is not None)
                s_den = sum(sr.denominator for sr in sec_reps if sr and sr.denominator is not None)
                if s_den == 0:
                    s_rate, s_status, s_meets = None, "unavailable", None
                else:
                    exact = 100.0 * s_num / s_den
                    s_rate = round(exact, 2)
                    s_status = "confirmed"
                    s_meets = (
                        exact <= request.secondary_limit_pct
                        if request.secondary_operator == "<="
                        else exact >= request.secondary_limit_pct
                    )

            first = valid_rows[0]
            arm_evidences.append(
                ABTestArmEvidence(
                    arm_id=arm_id,
                    delivery_ids=dids,
                    scope_ids=sorted({d.delivery.scope_id for d in deliv_evs}),
                    ad_ids=sorted({d.delivery.ad_id for d in deliv_evs}),
                    assignment_method=first.assignment_method,
                    changed_element=first.changed_element,
                    held_fixed=first.held_fixed,
                    reported_on=max(r.reported_on for r in valid_rows),
                    total_spend_usd=total_spend,
                    total_qualifying_outcomes=tot_out,
                    primary_metric_value=p_val,
                    primary_metric_status=p_status,
                    secondary_numerator=s_num,
                    secondary_denominator=s_den,
                    secondary_rate_pct=s_rate,
                    secondary_status=s_status,  # type: ignore[arg-type]
                    secondary_meets_limit=s_meets,
                )
            )

        if dropped_comparison:
            continue

        results.append(
            ABTestComparison(
                comparison_id=comp_id,
                reported_on=max(r.reported_on for r in included_rows),
                arms=arm_evidences,
            )
        )
    return results, exclusion_refs


def _build_peer_benchmarks(
    store: DatasetStore,
    request: MarketingRequest,
) -> list[PeerBenchmarkEvidence]:
    peer_ads = [
        ad for ad in store.ads_by_campaign.get(request.campaign_id, []) if ad.ad_source == "peer"
    ]
    benchmarks: list[PeerBenchmarkEvidence] = []
    for pad in peer_ads:
        delivs = [
            _build_delivery_evidence(store, d, request)
            for d in store.deliveries_by_ad.get(pad.ad_id, [])
            if d.delivery_date <= request.as_of
        ]
        scopes = {
            d.delivery.scope_id: store.scopes_by_id[d.delivery.scope_id]
            for d in delivs
            if d.delivery.scope_id in store.scopes_by_id
        }
        benchmarks.append(PeerBenchmarkEvidence(ad=pad, deliveries=delivs, scopes=scopes))
    return benchmarks


def _collect_evidence_refs(
    request: MarketingRequest,
    eligible_scopes: list[ScopeEvidence],
    ineligible_scopes: list[ScopeEvidence],
    ab_tests: list[ABTestComparison],
    extra_refs: list[EvidenceRef] | None = None,
) -> list[EvidenceRef]:
    refs: list[EvidenceRef] = [
        EvidenceRef(
            source_id=request.case_id,
            detail=(
                f"Objective {request.objective}, budget ${request.budget_usd:g}, "
                f"cutoff {request.as_of}, secondary {request.secondary_metric} "
                f"{request.secondary_operator} {request.secondary_limit_pct:g}%."
            ),
        )
    ]
    seen_ids = {request.case_id}

    def _add(source_id: str, detail: str) -> None:
        if source_id not in seen_ids:
            seen_ids.add(source_id)
            refs.append(EvidenceRef(source_id=source_id, detail=detail))

    for scope_ev in eligible_scopes + ineligible_scopes:
        sc = scope_ev.scope
        loc = f"{sc.region}, {sc.country}" if sc.region else sc.country
        elig_label = "Eligible" if scope_ev.is_eligible else "Ineligible"
        cap_text = f" Spend cap ${sc.max_spend_usd:g}." if sc.max_spend_usd is not None else ""
        _add(sc.scope_id, f"{elig_label} placement in {loc} ({sc.channel}).{cap_text}")

        for agg in scope_ev.ad_aggregates:
            if agg.ad_limit and agg.ad_limit.active_limit:
                lim = agg.ad_limit.active_limit
                cap_str = f"${lim.max_spend_usd:g}" if lim.max_spend_usd is not None else "N/A"
                rem_str = f", remaining_capacity={lim.remaining_capacity}" if lim.remaining_capacity is not None else ""
                _add(
                    lim.limit_id,
                    f"Active ad limit for {lim.ad_id} in {lim.scope_id}: max_spend={cap_str}{rem_str} (effective {lim.effective_on}, reported {lim.reported_on}).",
                )
            if agg.ad_limit:
                for flim in agg.ad_limit.effective_after_deadline:
                    cap_str = f"${flim.max_spend_usd:g}" if flim.max_spend_usd is not None else "N/A"
                    _add(
                        flim.limit_id,
                        f"Future-cycle ad limit for {flim.ad_id} in {flim.scope_id}: max_spend={cap_str} (reported {flim.reported_on}, effective {flim.effective_on} after deadline {request.decision_deadline}; excluded from current allocation).",
                    )

        for dev in scope_ev.deliveries:
            d = dev.delivery
            _add(
                d.delivery_id,
                f"{d.ad_id} ran in {loc} on {d.delivery_date} and spent ${d.spend_usd:g} ({d.impressions} impressions, {d.clicks} clicks).",
            )
            if dev.primary_outcome:
                po = dev.primary_outcome
                _add(
                    po.report_id,
                    f"{po.event} ({po.status}): count={po.count} reported {po.reported_on}.",
                )
            if dev.secondary_report:
                sr = dev.secondary_report
                _add(
                    sr.report_id,
                    f"{sr.metric} ({sr.status}): {sr.numerator}/{sr.denominator} over {sr.window_days} days reported {sr.reported_on}.",
                )
            for seg in dev.video_segments:
                _add(
                    seg.segment_report_id,
                    f"Video segment {seg.segment_start_ms}-{seg.segment_end_ms}ms: {seg.playbacks_at_start} starts, {seg.cta_clicks} CTA clicks.",
                )

    for comp in ab_tests:
        _add(
            comp.comparison_id,
            f"Completed A/B comparison with {len(comp.arms)} arms reported {comp.reported_on}.",
        )

    for ref in extra_refs or []:
        _add(ref.source_id, ref.detail)

    return refs


def build_case_evidence(store: DatasetStore, request: MarketingRequest) -> CaseEvidence:
    """Assemble complete cutoff-filtered evidence for a single MarketingRequest."""
    brief = store.briefs_by_id[request.campaign_id]
    raw_scopes = store.scopes_by_case.get(request.case_id, [])

    eligible_scopes: list[ScopeEvidence] = []
    ineligible_scopes: list[ScopeEvidence] = []
    case_delivery_map: dict[str, DeliveryEvidence] = {}

    for scope in sorted(raw_scopes, key=lambda s: s.scope_id):
        raw_deliveries = [
            d
            for d in store.deliveries_by_scope.get(scope.scope_id, [])
            if d.delivery_date <= request.as_of
        ]
        raw_deliveries.sort(key=lambda d: (d.delivery_date, d.delivery_id))
        deliv_evs = [_build_delivery_evidence(store, d, request) for d in raw_deliveries]
        for dev in deliv_evs:
            case_delivery_map[dev.delivery.delivery_id] = dev

        by_ad: dict[str, list[DeliveryEvidence]] = defaultdict(list)
        for dev in deliv_evs:
            by_ad[dev.delivery.ad_id].append(dev)

        ad_aggs = [
            _aggregate_scope_ad(store, scope, ad_id, devs, request)
            for ad_id, devs in sorted(by_ad.items())
        ]

        scope_ev = ScopeEvidence(
            scope=scope,
            is_eligible=bool(scope.eligible == 1),
            scope_max_spend_usd=scope.max_spend_usd,
            deliveries=deliv_evs,
            ad_aggregates=ad_aggs,
        )
        if scope_ev.is_eligible:
            eligible_scopes.append(scope_ev)
        else:
            ineligible_scopes.append(scope_ev)

    ab_tests, ab_exclusion_refs = _build_ab_tests_for_case(store, case_delivery_map, request)
    peer_benchmarks = _build_peer_benchmarks(store, request)
    all_campaign_ads = list(store.ads_by_campaign.get(request.campaign_id, []))
    evidence_refs = _collect_evidence_refs(
        request, eligible_scopes, ineligible_scopes, ab_tests, ab_exclusion_refs
    )

    return CaseEvidence(
        request=request,
        brief=brief,
        eligible_scopes=eligible_scopes,
        ineligible_scopes=ineligible_scopes,
        ab_tests=ab_tests,
        peer_benchmarks=peer_benchmarks,
        all_campaign_ads=all_campaign_ads,
        evidence_refs=evidence_refs,
    )
