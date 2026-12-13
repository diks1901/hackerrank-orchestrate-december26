"""Pydantic schemas for dataset records, resolved evidence, and output contract."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Raw Dataset Schemas
# ---------------------------------------------------------------------------


class MarketingRequest(BaseModel):
    """One row from marketing_requests.csv or sample_marketing_requests.csv."""

    case_id: str
    campaign_id: str
    question: str
    as_of: str
    decision_deadline: str
    budget_usd: float
    objective: Literal["cost_per_outcome", "net_value", "max_confirmed_outcomes"]
    success_event: str
    outcome_value_usd: float | None = None
    incentive_cost_usd: float | None = None
    secondary_metric: str
    secondary_operator: Literal["<=", ">="]
    secondary_limit_pct: float


class CampaignBrief(BaseModel):
    """Parsed campaign brief markdown file."""

    campaign_id: str
    brand_slug: str
    title: str
    about: str
    primary_metric_text: str
    qualifying_outcome_text: str
    total_budget_text: str
    testing_allowance_text: str
    decision_deadline_text: str
    raw_markdown: str


class CaseScope(BaseModel):
    """One row from case_scopes.sqlite."""

    scope_id: str
    case_id: str | None = None
    country: str
    region: str | None = None
    audience: str
    platform: str
    channel: str
    device: str | None = None
    os: str | None = None
    language: str | None = None
    age_band: str | None = None
    eligible: int | None = None
    max_spend_usd: float | None = None


class AdRecord(BaseModel):
    """One row from ads.sqlite."""

    ad_id: str
    campaign_id: str
    ad_copy: str | None = None
    cta: str | None = None
    media_path: str = ""
    media_files: list[str] = Field(default_factory=list)
    ad_source: Literal["campaign", "peer"]
    brand: str


class AdLimit(BaseModel):
    """One row from ad_limits.sqlite."""

    limit_id: str
    scope_id: str
    ad_id: str
    max_spend_usd: float | None = None
    remaining_capacity: int | None = None
    effective_on: str
    reported_on: str
    reason: str


class DeliveryRecord(BaseModel):
    """One row from delivery_report.sqlite."""

    delivery_id: str
    scope_id: str
    delivery_date: str
    impressions: int
    clicks: int
    interactions: int | None = None
    video_starts: int | None = None
    spend_usd: float
    ad_id: str


class OutcomeReport(BaseModel):
    """One row from outcome_reports.sqlite."""

    report_id: str
    delivery_id: str
    event: str
    stage: Literal["funnel", "outcome"]
    count: int | None = None
    reported_on: str
    settles_on: str | None = None
    measurement_definition: str | None = None


class SecondaryReport(BaseModel):
    """One row from secondary_reports.sqlite."""

    report_id: str
    delivery_id: str
    metric: str
    numerator: int | None = None
    denominator: int | None = None
    window_days: int
    reported_on: str
    settles_on: str | None = None


class ABTestRow(BaseModel):
    """One row from ab_tests.sqlite."""

    comparison_id: str
    arm_id: str
    delivery_id: str
    assignment_method: str
    changed_element: str
    held_fixed: str
    reported_on: str


class VideoSegmentMetric(BaseModel):
    """One row from video_segment_metrics.sqlite."""

    segment_report_id: str
    delivery_id: str
    segment_start_ms: int
    segment_end_ms: int
    playbacks_at_start: int
    playbacks_at_end: int
    cta_clicks: int | None = None
    reported_on: str


# ---------------------------------------------------------------------------
# Resolved Case Evidence Schemas (Temporal-Cutoff Filtered)
# ---------------------------------------------------------------------------


MetricStatus = Literal["confirmed", "pending", "unavailable", "partial_window", "projected"]


class ResolvedOutcome(BaseModel):
    """Latest valid outcome snapshot visible on or before as_of."""

    report_id: str
    event: str
    stage: Literal["funnel", "outcome"]
    count: int | None = None
    reported_on: str
    settles_on: str | None = None
    settles_before_deadline: bool | None = None
    measurement_definition: str | None = None
    status: MetricStatus
    superseded_report_ids: list[str] = Field(default_factory=list)


class ResolvedSecondary(BaseModel):
    """Latest valid secondary metric snapshot visible on or before as_of."""

    report_id: str
    metric: str
    numerator: int | None = None
    denominator: int | None = None
    rate_pct: float | None = None
    window_days: int
    reported_on: str
    settles_on: str | None = None
    settles_before_deadline: bool | None = None
    status: MetricStatus
    operator: Literal["<=", ">="]
    limit_pct: float
    meets_limit: bool | None = None
    superseded_report_ids: list[str] = Field(default_factory=list)


class ResolvedAdLimit(BaseModel):
    """Active and future-effective ad-specific limits visible on or before as_of."""

    active_limit: AdLimit | None = None
    effective_between_as_of_and_deadline: list[AdLimit] = Field(default_factory=list)
    effective_after_deadline: list[AdLimit] = Field(default_factory=list)
    superseded_limits: list[AdLimit] = Field(default_factory=list)
    ad_max_spend_usd: float | None = None
    remaining_capacity: int | None = None
    is_spend_capped_zero: bool = False
    is_capacity_exhausted: bool = False
    has_future_cycle_release: bool = False


class DeliveryEvidence(BaseModel):
    """One delivery joined with its ad, resolved reports, limits, and segments."""

    delivery: DeliveryRecord
    ad: AdRecord
    primary_outcome: ResolvedOutcome | None = None
    funnel_reports: list[ResolvedOutcome] = Field(default_factory=list)
    secondary_report: ResolvedSecondary | None = None
    primary_metric_name: str
    primary_metric_value: float | None = None
    primary_metric_unit: str
    primary_metric_status: MetricStatus
    video_segments: list[VideoSegmentMetric] = Field(default_factory=list)


class ScopeAdAggregate(BaseModel):
    """Aggregated view of an ad within a scope (handles multi-delivery arms/flights)."""

    scope_id: str
    ad_id: str
    ad: AdRecord
    deliveries: list[DeliveryEvidence] = Field(default_factory=list)
    total_spend_usd: float
    total_qualifying_outcomes: int | None = None
    primary_metric_name: str
    primary_metric_value: float | None = None
    primary_metric_unit: str
    primary_metric_status: MetricStatus
    secondary_numerator: int | None = None
    secondary_denominator: int | None = None
    secondary_rate_pct: float | None = None
    secondary_status: MetricStatus
    secondary_meets_limit: bool | None = None
    ad_limit: ResolvedAdLimit | None = None
    scope_max_spend_usd: float | None = None
    ad_max_spend_usd: float | None = None
    effective_max_spend_usd: float | None = None
    remaining_capacity: int | None = None
    is_allocatable_cap: bool = True


class ScopeEvidence(BaseModel):
    """All evidence for one scope belonging to a case."""

    scope: CaseScope
    is_eligible: bool
    scope_max_spend_usd: float | None = None
    deliveries: list[DeliveryEvidence] = Field(default_factory=list)
    ad_aggregates: list[ScopeAdAggregate] = Field(default_factory=list)


class ABTestArmEvidence(BaseModel):
    """One arm of a completed A/B comparison visible at as_of."""

    arm_id: str
    delivery_ids: list[str]
    scope_ids: list[str]
    ad_ids: list[str]
    assignment_method: str
    changed_element: str
    held_fixed: str
    reported_on: str
    total_spend_usd: float
    total_qualifying_outcomes: int | None = None
    primary_metric_value: float | None = None
    primary_metric_status: MetricStatus
    secondary_numerator: int | None = None
    secondary_denominator: int | None = None
    secondary_rate_pct: float | None = None
    secondary_status: MetricStatus
    secondary_meets_limit: bool | None = None


class ABTestComparison(BaseModel):
    """Completed A/B test linked to deliveries in this case."""

    comparison_id: str
    reported_on: str
    arms: list[ABTestArmEvidence] = Field(default_factory=list)


class PeerBenchmarkEvidence(BaseModel):
    """Peer creative and optional peer deliveries/reports for the campaign."""

    ad: AdRecord
    deliveries: list[DeliveryEvidence] = Field(default_factory=list)
    scopes: dict[str, CaseScope] = Field(default_factory=dict)


class EvidenceRef(BaseModel):
    """Citation item matching evidence_refs_json."""

    source_id: str
    detail: str


class CaseEvidence(BaseModel):
    """Complete temporally filtered evidence package for one MarketingRequest."""

    request: MarketingRequest
    brief: CampaignBrief
    eligible_scopes: list[ScopeEvidence] = Field(default_factory=list)
    ineligible_scopes: list[ScopeEvidence] = Field(default_factory=list)
    ab_tests: list[ABTestComparison] = Field(default_factory=list)
    peer_benchmarks: list[PeerBenchmarkEvidence] = Field(default_factory=list)
    all_campaign_ads: list[AdRecord] = Field(default_factory=list)
    evidence_refs: list[EvidenceRef] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Output Contract Schemas (output.csv)
# ---------------------------------------------------------------------------


class ScopeRef(BaseModel):
    scope_id: str


class AllocationItem(BaseModel):
    ad_variant_id: str
    scope: ScopeRef
    allocation_usd: float | int


class PrimaryMetricOut(BaseModel):
    name: str
    value: float | int | None
    unit: str
    status: MetricStatus


class SecondaryMetricOut(BaseModel):
    name: str
    value: float | int | None
    unit: str
    status: MetricStatus
    operator: Literal["<=", ">="]
    limit: float | int
    meets_limit: bool | None
    numerator: int | None = None
    denominator: int | None = None


class DecisionMetricItem(BaseModel):
    ad_variant_id: str
    scope: ScopeRef
    spend_usd: float | int | None = None
    qualifying_outcomes: int | None = None
    primary: PrimaryMetricOut
    secondary: SecondaryMetricOut


class CreativeRecommendation(BaseModel):
    ad_variant_id: str | None
    element: str
    proposed_change: str
    reference: str | None = None
    reason: str | None = None
    source_id: str | None = None


class ComparisonItem(BaseModel):
    status: Literal["analyzed", "proposed"]
    comparison_id: str | None = None
    arms: list[str]
    varied: list[str]
    held_fixed: list[str]
    finding: str | None = None
    decision_rule: str | None = None
    estimated_cost_usd: float | int | None = None
    available_for_test_usd: float | int | None = None
    fits_budget: bool | None = None
    fits_deadline: bool | None = None


class CampaignPlanRow(BaseModel):
    case_id: str
    allocations_json: list[AllocationItem]
    unallocated_budget_usd: float | int
    decision_metrics_json: list[DecisionMetricItem]
    creative_recommendations_json: list[CreativeRecommendation]
    comparisons_json: list[ComparisonItem]
    evidence_refs_json: list[EvidenceRef]
    rationale: str
