"""Read-only SQLite, CSV, and campaign brief loader with integrity checks."""

from __future__ import annotations

import csv
import re
import sqlite3
from collections import defaultdict
from pathlib import Path

from pydantic import BaseModel

from config import AppConfig, DEFAULT_CONFIG
from schemas import (
    ABTestRow,
    AdLimit,
    AdRecord,
    CampaignBrief,
    CaseScope,
    DeliveryRecord,
    MarketingRequest,
    OutcomeReport,
    SecondaryReport,
    VideoSegmentMetric,
)


class IntegrityReport(BaseModel):
    """Summary of dataset loading and referential integrity checks."""

    tables_loaded: dict[str, int]
    briefs_loaded: int
    sample_requests_loaded: int
    scored_requests_loaded: int
    media_files_referenced: int
    media_files_on_disk: int
    missing_media_files: list[str]
    orphan_delivery_scopes: list[str]
    orphan_delivery_ads: list[str]
    orphan_outcome_deliveries: list[str]
    orphan_secondary_deliveries: list[str]
    orphan_ab_test_deliveries: list[str]
    orphan_video_deliveries: list[str]
    orphan_ad_limit_scopes: list[str]
    orphan_ad_limit_ads: list[str]
    cases_without_scopes: list[str]
    missing_campaign_briefs: list[str]

    @property
    def is_healthy(self) -> bool:
        return not any(
            [
                self.missing_media_files,
                self.orphan_delivery_scopes,
                self.orphan_delivery_ads,
                self.orphan_outcome_deliveries,
                self.orphan_secondary_deliveries,
                self.orphan_ab_test_deliveries,
                self.orphan_video_deliveries,
                self.orphan_ad_limit_scopes,
                self.orphan_ad_limit_ads,
                self.cases_without_scopes,
                self.missing_campaign_briefs,
            ]
        )


def _connect_readonly(path: Path) -> sqlite3.Connection:
    if not path.exists():
        raise FileNotFoundError(f"SQLite database not found: {path}")
    uri = f"{path.resolve().as_uri()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _parse_float(value: str) -> float | None:
    v = value.strip()
    return float(v) if v != "" else None


def _parse_campaign_brief(path: Path) -> CampaignBrief:
    raw = path.read_text(encoding="utf-8")
    lines = raw.splitlines()
    title = lines[0].lstrip("# ").strip() if lines else path.stem

    cid_match = re.search(r"\*\*Campaign ID\*\*\s+`([^`]+)`", raw)
    if not cid_match:
        raise ValueError(f"Missing Campaign ID in brief: {path}")
    campaign_id = cid_match.group(1).strip()

    about_match = re.search(
        r"## What the campaign is about\s+(.*?)\s+## Success criteria",
        raw,
        re.DOTALL,
    )
    about = about_match.group(1).strip() if about_match else ""

    def _bullet(label: str) -> str:
        m = re.search(rf"-\s+\*\*{re.escape(label)}\*\*\s+(.+)", raw)
        return m.group(1).strip() if m else ""

    return CampaignBrief(
        campaign_id=campaign_id,
        brand_slug=path.stem,
        title=title,
        about=about,
        primary_metric_text=_bullet("Primary metric"),
        qualifying_outcome_text=_bullet("Qualifying outcome"),
        total_budget_text=_bullet("Total budget"),
        testing_allowance_text=_bullet("Testing allowance"),
        decision_deadline_text=_bullet("Decision deadline"),
        raw_markdown=raw,
    )


def _load_requests_csv(path: Path) -> list[MarketingRequest]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return [
            MarketingRequest(
                case_id=row["case_id"],
                campaign_id=row["campaign_id"],
                question=row["question"],
                as_of=row["as_of"],
                decision_deadline=row["decision_deadline"],
                budget_usd=float(row["budget_usd"]),
                objective=row["objective"],  # type: ignore[arg-type]
                success_event=row["success_event"],
                outcome_value_usd=_parse_float(row["outcome_value_usd"]),
                incentive_cost_usd=_parse_float(row["incentive_cost_usd"]),
                secondary_metric=row["secondary_metric"],
                secondary_operator=row["secondary_operator"],  # type: ignore[arg-type]
                secondary_limit_pct=float(row["secondary_limit_pct"]),
            )
            for row in reader
        ]


class DatasetStore:
    """In-memory indexed view of all 8 SQLite databases, briefs, and request CSVs."""

    def __init__(self, config: AppConfig = DEFAULT_CONFIG) -> None:
        self.config = config
        self.table_counts: dict[str, int] = {}

        self.briefs_by_id: dict[str, CampaignBrief] = {}
        self.ads_by_id: dict[str, AdRecord] = {}
        self.ads_by_campaign: dict[str, list[AdRecord]] = defaultdict(list)

        self.scopes_by_id: dict[str, CaseScope] = {}
        self.scopes_by_case: dict[str, list[CaseScope]] = defaultdict(list)
        self.peer_scopes: list[CaseScope] = []

        self.ad_limits: list[AdLimit] = []
        self.ad_limits_by_pair: dict[tuple[str, str], list[AdLimit]] = defaultdict(list)
        self.ad_limits_by_scope: dict[str, list[AdLimit]] = defaultdict(list)

        self.deliveries_by_id: dict[str, DeliveryRecord] = {}
        self.deliveries_by_scope: dict[str, list[DeliveryRecord]] = defaultdict(list)
        self.deliveries_by_ad: dict[str, list[DeliveryRecord]] = defaultdict(list)

        self.outcome_reports: list[OutcomeReport] = []
        self.outcome_reports_by_delivery: dict[str, list[OutcomeReport]] = defaultdict(list)

        self.secondary_reports: list[SecondaryReport] = []
        self.secondary_reports_by_delivery: dict[str, list[SecondaryReport]] = defaultdict(list)

        self.ab_test_rows: list[ABTestRow] = []
        self.ab_tests_by_comparison: dict[str, list[ABTestRow]] = defaultdict(list)
        self.comparisons_by_delivery: dict[str, list[str]] = defaultdict(list)

        self.video_segments: list[VideoSegmentMetric] = []
        self.video_segments_by_delivery: dict[str, list[VideoSegmentMetric]] = defaultdict(list)

        self.sample_requests: list[MarketingRequest] = []
        self.scored_requests: list[MarketingRequest] = []

        self._load_all()

    def _load_all(self) -> None:
        self._load_briefs()
        self._load_requests()
        self._load_ads()
        self._load_case_scopes()
        self._load_ad_limits()
        self._load_deliveries()
        self._load_outcome_reports()
        self._load_secondary_reports()
        self._load_ab_tests()
        self._load_video_segments()

    def _load_briefs(self) -> None:
        for path in sorted(self.config.campaign_briefs_dir.glob("*.md")):
            brief = _parse_campaign_brief(path)
            self.briefs_by_id[brief.campaign_id] = brief

    def _load_requests(self) -> None:
        self.sample_requests = _load_requests_csv(self.config.sample_requests_csv)
        self.scored_requests = _load_requests_csv(self.config.scored_requests_csv)

    def _load_ads(self) -> None:
        with _connect_readonly(self.config.sqlite_paths["ads"]) as conn:
            rows = conn.execute(
                "SELECT ad_id, campaign_id, ad_copy, cta, media_path, ad_source, brand FROM ads"
            ).fetchall()
        self.table_counts["ads"] = len(rows)
        for row in rows:
            media_raw = row["media_path"] or ""
            media_files = [line.strip() for line in media_raw.splitlines() if line.strip()]
            ad = AdRecord(
                ad_id=row["ad_id"],
                campaign_id=row["campaign_id"],
                ad_copy=row["ad_copy"],
                cta=row["cta"],
                media_path=media_raw,
                media_files=media_files,
                ad_source=row["ad_source"],
                brand=row["brand"],
            )
            self.ads_by_id[ad.ad_id] = ad
            self.ads_by_campaign[ad.campaign_id].append(ad)

    def _load_case_scopes(self) -> None:
        with _connect_readonly(self.config.sqlite_paths["case_scopes"]) as conn:
            rows = conn.execute(
                """
                SELECT scope_id, case_id, country, region, audience, platform, channel,
                       device, os, language, age_band, eligible, max_spend_usd
                FROM case_scopes
                """
            ).fetchall()
        self.table_counts["case_scopes"] = len(rows)
        for row in rows:
            scope = CaseScope(**dict(row))
            self.scopes_by_id[scope.scope_id] = scope
            if scope.case_id is None:
                self.peer_scopes.append(scope)
            else:
                self.scopes_by_case[scope.case_id].append(scope)

    def _load_ad_limits(self) -> None:
        with _connect_readonly(self.config.sqlite_paths["ad_limits"]) as conn:
            rows = conn.execute(
                """
                SELECT limit_id, scope_id, ad_id, max_spend_usd, remaining_capacity,
                       effective_on, reported_on, reason
                FROM ad_limits
                """
            ).fetchall()
        self.table_counts["ad_limits"] = len(rows)
        for row in rows:
            lim = AdLimit(**dict(row))
            self.ad_limits.append(lim)
            self.ad_limits_by_pair[(lim.scope_id, lim.ad_id)].append(lim)
            self.ad_limits_by_scope[lim.scope_id].append(lim)

    def _load_deliveries(self) -> None:
        with _connect_readonly(self.config.sqlite_paths["delivery_report"]) as conn:
            rows = conn.execute(
                """
                SELECT delivery_id, scope_id, delivery_date, impressions, clicks,
                       interactions, video_starts, spend_usd, ad_id
                FROM delivery_report
                """
            ).fetchall()
        self.table_counts["delivery_report"] = len(rows)
        for row in rows:
            rec = DeliveryRecord(**dict(row))
            self.deliveries_by_id[rec.delivery_id] = rec
            self.deliveries_by_scope[rec.scope_id].append(rec)
            self.deliveries_by_ad[rec.ad_id].append(rec)

    def _load_outcome_reports(self) -> None:
        with _connect_readonly(self.config.sqlite_paths["outcome_reports"]) as conn:
            rows = conn.execute(
                """
                SELECT report_id, delivery_id, event, stage, count, reported_on,
                       settles_on, measurement_definition
                FROM outcome_reports
                """
            ).fetchall()
        self.table_counts["outcome_reports"] = len(rows)
        for row in rows:
            rep = OutcomeReport(**dict(row))
            self.outcome_reports.append(rep)
            self.outcome_reports_by_delivery[rep.delivery_id].append(rep)

    def _load_secondary_reports(self) -> None:
        with _connect_readonly(self.config.sqlite_paths["secondary_reports"]) as conn:
            rows = conn.execute(
                """
                SELECT report_id, delivery_id, metric, numerator, denominator,
                       window_days, reported_on, settles_on
                FROM secondary_reports
                """
            ).fetchall()
        self.table_counts["secondary_reports"] = len(rows)
        for row in rows:
            rep = SecondaryReport(**dict(row))
            self.secondary_reports.append(rep)
            self.secondary_reports_by_delivery[rep.delivery_id].append(rep)

    def _load_ab_tests(self) -> None:
        with _connect_readonly(self.config.sqlite_paths["ab_tests"]) as conn:
            rows = conn.execute(
                """
                SELECT comparison_id, arm_id, delivery_id, assignment_method,
                       changed_element, held_fixed, reported_on
                FROM ab_tests
                """
            ).fetchall()
        self.table_counts["ab_tests"] = len(rows)
        for row in rows:
            ab = ABTestRow(**dict(row))
            self.ab_test_rows.append(ab)
            self.ab_tests_by_comparison[ab.comparison_id].append(ab)
            if ab.comparison_id not in self.comparisons_by_delivery[ab.delivery_id]:
                self.comparisons_by_delivery[ab.delivery_id].append(ab.comparison_id)

    def _load_video_segments(self) -> None:
        with _connect_readonly(self.config.sqlite_paths["video_segment_metrics"]) as conn:
            rows = conn.execute(
                """
                SELECT segment_report_id, delivery_id, segment_start_ms, segment_end_ms,
                       playbacks_at_start, playbacks_at_end, cta_clicks, reported_on
                FROM video_segment_metrics
                """
            ).fetchall()
        self.table_counts["video_segment_metrics"] = len(rows)
        for row in rows:
            seg = VideoSegmentMetric(**dict(row))
            self.video_segments.append(seg)
            self.video_segments_by_delivery[seg.delivery_id].append(seg)

    def verify_integrity(self) -> IntegrityReport:
        """Verify referential integrity, media paths, brief links, and request coverage."""
        assert self.config.dataset_dir is not None
        referenced_media = {
            path for ad in self.ads_by_id.values() for path in ad.media_files
        }
        disk_media = {
            p.relative_to(self.config.dataset_dir).as_posix()
            for p in self.config.media_dir.rglob("*")
            if p.is_file()
        }
        missing_media = sorted(referenced_media - disk_media)

        all_requests = self.sample_requests + self.scored_requests
        cases_without_scopes = sorted(
            r.case_id for r in all_requests if not self.scopes_by_case.get(r.case_id)
        )
        missing_briefs = sorted(
            {
                r.campaign_id
                for r in all_requests
                if r.campaign_id not in self.briefs_by_id
            }
        )

        return IntegrityReport(
            tables_loaded=dict(self.table_counts),
            briefs_loaded=len(self.briefs_by_id),
            sample_requests_loaded=len(self.sample_requests),
            scored_requests_loaded=len(self.scored_requests),
            media_files_referenced=len(referenced_media),
            media_files_on_disk=len(disk_media),
            missing_media_files=missing_media,
            orphan_delivery_scopes=sorted(
                {
                    d.scope_id
                    for d in self.deliveries_by_id.values()
                    if d.scope_id not in self.scopes_by_id
                }
            ),
            orphan_delivery_ads=sorted(
                {
                    d.ad_id
                    for d in self.deliveries_by_id.values()
                    if d.ad_id not in self.ads_by_id
                }
            ),
            orphan_outcome_deliveries=sorted(
                {
                    o.delivery_id
                    for o in self.outcome_reports
                    if o.delivery_id not in self.deliveries_by_id
                }
            ),
            orphan_secondary_deliveries=sorted(
                {
                    s.delivery_id
                    for s in self.secondary_reports
                    if s.delivery_id not in self.deliveries_by_id
                }
            ),
            orphan_ab_test_deliveries=sorted(
                {
                    a.delivery_id
                    for a in self.ab_test_rows
                    if a.delivery_id not in self.deliveries_by_id
                }
            ),
            orphan_video_deliveries=sorted(
                {
                    v.delivery_id
                    for v in self.video_segments
                    if v.delivery_id not in self.deliveries_by_id
                }
            ),
            orphan_ad_limit_scopes=sorted(
                {
                    lim.scope_id
                    for lim in self.ad_limits
                    if lim.scope_id not in self.scopes_by_id
                }
            ),
            orphan_ad_limit_ads=sorted(
                {
                    lim.ad_id
                    for lim in self.ad_limits
                    if lim.ad_id not in self.ads_by_id
                }
            ),
            cases_without_scopes=cases_without_scopes,
            missing_campaign_briefs=missing_briefs,
        )
