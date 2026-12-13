"""Generalizable validation of evidence retrieval & metrics against the 37 sample cases."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from data_loader import DatasetStore
from evidence import build_case_evidence


def _load_sample_outputs(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return {row["case_id"]: row for row in csv.DictReader(handle)}


def test_37_sample_metrics_and_eligibility_alignment() -> None:
    store = DatasetStore()
    expected_map = _load_sample_outputs(store.config.sample_output_csv)
    assert len(store.sample_requests) == 37
    assert len(expected_map) == 37

    for req in store.sample_requests:
        ev = build_case_evidence(store, req)
        exp = expected_map[req.case_id]

        # Build lookup from eligible scope_ad_aggregates
        agg_lookup = {
            (agg.scope_id, agg.ad_id): agg
            for scope_ev in ev.eligible_scopes
            for agg in scope_ev.ad_aggregates
        }

        # 1. Validate decision_metrics_json values/statuses against evidence engine
        exp_metrics = json.loads(exp["decision_metrics_json"])
        for m in exp_metrics:
            key = (m["scope"]["scope_id"], m["ad_variant_id"])
            assert key in agg_lookup, f"{req.case_id}: missing eligible pair {key}"
            agg = agg_lookup[key]

            if "spend_usd" in m and m["spend_usd"] is not None:
                assert abs(agg.total_spend_usd - float(m["spend_usd"])) <= 0.01, (
                    f"{req.case_id} {key}: spend {agg.total_spend_usd} != {m['spend_usd']}"
                )
            if "qualifying_outcomes" in m and m["qualifying_outcomes"] is not None:
                assert agg.total_qualifying_outcomes == m["qualifying_outcomes"], (
                    f"{req.case_id} {key}: outcomes {agg.total_qualifying_outcomes} != {m['qualifying_outcomes']}"
                )

            exp_p = m["primary"]
            assert agg.primary_metric_name == exp_p["name"]
            assert agg.primary_metric_status == exp_p["status"]
            if exp_p["value"] is None:
                assert agg.primary_metric_value is None
            else:
                assert agg.primary_metric_value is not None
                assert abs(float(agg.primary_metric_value) - float(exp_p["value"])) <= 0.02, (
                    f"{req.case_id} {key}: primary {agg.primary_metric_value} != {exp_p['value']}"
                )

            exp_s = m["secondary"]
            assert agg.secondary_status == exp_s["status"]
            assert agg.secondary_meets_limit == exp_s["meets_limit"]
            if exp_s["value"] is None:
                assert agg.secondary_rate_pct is None
            else:
                assert agg.secondary_rate_pct is not None
                assert abs(float(agg.secondary_rate_pct) - float(exp_s["value"])) <= 0.02, (
                    f"{req.case_id} {key}: secondary {agg.secondary_rate_pct} != {exp_s['value']}"
                )

        # 2. Validate analyzed A/B comparisons exist in retrieved ab_tests
        exp_comps = json.loads(exp["comparisons_json"])
        retrieved_comp_ids = {c.comparison_id for c in ev.ab_tests}
        for comp in exp_comps:
            if comp["status"] == "analyzed":
                cid = comp["comparison_id"]
                assert cid in retrieved_comp_ids, f"{req.case_id}: missing {cid}"

        # 3. Validate worked allocations obey eligibility, secondary limit, and caps
        exp_allocs = json.loads(exp["allocations_json"])
        for alloc in exp_allocs:
            key = (alloc["scope"]["scope_id"], alloc["ad_variant_id"])
            assert key in agg_lookup, f"{req.case_id}: allocated ineligible {key}"
            agg = agg_lookup[key]
            assert agg.secondary_meets_limit is True, f"{req.case_id}: {key} failed secondary"
            if agg.effective_max_spend_usd is not None:
                assert float(alloc["allocation_usd"]) <= agg.effective_max_spend_usd + 1e-6, (
                    f"{req.case_id}: {key} alloc {alloc['allocation_usd']} > cap {agg.effective_max_spend_usd}"
                )

        # 4. Validate every worked evidence_refs source_id is retrieved in CaseEvidence
        retrieved_sources = {r.source_id for r in ev.evidence_refs}
        retrieved_sources.update(ad.ad_id for ad in ev.all_campaign_ads)
        retrieved_sources.update(sc.scope.scope_id for sc in ev.eligible_scopes + ev.ineligible_scopes)
        for pb in ev.peer_benchmarks:
            retrieved_sources.add(pb.ad.ad_id)
            retrieved_sources.update(d.delivery.delivery_id for d in pb.deliveries)
        for ref in json.loads(exp["evidence_refs_json"]):
            assert ref["source_id"] in retrieved_sources, (
                f"{req.case_id}: missing source_id {ref['source_id']}"
            )
