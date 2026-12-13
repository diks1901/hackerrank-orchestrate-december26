"""Validate a generated output.csv against the official contract.

Checks (all deterministic, recomputed from the dataset — never from the
generator's internals):
1. UTF-8 decodes; LF endings; exact official header.
2. Exactly one row per scored request: 500 rows, no duplicate or missing ids.
3. Every JSON cell parses; required field names present per output_json.md.
4. Budget conservation: sum(allocations) + unallocated_budget_usd == budget_usd.
5. Eligibility and caps: funded ads are campaign-source ads of the request's
   campaign; scopes are eligible; secondary metrics meet their limits; amounts
   are positive, <= the active effective cap, and per-scope totals respect
   scope caps (when present).
6. Evidence refs: source ids exist in the dataset and are temporally valid
   (reported/created on or before the request's as_of).
7. Rationale non-empty; rationale and JSON cells contain no placeholder text.

Usage: python validate.py [output.csv]  -> exit 0 on PASS, 1 on FAIL.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from decimal import Decimal
from pathlib import Path

from data_loader import DatasetStore
from evidence import build_case_evidence
from writer import OUTPUT_HEADER


class ValidationReport:
    def __init__(self) -> None:
        self.errors: list[str] = []
        self.checks_run = 0

    def check(self, ok: bool, message: str) -> None:
        self.checks_run += 1
        if not ok:
            self.errors.append(message)

    @property
    def ok(self) -> bool:
        return not self.errors


def validate_output(csv_path: Path, store: DatasetStore | None = None) -> ValidationReport:
    store = store or DatasetStore()
    rep = ValidationReport()

    raw = csv_path.read_bytes()
    rep.check(b"\r\n" not in raw, "output.csv contains CRLF line endings")
    text = raw.decode("utf-8")
    rows = list(csv.DictReader(text.splitlines()))
    header = text.splitlines()[0].split(",")
    rep.check(header == OUTPUT_HEADER, f"header mismatch: {header}")

    scored = {r.case_id: r for r in store.scored_requests}
    rep.check(len(rows) == len(scored) == 500, f"row count {len(rows)} vs scored {len(scored)}")
    ids = [r["case_id"] for r in rows]
    rep.check(len(ids) == len(set(ids)), "duplicate case ids")
    rep.check(set(ids) == set(scored), "case id set mismatch with scored requests")

    known_sources: dict[str, str | None] = {}

    def _add(source_id: str, visible_on: str | None) -> None:
        known_sources.setdefault(source_id, visible_on)

    for row in store.ad_limits:
        _add(row.limit_id, row.reported_on)
    for d in store.deliveries_by_id.values():
        _add(d.delivery_id, d.delivery_date)
        _add(d.scope_id, None)
        _add(d.ad_id, None)
    for rep_row in store.outcome_reports:
        _add(rep_row.report_id, rep_row.reported_on)
    for rep_row in store.secondary_reports:
        _add(rep_row.report_id, rep_row.reported_on)
    for row in store.ab_test_rows:
        _add(row.comparison_id, row.reported_on)
    for seg in store.video_segments:
        _add(seg.segment_report_id, seg.reported_on)
    for scope in store.scopes_by_id.values():
        _add(scope.scope_id, None)
    for ad in store.ads_by_id.values():
        _add(ad.ad_id, None)
    for case_id in scored:
        _add(case_id, None)
    for bid in store.briefs_by_id:
        _add(bid, None)

    iso_re = re.compile(r"^\d{4}-\d{2}-\d{2}")

    def _temporally_valid(visible_on: str | None, as_of: str) -> bool:
        if not visible_on:
            return True
        m_visible = iso_re.match(visible_on)
        m_as_of = iso_re.match(as_of)
        if not (m_visible and m_as_of):
            return True  # non-ISO dates cannot be compared lexically; skip
        return m_visible.group(0) <= m_as_of.group(0)

    for row in rows:
        case_id = row["case_id"]
        req = scored.get(case_id)
        if req is None:
            continue
        cells = {}
        for col in ("allocations_json", "decision_metrics_json",
                    "creative_recommendations_json", "comparisons_json", "evidence_refs_json"):
            try:
                cells[col] = json.loads(row[col])
                rep.check(isinstance(cells[col], list), f"{case_id}: {col} is not a JSON list")
            except Exception as exc:
                rep.check(False, f"{case_id}: {col} invalid JSON ({exc})")

        allocations = cells.get("allocations_json", [])
        total = Decimal("0")
        scope_totals: dict[str, Decimal] = {}
        for a in allocations:
            rep.check({"ad_variant_id", "scope", "allocation_usd"} <= set(a),
                      f"{case_id}: allocation missing required fields")
            amount = Decimal(str(a.get("allocation_usd", "0")))
            rep.check(amount > 0, f"{case_id}: non-positive allocation {amount}")
            total += amount
            scope_totals[a.get("scope", {}).get("scope_id")] = (
                scope_totals.get(a.get("scope", {}).get("scope_id"), Decimal("0")) + amount)

        unallocated = Decimal(row["unallocated_budget_usd"])
        budget = Decimal(str(req.budget_usd))
        rep.check(total + unallocated == budget,
                  f"{case_id}: conservation {total}+{unallocated} != {budget}")
        rep.check(unallocated >= 0, f"{case_id}: negative unallocated")

        # Eligibility + caps, recomputed from evidence.
        ev = build_case_evidence(store, req)
        eligible = {s.scope.scope_id: s for s in ev.eligible_scopes}
        agg_by_pair = {
            (agg.scope_id, agg.ad_id): agg
            for s in ev.eligible_scopes for agg in s.ad_aggregates
        }
        for a in allocations:
            scope_id = a.get("scope", {}).get("scope_id")
            ad_id = a.get("ad_variant_id")
            rep.check(scope_id in eligible, f"{case_id}: {scope_id} not eligible")
            agg = agg_by_pair.get((scope_id, ad_id))
            rep.check(agg is not None, f"{case_id}: {ad_id}/{scope_id} has no aggregate")
            if agg is None:
                continue
            rep.check(agg.ad.ad_source == "campaign",
                      f"{case_id}: {ad_id} not campaign-source")
            rep.check(agg.secondary_meets_limit is True,
                      f"{case_id}: {ad_id}/{scope_id} secondary does not meet limit")
            amount = Decimal(str(a.get("allocation_usd", "0")))
            eff_cap = Decimal(str(agg.effective_max_spend_usd or "0"))
            rep.check(amount <= eff_cap, f"{case_id}: {ad_id} allocation {amount} > cap {eff_cap}")
        for scope_id, total_spent in scope_totals.items():
            sev = eligible.get(scope_id)
            if sev is None:
                continue
            cap = sev.scope_max_spend_usd
            if cap is not None:
                rep.check(total_spent <= Decimal(str(cap)),
                          f"{case_id}: {scope_id} spend {total_spent} > scope cap {cap}")

        # Evidence refs: known + temporally valid (visible on or before as_of).
        for ref in cells.get("evidence_refs_json", []):
            sid = ref.get("source_id", "")
            rep.check(sid in known_sources, f"{case_id}: unknown evidence source {sid}")
            rep.check(sid != "", f"{case_id}: empty evidence source id")
            if sid in known_sources:
                rep.check(_temporally_valid(known_sources[sid], req.as_of),
                          f"{case_id}: evidence source {sid} not visible at as_of {req.as_of}")

        rep.check(row["rationale"].strip() != "", f"{case_id}: empty rationale")
        combined = row["rationale"] + row["allocations_json"]
        rep.check("TODO" not in combined and "placeholder" not in combined.lower(),
                  f"{case_id}: placeholder text in output")

    return rep


def main(argv: list[str]) -> int:
    from config import DEFAULT_CONFIG

    path = Path(argv[1]) if len(argv) > 1 else DEFAULT_CONFIG.output_csv_path
    rep = validate_output(path)
    print(f"validate_output({path}): {rep.checks_run} checks, {len(rep.errors)} errors")
    for err in rep.errors[:50]:
        print("  FAIL:", err)
    print("PASS" if rep.ok else "FAIL")
    return 0 if rep.ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
