"""Allocator tests: special economic modes, sample parity, invariants.

Uses real dataset rows as read-only dependencies where the challenge provides
them (the sanctioned 37-sample parity set; case_293/case_442 MC-3 fixtures;
case_59 NV-2 fixture). No production rule may reference a case id - one test
enforces that mechanically.
"""

from __future__ import annotations

import csv
import json
import re
from decimal import Decimal
from pathlib import Path

import pytest

from allocator import (
    AllocationDirectives,
    allocate_request,
    allocate_mc3_fixed_options,
    build_candidates,
)
from data_loader import DatasetStore
from reasoning import extract_directives

STORE = DatasetStore()
REQS_BY_CASE = {r.case_id: r for r in STORE.sample_requests + STORE.scored_requests}


def _case(case_id: str):
    return REQS_BY_CASE[case_id]


def _alloc_pairs(res):
    return sorted((i.ad_variant_id, i.scope_id, i.allocation_usd) for i in res.items)


# ---------------------------------------------------------------------------
# Sample parity (sanctioned exact target) + conservation
# ---------------------------------------------------------------------------


def test_all_37_samples_exact_parity_and_conservation():
    sample_rows = list(csv.DictReader(open(STORE.config.dataset_dir / "sample_output.csv")))
    assert len(sample_rows) == 37
    for row in sample_rows:
        req = _case(row["case_id"])
        res, _ev = allocate_request(STORE, req, AllocationDirectives())
        want = sorted(
            (a["ad_variant_id"], a["scope"]["scope_id"], Decimal(str(a["allocation_usd"])))
            for a in json.loads(row["allocations_json"])
        )
        assert _alloc_pairs(res) == want, row["case_id"]
        assert res.unallocated_budget_usd == Decimal(row["unallocated_budget_usd"])
        assert res.check_invariant()


def test_scored_smoke_conservation_and_caps():
    for req in STORE.scored_requests[:60]:
        res, ev = allocate_request(STORE, req, AllocationDirectives())
        assert res.check_invariant(), req.case_id
        eff_caps = {
            (agg.scope_id, agg.ad_id): Decimal(str(agg.effective_max_spend_usd or 0))
            for s in ev.eligible_scopes for agg in s.ad_aggregates
        }
        for item in res.items:
            assert item.allocation_usd > 0
            assert item.allocation_usd <= eff_caps[(item.scope_id, item.ad_variant_id)]


# ---------------------------------------------------------------------------
# G. NV-2: at most one complete positive-net reservation block, or none
# ---------------------------------------------------------------------------


def _nv2_case_id() -> str:
    for req in STORE.scored_requests:
        if "reservation" in req.question.lower() and req.incentive_cost_usd:
            return req.case_id
    raise AssertionError("no NV-2 reservation case found")


def test_nv2_extracts_signed_blocks_and_rejects_revisions():
    case_id = _nv2_case_id()
    req = _case(case_id)
    interp = extract_directives(req, STORE)
    assert interp.directives.mode == "nv2_reservation"
    blocks = {(b.scope_id, b.ad_id): b for b in interp.directives.nv2_blocks}
    assert blocks, "signed finance terms should yield reservation blocks"
    # Every extracted block must come from an approved signed row, never from a
    # "Not approved for the current booking" revision row.
    for block in blocks.values():
        source = next(l for l in STORE.ad_limits if l.limit_id == block.source_id)
        assert "signed account finance terms" in (source.reason or "").lower()
        assert "not approved" not in (source.reason or "").lower()


def test_nv2_allocates_at_most_one_block_with_conservation():
    case_id = _nv2_case_id()
    req = _case(case_id)
    interp = extract_directives(req, STORE)
    res, ev = allocate_request(STORE, req, interp.directives)
    assert res.mode == "nv2_reservation"
    assert len(res.items) <= 1
    assert res.check_invariant()
    if res.items:
        item = res.items[0]
        block = next(
            b for b in interp.directives.nv2_blocks
            if (b.scope_id, b.ad_id) == (item.scope_id, item.ad_variant_id)
        )
        assert item.allocation_usd == block.reservation_price
        # Full-budget alternative: price fits the budget.
        assert block.reservation_price <= res.budget_usd
    else:
        assert res.unallocated_budget_usd == res.budget_usd
        assert any("positive net value" in n or "positive" in n for n in res.notes)


# ---------------------------------------------------------------------------
# H. MC-2: one complete indivisible booking or none
# ---------------------------------------------------------------------------


def _mc2_cases() -> list[str]:
    out = []
    for req in STORE.scored_requests:
        q = req.question.lower()
        if "no partial blocks" in q and "bundle" not in q:
            out.append(req.case_id)
    return out


def test_mc2_signed_quote_beats_provisional_and_books_once():
    case_ids = _mc2_cases()
    assert case_ids, "expected indivisible booking questions in the scored set"
    for case_id in case_ids[:3]:
        req = _case(case_id)
        interp = extract_directives(req, STORE)
        assert interp.directives.mode == "mc2_booking", case_id
        bookings = interp.directives.mc2_bookings
        for b in bookings:
            source = next(l for l in STORE.ad_limits if l.limit_id == b.source_id)
            assert "signed indivisible booking" in (source.reason or "").lower()
        res, _ev = allocate_request(STORE, req, interp.directives)
        assert res.mode == "mc2_booking"
        assert len(res.items) <= 1, "booking is indivisible: one block or none"
        assert res.check_invariant()
        if res.items:
            item = res.items[0]
            quote = next(
                b for b in bookings
                if (b.scope_id, b.ad_id) == (item.scope_id, item.ad_variant_id)
            )
            assert item.allocation_usd == quote.quote_price
        else:
            assert res.unallocated_budget_usd == res.budget_usd


# ---------------------------------------------------------------------------
# I. MC-3: fixed options, whole options only, never partial
# ---------------------------------------------------------------------------


def test_mc3_case_293_both_standalones_combined_rate_equality():
    req = _case("case_293")
    interp = extract_directives(req, STORE)
    assert interp.directives.mode == "mc3_fixed_options"
    res, _ev = allocate_request(STORE, req, interp.directives)
    assert res.check_invariant()
    pairs = _alloc_pairs(res)
    # Standalone options only (the bundle overlaps both). 12+8 outcomes / $120.
    ads = {p[0] for p in pairs}
    assert ads == {"ad_12", "ad_13"}
    assert res.unallocated_budget_usd == Decimal("0")
    assert sum(p[2] for p in pairs) == Decimal("120")
    # Combined secondary 4/40 == 10.00% passes <= 10 exactly (equality rule).
    from economics import evaluate_fixed_options

    result = evaluate_fixed_options(interp.directives.fixed_options, interp.directives.option_constraints)
    assert result.best is not None
    assert result.best.combined_events == 4
    assert result.best.combined_exposures == 40
    assert result.best.combined_meets_limit is True


def test_mc3_case_442_bundle_only_due_to_per_market_cap():
    req = _case("case_442")
    interp = extract_directives(req, STORE)
    assert interp.directives.mode == "mc3_fixed_options"
    assert interp.directives.option_constraints.per_market_limit_pct == Decimal("12")
    res, _ev = allocate_request(STORE, req, interp.directives)
    assert res.check_invariant()
    pairs = _alloc_pairs(res)
    # Only the bundle can satisfy the 12% per-market cap (standalone Seattle
    # is 3/20 = 15%). Whole options: the two legs of the bundle.
    assert sorted(p[0] for p in pairs) == ["ad_12", "ad_13"]
    assert sum(p[2] for p in pairs) == Decimal("100")
    assert res.unallocated_budget_usd == Decimal("20")


def test_mc3_never_funds_partial_options():
    req = _case("case_293")
    interp = extract_directives(req, STORE)
    res = allocate_mc3_fixed_options(req, interp.directives)
    assert res.check_invariant()
    by_id = {o.option_id: o for o in interp.directives.fixed_options}
    s2m = {v: k for k, v in interp.directives.market_scope_map.items()}
    funded = sorted((i.ad_variant_id, s2m.get(i.scope_id, i.scope_id), i.allocation_usd) for i in res.items)
    # Funding must equal whole options exactly: some conflict-free subset of
    # options whose legs match the funded items one-for-one (no partials).
    from itertools import combinations

    matched = False
    for size in range(len(by_id) + 1):
        for combo in combinations(by_id.values(), size):
            if any(b.option_id in a.conflicts_with or a.option_id in b.conflicts_with
                   for a, b in combinations(combo, 2)):
                continue
            legs = sorted((leg.ad_id, leg.market, leg.spend) for o in combo for leg in o.legs)
            if legs == funded:
                matched = True
    assert matched, f"funded items {funded} are not whole options"


# ---------------------------------------------------------------------------
# Directive handling + genericity guards
# ---------------------------------------------------------------------------


def test_directives_are_never_silently_ignored():
    req = STORE.scored_requests[0]
    directives = AllocationDirectives(restricted_ad_ids=["ad_0000"])
    res, _ev = allocate_request(STORE, req, directives)
    assert all(i.ad_variant_id != "ad_0000" for i in res.items)
    hold = AllocationDirectives(hold_unallocated=True)
    res2, _ev = allocate_request(STORE, req, hold)
    assert res2.items == [] and res2.unallocated_budget_usd == res2.budget_usd


def test_production_modules_contain_no_case_id_rules():
    code_dir = Path(__file__).resolve().parent.parent
    for name in ("allocator.py", "planner.py", "writer.py", "reasoning.py", "main.py"):
        source = (code_dir / name).read_text(encoding="utf-8")
        hits = re.findall(r"case_\d+", source)
        assert hits == [], f"{name} references case ids: {hits}"
