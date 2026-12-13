"""Structured AI reasoning layer (question directives, briefs, evidence narrative).

This module is the "AI" tier of the agent, kept strictly separate from the
deterministic numbers:

- ``extract_directives`` interprets the request's question into structured
  ``AllocationDirectives`` (mode, ordering, gates, restrictions, signed terms).
  The extractor is a transparent rules-based reader: every extraction carries
  the matched phrase and a confidence of "explicit" or "inferred", and any
  instruction that cannot be expressed is echoed into ``notes`` so the
  allocator/planner surfaces it instead of silently dropping it.
- ``StructuredReasoningEngine`` builds the human-readable reasoning package
  (question directives, campaign brief summary, evidence-backed rationale)
  deterministically from verified evidence only.
- ``ModelReasoningEngine`` optionally uses a free-tier hosted model
  (Google Gemini free tier, per config) for *narrative polish only*. Numbers,
  eligibility, caps, and budget always come from the deterministic engines.
  When no model is configured or reachable it raises ``ReasoningUnavailable``
  and the caller falls back to the structured engine. Usage is counted in
  ``UsageLog`` so evaluation/usage_report.md can account for it honestly.

No fabrications: model output is never presented as model output when the
fallback ran, and deterministic text is never claimed to be model-written.
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, Field

from allocator import AllocationDirectives, BookingQuote, ReservationBlock
from config import DEFAULT_CONFIG, AppConfig
from data_loader import DatasetStore
from economics import D
from schemas import CaseEvidence, MarketingRequest

# ---------------------------------------------------------------------------
# Usage accounting (honest reporting for usage_report.md)
# ---------------------------------------------------------------------------


class UsageLog(BaseModel):
    """Counts reasoning-resource usage for one pipeline run."""

    model_name: str = "none (deterministic fallback)"
    model_calls: int = 0
    model_chars_in: int = 0
    model_chars_out: int = 0
    fallback_used: bool = True
    notes: list[str] = Field(default_factory=list)


class ReasoningUnavailable(RuntimeError):
    """Raised when a requested model-backed reasoning step cannot run."""


# ---------------------------------------------------------------------------
# Question interpretation
# ---------------------------------------------------------------------------


class ExtractedDirective(BaseModel):
    """One interpreted question instruction with its provenance."""

    name: str
    value: str
    source_phrase: str
    confidence: Literal["explicit", "inferred"] = "explicit"


class QuestionInterpretation(BaseModel):
    """Structured reading of one question, for audit and the rationale."""

    directives: AllocationDirectives
    extracted: list[ExtractedDirective] = Field(default_factory=list)
    unparsed_instructions: list[str] = Field(default_factory=list)


_NV3_QUESTION_TERMS_RE = re.compile(
    r"\$(?P<v1>\d+(?:\.\d+)?)\s*per qualifying unit\s+for\s+(?P<ad1>ad_\d+)"
    r"(?:\s+and\s+\$(?P<v2>\d+(?:\.\d+)?)\s*(?:per qualifying unit\s+)?for\s+(?P<ad2>ad_\d+))?",
    re.IGNORECASE,
)
_ORDER_ADS_RE = re.compile(r"(ad_\d+)(?:\s*,\s*|\s+and\s+|\s+then\s+)(ad_\d+)", re.IGNORECASE)
_MIN_CONFIRMED_RE = re.compile(r"at least\s+(\d+)\s+confirmed outcomes?", re.IGNORECASE)
_EXCLUDE_AD_RE = re.compile(r"do not (?:use|fund|allocate)\s+(ad_\d+)", re.IGNORECASE)


def extract_directives(request: MarketingRequest, store: DatasetStore, ev=None) -> QuestionInterpretation:
    """Deterministically interpret a question into allocation directives.

    The mapping between question families and engine modes is documented and
    generic (no case ids): signed per-unit contribution questions -> NV-3 terms;
    "reserve"/"reservation" full-budget blocks with incentives -> NV-2 mode;
    indivisible "booking" quotes -> MC-2 mode; "multivariate"/"bundle" fixed
    options -> MC-3 mode; everything else -> generic rollout.
    """
    q = request.question
    ql = q.lower()
    d = AllocationDirectives()
    extracted: list[ExtractedDirective] = []
    unparsed: list[str] = []

    # --- mode selection (generic question families, checked most specific first)
    if ("multivariate" in ql or "fixed option" in ql or "bundle" in ql) and "option" in ql:
        d.mode = "mc3_fixed_options"
        extracted.append(ExtractedDirective(name="mode", value="mc3_fixed_options",
                                            source_phrase="fixed option/bundle wording"))
        opts, cons, unparsed_opts, market_map = _extract_mc3(request, store, ev)
        d.fixed_options = opts
        d.option_constraints = cons
        d.market_scope_map = market_map
        unparsed.extend(unparsed_opts)
    elif (
        "no partial blocks" in ql
        or ("complete block at its signed amount" in ql and "quoted budget" in ql)
        or ("indivisible" in ql and ("booking" in ql or "quote" in ql))
    ):
        d.mode = "mc2_booking"
        extracted.append(ExtractedDirective(name="mode", value="mc2_booking",
                                            source_phrase="complete block at its signed amount wording"))
        d.mc2_bookings = _extract_mc2_bookings(request, store)
        if not d.mc2_bookings:
            unparsed.append("booking quotes could not be parsed from ad limits")
    elif "reservation price" in ql or "reservations are full-budget" in ql:
        d.mode = "nv2_reservation"
        extracted.append(ExtractedDirective(name="mode", value="nv2_reservation",
                                            source_phrase="reservation price wording"))
        d.nv2_blocks = _extract_nv2_blocks(request, store)
        if not d.nv2_blocks:
            unparsed.append("reservation blocks could not be parsed from ad limits")

    # --- signed per-unit terms (NV-3) ----------------------------------
    terms = {}
    for m in _NV3_QUESTION_TERMS_RE.finditer(q):
        terms[m.group("ad1")] = Decimal(m.group("v1"))
        if m.group("ad2") and m.group("v2"):
            terms[m.group("ad2")] = Decimal(m.group("v2"))
    if terms:
        d.nv3_terms = terms
        d.nv3_effective_on = request.as_of
        extracted.append(ExtractedDirective(
            name="nv3_terms", value=str({k: str(v) for k, v in terms.items()}),
            source_phrase="signed per qualifying unit terms"))

    # --- ordering -------------------------------------------------------
    if "question order" in ql or "in the order asked" in ql:
        d.explicit_order = ["__question_order__"]
        extracted.append(ExtractedDirective(name="explicit_order", value="question order",
                                            source_phrase="use the question order"))
    else:
        m = _ORDER_ADS_RE.search(q)
        if m and ("order" in ql or "first" in ql):
            d.explicit_order = [m.group(1), m.group(2)]
            extracted.append(ExtractedDirective(name="explicit_order", value=str(d.explicit_order),
                                                source_phrase="explicit ad ordering"))

    # --- gates and restrictions -----------------------------------------
    m = _MIN_CONFIRMED_RE.search(q)
    if m:
        d.min_confirmed_outcomes = int(m.group(1))
        extracted.append(ExtractedDirective(name="min_confirmed_outcomes", value=m.group(1),
                                            source_phrase=m.group(0)))
    if "at most one" in ql:
        d.at_most_one = True
        extracted.append(ExtractedDirective(name="at_most_one", value="true",
                                            source_phrase="at most one"))
    if "leave the budget unallocated unless" in ql or "leave the budget unallocated if neither" in ql:
        d.hold_unallocated = True
        extracted.append(ExtractedDirective(name="hold_unallocated", value="true",
                                            source_phrase="leave the budget unallocated unless"))
    for ad in _EXCLUDE_AD_RE.findall(q):
        d.restricted_ad_ids.append(ad)
        extracted.append(ExtractedDirective(name="restricted_ad", value=ad, source_phrase=ad))

    # --- per-market cap wording (MC-3) ----------------------------------
    m = re.search(r"per[- ]market cap of\s+(\d+(?:\.\d+)?)\s*%", ql)
    if m:
        d.per_market_limit_pct = Decimal(m.group(1))
        extracted.append(ExtractedDirective(name="per_market_limit_pct", value=m.group(1),
                                            source_phrase=m.group(0)))

    # --- surface everything else ----------------------------------------
    if "proposed" in ql and d.mode == "rollout":
        extracted.append(ExtractedDirective(name="proposed_test", value="true",
                                            source_phrase="proposed wording"))
    if "margin" in ql:
        unparsed.append("margin wording not tied to a numeric gate; reported in narrative only")
    if "gross" in ql and d.nv3_terms:
        extracted.append(ExtractedDirective(name="report_gross", value="true",
                                            source_phrase="gross wording"))

    d.notes = list(unparsed)
    return QuestionInterpretation(directives=d, extracted=extracted, unparsed_instructions=unparsed)


# ---------------------------------------------------------------------------
# Source-of-truth extraction helpers for special modes
# ---------------------------------------------------------------------------


def _campaign_ad_ids(store: DatasetStore, request: MarketingRequest) -> set[str]:
    return {a.ad_id for a in store.ads_by_campaign.get(request.campaign_id, []) if a.ad_source == "campaign"}


def _extract_nv2_blocks(request: MarketingRequest, store: DatasetStore) -> list[ReservationBlock]:
    """Reservation blocks from *approved* signed account finance terms.

    Rows read like "Signed account finance terms for this full $135 booking.
    Contribution is $9.20 per qualifying order ...". Next-cycle / revision
    rows ("Not approved for the current booking") are rejected by the
    "signed account finance terms" gate. The reservation price is the full
    booking amount (limit.max_spend_usd or "this full $X booking" wording).
    """
    ads = _campaign_ad_ids(store, request)
    blocks: list[ReservationBlock] = []
    price_re = re.compile(r"this full \$([0-9.]+) booking", re.I)
    per_unit_re = re.compile(r"[Cc]ontribution is \$([0-9.]+) per qualifying", re.I)
    for scope in store.scopes_by_case.get(request.case_id, []):
        for limit in store.ad_limits_by_scope.get(scope.scope_id, []):
            if limit.ad_id not in ads:
                continue
            text = limit.reason or ""
            if "signed account finance terms" not in text.lower():
                continue
            um = per_unit_re.search(text)
            if not um:
                continue
            pm = price_re.search(text)
            price = None
            if pm:
                price = Decimal(pm.group(1))
            elif limit.max_spend_usd is not None:
                price = D(limit.max_spend_usd)
            if price is None:
                continue
            blocks.append(ReservationBlock(
                scope_id=scope.scope_id, ad_id=limit.ad_id,
                reservation_price=price,
                per_unit_contribution=Decimal(um.group(1)),
                source_id=limit.limit_id,
            ))
    return blocks


def _extract_mc2_bookings(request: MarketingRequest, store: DatasetStore) -> list[BookingQuote]:
    """Indivisible booking quotes from signed booking rows in ad limits.

    Rows read like "Signed indivisible booking for the next flight: $131
    total, one market and ad. This is the full block price...". Superseded
    provisional rows ("Earlier provisional booking quote") lack the
    "signed indivisible booking" phrase and are rejected.
    """
    ads = _campaign_ad_ids(store, request)
    bookings: list[BookingQuote] = []
    quote_re = re.compile(r"\$([0-9.]+)\s+total", re.I)
    for scope in store.scopes_by_case.get(request.case_id, []):
        for limit in store.ad_limits_by_scope.get(scope.scope_id, []):
            if limit.ad_id not in ads:
                continue
            text = (limit.reason or "").lower()
            if "signed indivisible booking" not in text:
                continue
            qm = quote_re.search(limit.reason or "")
            price = None
            if qm:
                price = Decimal(qm.group(1))
            elif limit.max_spend_usd is not None:
                price = D(limit.max_spend_usd)
            if price is None:
                continue
            bookings.append(BookingQuote(
                scope_id=scope.scope_id, ad_id=limit.ad_id,
                quote_price=price, source_id=limit.limit_id,
            ))
    return bookings


_STANDALONE_OPTION_RE = re.compile(
    r"(?P<label>[A-Za-z][A-Za-z \-]{0,24}?(?:video|text))\s*:\s*spend\s+\$(?P<price>[0-9.]+)\s+on\s+"
    r"(?P<ad>ad_\d+)\s+in\s+(?P<market>[A-Z][a-z]+)\s+for\s+(?P<out>\d+)\s+qualifying\s+orders?\s+from\s+"
    r"(?P<inst>\d+)\s+installs?\s+with\s+(?P<uninst>\d+)\s+expected\s+uninstalls?",
    re.I,
)
_BUNDLE_OPTION_RE = re.compile(
    r"(?:two-market\s+)?bundle\s*:\s*spend\s+\$(?P<p1>[0-9.]+)\s+on\s+(?P<m1>[A-Z][a-z]+)\s+(?P<a1>ad_\d+)\s+"
    r"for\s+(?P<o1>\d+)\s+qualifying\s+orders?\s+and\s+\$(?P<p2>[0-9.]+)\s+on\s+(?P<m2>[A-Z][a-z]+)\s+"
    r"(?P<a2>ad_\d+)\s+for\s+(?P<o2>\d+)\s*\.\s*The\s+bundle\s+projects\s+(?P<u1>\d+)\s+uninstalls?\s+from\s+"
    r"(?P<i1>\d+)\s+(?P<mi1>[A-Z][a-z]+)\s+installs?\s+and\s+(?P<u2>\d+)\s+from\s+(?P<i2>\d+)\s+"
    r"(?P<mi2>[A-Z][a-z]+)\s+installs?",
    re.I,
)


def _slug(label: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", label.strip().lower()).strip("_")


def _extract_mc3(request: MarketingRequest, store: DatasetStore, ev=None):
    """Fixed options from question wording plus scope/ad caps.

    Question text states each option: a standalone ("Seattle video: spend $60
    on ad_13 in Seattle for 12 qualifying orders from 20 installs with 3
    expected uninstalls") or a bundle ("Two-market bundle: spend $42 on
    Seattle ad_13 for 10 qualifying orders and $58 on Boston ad_12 for 7.
    The bundle projects 1 uninstall from 12 Seattle installs and 1 from 18
    Boston installs."). Caps come from the evidence engine's resolved scope
    and ad limits ("Use the SQLite scope and current ad caps").
    """
    from economics import FixedOption, OptionConstraints, SpendCap, SpendLeg

    q = request.question
    options: list[FixedOption] = []
    unparsed: list[str] = []

    for m in _STANDALONE_OPTION_RE.finditer(q):
        oid = _slug(m.group("label"))
        options.append(FixedOption(
            option_id=oid,
            price=Decimal(m.group("price")),
            projected_outcomes=int(m.group("out")),
            legs=[SpendLeg(market=m.group("market"), ad_id=m.group("ad"),
                           spend=Decimal(m.group("price")))],
            secondary_events=int(m.group("uninst")),
            secondary_exposures=int(m.group("inst")),
            market_secondary={m.group("market"): (int(m.group("uninst")), int(m.group("inst")))},
        ))
    for m in _BUNDLE_OPTION_RE.finditer(q):
        legs = [
            SpendLeg(market=m.group("mi1"), ad_id=m.group("a1"), spend=Decimal(m.group("p1"))),
            SpendLeg(market=m.group("mi2"), ad_id=m.group("a2"), spend=Decimal(m.group("p2"))),
        ]
        events = int(m.group("u1")) + int(m.group("u2"))
        exposures = int(m.group("i1")) + int(m.group("i2"))
        options.append(FixedOption(
            option_id=_slug("two market bundle"),
            price=Decimal(m.group("p1")) + Decimal(m.group("p2")),
            projected_outcomes=int(m.group("o1")) + int(m.group("o2")),
            legs=legs,
            secondary_events=events,
            secondary_exposures=exposures,
            market_secondary={
                m.group("mi1"): (int(m.group("u1")), int(m.group("i1"))),
                m.group("mi2"): (int(m.group("u2")), int(m.group("i2"))),
            },
            conflicts_with=[o.option_id for o in options],
        ))

    if not options:
        unparsed.append("no fixed options parsed from the question")

    # Caps from resolved evidence ("Use the SQLite scope and current ad caps").
    caps: list[SpendCap] = []
    market_scope_map: dict[str, str] = {}
    if ev is not None:
        for scope_ev in ev.eligible_scopes:
            region = scope_ev.scope.region or scope_ev.scope.scope_id
            market_scope_map[region] = scope_ev.scope.scope_id
            if scope_ev.scope_max_spend_usd is not None:
                caps.append(SpendCap(market=region, max_spend=D(scope_ev.scope_max_spend_usd)))
            for agg in scope_ev.ad_aggregates:
                active = agg.ad_limit.active_limit if agg.ad_limit else None
                if active and active.max_spend_usd is not None:
                    caps.append(SpendCap(market=region, ad_id=agg.ad_id,
                                         max_spend=D(active.max_spend_usd),
                                         source_id=active.limit_id))

    per_market_pct = None
    m = re.search(r"(\d+(?:\.\d+)?)\s*%\s+\w+\s+cap in every funded market", request.question, re.I)
    if m:
        per_market_pct = Decimal(m.group(1))

    cons = OptionConstraints(
        budget=D(request.budget_usd) or Decimal("0"),
        caps=caps,
        secondary_operator=request.secondary_operator,
        secondary_limit_pct=D(request.secondary_limit_pct),
        per_market_operator="<=" if per_market_pct is not None else None,
        per_market_limit_pct=per_market_pct,
    )
    return options, cons, unparsed, market_scope_map


# ---------------------------------------------------------------------------
# Reasoning engines
# ---------------------------------------------------------------------------


class ReasoningPackage(BaseModel):
    """Everything the rationale needs, in structured form."""

    question_directives: QuestionInterpretation
    brief_summary: str
    evidence_summary: str
    rationale: str
    engine: str = "structured"


class StructuredReasoningEngine:
    """Deterministic reasoning: interprets questions and drafts evidence-backed
    narratives from verified evidence only. Always available."""

    engine_name = "structured-deterministic"

    def build(
        self,
        request: MarketingRequest,
        ev: CaseEvidence,
        interpretation: QuestionInterpretation,
        allocation_summary: str,
    ) -> ReasoningPackage:
        brief = ev.brief
        brief_summary = (
            f"Campaign {brief.campaign_id} ({brief.title}): {brief.about}; "
            f"success event is {request.success_event}."
        )
        covered = ", ".join(s.scope.scope_id for s in ev.eligible_scopes) or "no eligible scopes"
        evidence_summary = (
            f"As of {request.as_of} the evidence covers {covered}, "
            f"{sum(len(s.ad_aggregates) for s in ev.eligible_scopes)} ad-scope aggregates, "
            f"and {len(ev.ab_tests)} completed comparison(s)."
        )
        directive_lines = "; ".join(
            f"{e.name}={e.value} ({e.confidence}, from: {e.source_phrase!r})"
            for e in interpretation.extracted
        ) or "no question-specific directives beyond the objective"
        rationale = (
            f"{allocation_summary} "
            f"Question directives applied: {directive_lines}. "
            f"{brief_summary} {evidence_summary}"
        )
        if interpretation.unparsed_instructions:
            rationale += " Unparsed instructions retained in notes: " + "; ".join(
                interpretation.unparsed_instructions) + "."
        return ReasoningPackage(
            question_directives=interpretation,
            brief_summary=brief_summary,
            evidence_summary=evidence_summary,
            rationale=rationale,
            engine=self.engine_name,
        )


class ModelReasoningEngine(StructuredReasoningEngine):
    """Optional free-tier model polish for narrative text.

    Uses the configured Gemini free-tier model when a key is present
    (``GEMINI_API_KEY``) and network access is allowed. The model only rewrites
    narrative text; it never supplies numbers. Failure -> ``ReasoningUnavailable``
    so callers fall back to the structured engine (and record it).
    """

    engine_name = "gemini-free-tier-narrative"

    def __init__(self, config: AppConfig = DEFAULT_CONFIG, usage: UsageLog | None = None) -> None:
        self.config = config
        self.usage = usage or UsageLog()
        if not config.has_free_gemini_key():
            raise ReasoningUnavailable("no free-tier model key configured")

    def _call(self, prompt: str) -> str:
        key = os.environ.get(self.config.gemini_api_key_env, "").strip()
        if not key:
            raise ReasoningUnavailable("no free-tier model key configured")
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.config.gemini_flash_model}:generateContent?key={key}"
        )
        body = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode()
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                payload = json.loads(resp.read())
        except Exception as exc:  # network/quotas: fall back honestly
            raise ReasoningUnavailable(f"model call failed: {exc}") from exc
        text = payload["candidates"][0]["content"]["parts"][0]["text"]
        self.usage.model_calls += 1
        self.usage.model_chars_in += len(prompt)
        self.usage.model_chars_out += len(text)
        self.usage.fallback_used = False
        self.usage.model_name = self.config.gemini_flash_model
        return text

    def build(self, request, ev, interpretation, allocation_summary) -> ReasoningPackage:
        base = super().build(request, ev, interpretation, allocation_summary)
        try:
            polished = self._call(
                "Rewrite this evidence-backed marketing allocation rationale as concise prose. "
                "Do not change any numbers or ad ids:\n" + base.rationale
            )
        except ReasoningUnavailable as exc:
            self.usage.notes.append(f"{request.case_id}: model polish skipped ({exc})")
            return base.model_copy(update={"engine": "structured-deterministic (model fallback)"})
        return base.model_copy(update={"rationale": polished, "engine": self.engine_name})
