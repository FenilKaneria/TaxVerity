"""The grounding gate, rewritten for marker-based citation."""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from enum import StrEnum
from typing import TYPE_CHECKING

from taxverity.calculator.presentation import calculation_lines, summarize
from taxverity.calculator.scope import Computation
from taxverity.corpus.loader import normalise
from taxverity.corpus.nodes import NodePath
from taxverity.facts import FactField, FactStatus, UserFacts
from taxverity.generation.claims import (
    CALC_MARKER,
    EXAMPLE_MARKER,
    EXAMPLE_OPENERS,
    FACT_MARKER,
    GUIDE_MARKER,
    MARKER,
    UNKNOWN_OPENERS,
    Citation,
    Claim,
    ClaimType,
    line_body,
    personal_decision,
    strip_list_number,
    strip_non_citation_markers,
)
from taxverity.reasoning.models import CheckStatus
from taxverity.retrieval.evidence import EvidencePack, EvidenceUnit

# `reasoning/validate.py` imports this module (`ground_numbers`), so importing
# `ValidatedAnalysis` here at runtime would be circular — it is used only for
# the type hint below, which `from __future__ import annotations` (this
# module's first import) already makes a deferred string.
if TYPE_CHECKING:
    from taxverity.reasoning.validate import ValidatedAnalysis

VERIFIER_STAGE_VERSION = 11

_CITATION_PREFIX = re.compile(r"^(?:sections?|sec\.?|s\.|u/s\.?)\s*", re.IGNORECASE)
_SPACE_BEFORE_BRACKET = re.compile(r"\s+\(")
_NUMBER = re.compile(
    r"(?<![\d.])(?P<digits>\d+(?:,\d+)*)(?:\.(?P<fraction>\d+))?"
    r"(?:\s*(?P<multiplier>lakhs?|crores?)\b)?",
    re.IGNORECASE,
)
_MULTIPLIERS = {"lakh": 100_000, "crore": 10_000_000}

# English number words, including the Indian scale. "one" and "zero" are
# deliberately excluded as *single-token* triggers below — both are common
# non-numeric English words ("one such condition"), and a false trigger here
# would make an ordinary sentence look like it stated a figure it must then
# ground. They still count inside a longer run ("one lakh", "twenty one").
_ONES = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
    "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19,
}  # fmt: skip
_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90,
}  # fmt: skip
_SCALES = {
    "hundred": 100, "thousand": 1_000, "lakh": 100_000, "lakhs": 100_000,
    "crore": 10_000_000, "crores": 10_000_000, "million": 1_000_000,
}  # fmt: skip
_NUMBER_WORD_TOKEN = frozenset({*_ONES, *_TENS, *_SCALES, "and", "zero"})
_WORD = re.compile(r"[a-zA-Z]+")

# Shared with conversational.py's `_looks_statutory`: a word that only
# belongs in a statement about what the Act provides. One list, one place —
# a divergent copy is how a guard silently stops covering what it claims to.
STATUTORY_VOCAB = re.compile(
    r"\b(section|schedule|deduct\w*|exempt\w*|taxable|rebate|slab|allow\w*|"
    r"regime|shall|entitled|liable|provision|TDS|surcharge|cess)\b",
    re.IGNORECASE,
)

_NEGATIVE_MODAL = re.compile(
    r"\b(shall not|cannot|can not|is not allowed|are not allowed|"
    r"not entitled|not permitted|no deduction|not deductible)\b",
    re.IGNORECASE,
)
# A denial or a claim of silence. Deliberately wide: it is applied only
# to a line citing an excerpt, where a wrong "no TDS applies" was served
# live because the row that imposes it was outside the excerpt.
_DENIAL = re.compile(
    r"\b(?:do|does|did|is|are|was|were|need|shall|will|would|can|could|may|must|"
    r"should|has|have)(?: not|n[\u2019\']t)\b|\bcannot\b|\bneither\b|\bnever\b|"
    r"\bno (?:tds|tcs|tax|deduction|collection|obligation|requirement|provision|"
    r"such|need|liability)\b|\bnot (?:required|liable|applicable|covered|"
    r"mentioned|stated|imposed|deductible|taxable)\b",
    re.IGNORECASE,
)
# A ceiling restricts the amount. It cannot establish that a benefit is forbidden.
_CEILING = re.compile(
    r"\b(?:shall|can|may|must|does) ?not exceed\b|\bnot more than\b", re.I
)
_SILENCE = re.compile(
    r"\b(?:act is silent|nothing in the act|the act does not (?:deal with|mention|address|cover)|"
    r"no (?:such )?provision (?:exists|in the act))\b",
    re.I,
)
_AFFIRMATIVE_MODAL = re.compile(
    r"\b(you (?:can|may|are entitled|should|must)|is allowed|is deductible|"
    r"is permitted|shall be)\b",
    re.IGNORECASE,
)

# The EXAMPLE line's "can't invent law" guard. A figure in a
# legal position (right after a limit/rate word or a provision name, or any
# percentage) states the law, never a hypothetical, so it must ground in the
# cited passage however the line frames it.
_LEGAL_KEYWORD = re.compile(
    r"\b(?:up\s*to|upto|limit\w*|maximum|max\.|cap(?:ped)?|at\s+most|not\s+exceeding|"
    r"exceed\w*|threshold|rates?|slab|sections?|sub-sections?|clauses?|schedule|rules?|"
    r"paragraph)\b",
    re.IGNORECASE,
)
# A clause ends at `.`/`;`/`,` followed by space or end — never at the commas
# inside "2,00,000".
_CLAUSE_END = re.compile(r"[.;,](?=\s|$)")
_PERCENT = re.compile(
    r"(?P<digits>\d+(?:\.\d+)?)\s*(?:%|per\s*cent\b|percent\b)"
    r"|(?P<words>(?:[a-z]+[\s-]){1,3})per\s*cent\b",
    re.IGNORECASE,
)
# The premise — "Suppose your loss is ₹3,00,000 and your salary ₹12,00,000" —
# runs from the opener to the first sentence break, "then", or a comma that
# hands over to the consequence ("…, you can…"). Figures stated there are the
# example's own inputs. A premise that itself says what is *allowed* ("Suppose
# you can set off ₹5,00,000") is stating law, so it grounds nothing.
_OPENER_PREFIX = re.compile(
    r"^(?:for example|for instance|e\.g\.|say|suppose|imagine)[,:]?\s*(?:(?:suppose|say|imagine|if)\b,?\s*)?",
    re.IGNORECASE,
)
_PREMISE_END = re.compile(
    r"[.;:—](?=\s|$)|\bthen\b|,\s*(?=(?:you|so|this|that|which|it|only|the)\b)",
    re.IGNORECASE,
)
_PERMISSION = re.compile(
    r"\b(?:can|could|may|allowed|entitled|permitted|eligible)\b", re.IGNORECASE
)
_OPERAND = (
    r"(?:₹\s*|Rs\.?\s*|INR\s*)?\d[\d,]*(?:\.\d+)?(?:\s*(?:lakhs?|crores?))?(?:\s*%)?"
)
_OPERATOR = r"\s*(?:[+\-−–‑×*/÷]|\sx\s)\s*"
_TERM = rf"\(*\s*{_OPERAND}\)*"
_EXPRESSION = rf"{_TERM}(?:{_OPERATOR}{_TERM})*"
# A worked equation, possibly chained and parenthesised: "(a × 5%) + (b × 10%)
# = ₹20,000 + ₹20,000 = ₹40,000". The first side must do some arithmetic.
_EQUATION = re.compile(rf"{_TERM}(?:{_OPERATOR}{_TERM})+(?:\s*=\s*{_EXPRESSION})+")
_TOKEN = re.compile(
    rf"(?P<operand>{_OPERAND})|(?P<paren>[()])|(?P<op>[+\-−–‑×*/÷]|(?<=\s)x(?=\s))"
)
_EXAMPLE_BULLET = re.compile(r"^[-*•\s]+")
_NIL = re.compile(r"\bnil\b", re.IGNORECASE)
_VAGUE_FIGURE = re.compile(
    r"\b(?:the|a|that) (?:higher|lower|larger|smaller|maximum|minimum) "
    r"(?:amount|limit|deduction|rate|sum)\b"
    r"|\bthe (?:limit|cap|ceiling|threshold)\b(?! of\s*(?:₹|rs|\d))"
    r"|\bthe (?:rate|amount|limit) (?:set|stated|specified|given|fixed|prescribed)\b"
    r"|\bthe (?:stated|specified|set|prescribed|applicable) "
    r"(?:amount|limit|rate|cap|threshold|percentage)\b"
    r"|\b(?:a|up to a) (?:set|fixed|certain|specified) (?:amount|limit|rate|percentage)\b",
    re.IGNORECASE,
)
# A line that waves at conditions or at the Act's own structure instead of
# saying what they are. Checked even when the line carries a figure.
_VAGUE_REFERENCE = re.compile(
    r"\b(?:the|these|those) (?:stated|following|listed|specified|prescribed|"
    r"relevant|said|above|required) conditions\b"
    r"|\bas stated\b"
    r"|\bproviso\b"
    r"|\bsub-section \(\w+\)|\bclause \(\w+\)",
    re.IGNORECASE,
)
# A passage that itself states an amount or rate a vague line could quote.
_STATED_AMOUNT = re.compile(
    r"\bRs\.?\s*\d|₹\s*\d|\d\s*(?:%|per cent)|\b(?:lakh|crore) rupees\b",
    re.IGNORECASE,
)
# Until verified portal manuals are available, a statute mentioning a portal
# is not evidence for a particular button, menu or authentication method.
_PORTAL_ACTION = re.compile(
    r"\b(?:click|tap|press|log\s*in|sign\s*in|navigate|select|open the|"
    r"upload|download|otp|net\s*banking|button|drop[- ]?down|menu|dashboard|"
    r"e[-‐‑– ]?verify|enter .{0,40}(?:field|form|box|schedule|tab))\b",
    re.I,
)
_PERSONAL_TOTAL = re.compile(
    r"\b(?:you(?:['’]ll| will| must| have to| need to)? (?:owe|get back|(?:get|receive) a refund)|"
    r"you (?:will |must |need to )?pay\s*(?:₹|rs\.?|\d)|"
    r"your (?:final |total |net |income[- ]?)?(?:tax|refund|balance) (?:is|comes|will|due|payable)|"
    r"(?:tax payable|tax owed|balance (?:due|payable)|refund (?:due|amount)|"
    r"tax due|net tax|final tax|total tax|tax already paid|tax before payments|"
    r"refund|tax to pay|amount (?:due|payable|you owe))\s*(?:is\b|of\b|=|:|₹|\d)|"
    r"tax\s*[:=]\s*(?:₹|rs\.?|\d)|(?:payable|refundable|owed) by you\b)",
    re.I,
)
_NEGATIVE_DECISION = re.compile(
    r"\b(?:ineligible|disallowed|denied|not (?:eligible|entitled|allowed|permitted|exempt)|"
    r"no longer qualify|no[,!.])",
    re.I,
)

_ONLINE_PROCEDURE = re.compile(
    r"\b(?:portal|website|web site|log ?in|sign in|click|app|online|"
    r"e[-‐‑–]?filing|upload|download|otp|net ?banking)\b",
    re.IGNORECASE,
)

# Keep detailed diagnostics for legacy guidance. It is never released.
GUIDANCE_MAX_WORDS = 40
# Form and statement names carry digits but state no figure. Stripped before
# the figure check; any other digit withholds the line.
_FORM_NAME = re.compile(
    r"\bITR[-\s]?(?:[1-7]|U|V)\b|\bForm\s*(?:No\.?\s*)?(?:16A|16|26AS)\b|"
    r"\b26AS\b|\bAIS\b|\bTIS\b",
    re.IGNORECASE,
)
_GUIDANCE_LAW = re.compile(
    r"\b(?:deduct\w*|exempt\w*|taxable|tax[-\s]free|rebate\w*|slabs?|entitle\w*|"
    r"liab\w*|allow\w*|penalt\w*|rates?|limits?|regimes?|interest|fees?|fines?|"
    r"due\s+date|deadlines?|last\s+date|"
    r"january|february|march|april|june|july|august|september|october|"
    r"november|december|sections?|sub-?sections?|schedules?|clauses?|chapters?|"
    r"provisos?|provisions?|rules?|laws?|legal\w*|statut\w*|mandatory|"
    r"compulsor\w*|obligat\w*|required\s+by|eligib\w*|qualif\w*)\b",
    re.IGNORECASE,
)
# The statute, matched case-sensitively so "act on it" still passes. ("May"
# is left out of the month names above for the same reason; a real date
# carries a figure the figure check already catches.)
_ACT = re.compile(r"\bAct\b")
_GUIDANCE_EVASION = re.compile(
    r"\b(?:conceal\w*|hid(?:e|es|ing|den)|backdat\w*|fake\w*|fabricat\w*|forg(?:e|ed|ing|ery)|"
    r"benami|hawala|undisclosed|unreported|evad\w*|evasion|cash|"
    r"(?:not|never|avoid|without)\s+(?:report\w*|disclos\w*|declar\w*|show\w*))\b",
    re.IGNORECASE,
)
_URL = re.compile(
    r"https?://|\bwww\.|\b[\w-]+\.(?:gov|com|in|org|net)\b", re.IGNORECASE
)


# A bracketed identifier ("[previous_answer]", "[source]"). The four named
# markers of the line grammar are the only ones a served line may carry.
_WORD_MARKER = re.compile(r"\[([A-Za-z_]\w*)\]")
_KNOWN_WORD_MARKERS = frozenset(
    m.strip("[]") for m in (CALC_MARKER, FACT_MARKER, EXAMPLE_MARKER, GUIDE_MARKER)
)


class Violation(StrEnum):
    MALFORMED_CLAIM = "malformed_claim"
    MALFORMED_HEADING = "malformed_heading"
    MALFORMED_NO_BASIS = "malformed_no_basis"
    MALFORMED_UNKNOWN = "malformed_unknown"
    NO_CITATION = "no_citation"
    MARKER_NOT_IN_EVIDENCE = "marker_not_in_evidence"
    # A bracketed word that is none of the line grammar's markers — e.g. the
    # model echoing a context tag as "[previous_answer]". Never served: the
    # reader would see a raw token and the line's real citation is unclear.
    UNKNOWN_MARKER = "unknown_marker"
    NO_COMPUTATION = "no_computation"
    UNSUPPORTED_NUMBER = "unsupported_number"
    MODAL_MISMATCH = "modal_mismatch"
    UNSUPPORTED_APPLICATION = "unsupported_application"
    # EXAMPLE-line checks.
    MALFORMED_EXAMPLE = "malformed_example"
    # A rate, limit, threshold or provision number no cited passage states —
    # the one thing an illustration may never do.
    INVENTED_LAW = "invented_law"
    BAD_ARITHMETIC = "bad_arithmetic"
    # A step on a website, portal or app ("log in to the
    # e-filing portal [1]") attributed to a passage that never mentions one.
    OFF_ACT_PROCEDURE = "off_act_procedure"
    # A line denying something, or calling the Act silent,
    # while citing a passage delivered as an excerpt. The model read part
    # of the section; what it did not see is not evidence of absence.
    PARTIAL_PASSAGE_DENIAL = "partial_passage_denial"
    # GUIDANCE-line checks.
    MALFORMED_GUIDANCE = "malformed_guidance"
    GUIDANCE_STATES_LAW = "guidance_states_law"
    GUIDANCE_UNSAFE = "guidance_unsafe"
    GUIDANCE_TOO_LONG = "guidance_too_long"


@dataclass(frozen=True)
class Finding:
    violation: Violation
    detail: str


@dataclass(frozen=True)
class Verdict:
    # The claim with its citations resolved from `[n]` markers, so what is
    # released carries the actual path/quote a viewer can inspect.
    claim: Claim
    findings: tuple[Finding, ...]

    @property
    def passed(self) -> bool:
        return not self.findings


def unverified_instruction(text: str) -> bool:
    return bool(_PORTAL_ACTION.search(text) or _URL.search(text))


class Verifier:
    def __init__(
        self,
        pack: EvidencePack,
        *,
        question: str = "",
        facts: UserFacts | None = None,
        computation: Computation | None = None,
        assumed_nil: Sequence[FactField] = (),
        analysis: ValidatedAnalysis | None = None,
    ) -> None:
        self._units: dict[int, EvidenceUnit] = dict(enumerate(pack.units, start=1))
        self.pack_size = len(pack.units)
        self.has_computation = computation is not None
        # Section number -> pack positions, for the generator's
        # deterministic "[408] means the passage of section 408" rewrite.
        sections: dict[str, list[int]] = {}
        for number, unit in self._units.items():
            if unit.chunk.section_number is not None:
                sections.setdefault(unit.chunk.section_number, []).append(number)
        self.section_markers = {k: tuple(v) for k, v in sections.items()}
        self._calculator_lines = (
            set(calculation_lines(summarize(computation, assumed_nil)))
            if computation
            else set()
        )
        # A number typed in a question may be a suggestion or even a made-up rate.
        self._user_numbers = _fact_numbers(facts)
        self._question = question
        self._condition_status: dict[str, CheckStatus] = {}
        self._condition_ids_by_marker: dict[int, set[str]] = {}
        self._rule_text: dict[int, list[str]] = {}
        confirmed = (
            {
                fact.field.value
                for fact in facts.facts
                if fact.status in (FactStatus.STATED, FactStatus.INFERRED)
            }
            if facts
            else set()
        )
        if analysis is not None:
            for rule in analysis.legal_rules:
                for marker in rule.markers:
                    self._rule_text.setdefault(marker, []).append(
                        " ".join((rule.rule, *rule.limits))
                    )
                for condition in rule.conditions:
                    # Citing the parent rule must not bypass a separately cited condition.
                    for marker in (*rule.markers, *condition.markers):
                        self._condition_ids_by_marker.setdefault(marker, set()).add(
                            condition.id
                        )
            for check in analysis.applicability:
                status = check.status
                # Open-ended facts were checked in reasoning.validate. Closed
                # fields must also be present in the current calculator facts.
                refs = {ref.strip().casefold() for ref in check.fact_refs}
                if (
                    check.condition_id in self._condition_status
                    or not refs
                    or not refs <= (confirmed | analysis.situation_refs)
                ):
                    status = CheckStatus.UNKNOWN
                self._condition_status[check.condition_id] = status

    def vague_figure(self, line: str) -> bool:
        """A line that talks about an amount, rate or limit only as "the limit" or "the
        higher amount" while a passage it cites states one."""
        body = MARKER.sub("", line_body(line))
        if _VAGUE_REFERENCE.search(body):
            return bool(MARKER.findall(line))
        if numbers_in(body) or not _VAGUE_FIGURE.search(body):
            return False
        units = [
            self._units[int(m)] for m in MARKER.findall(line) if int(m) in self._units
        ]
        return any(
            _STATED_AMOUNT.search(text)
            for unit in units
            for text in (unit.text, *(c.text for c in unit.context))
        )

    def verify(self, claim: Claim) -> Verdict:
        """Every check reads the line without its step number; the released claim keeps
        the line exactly as written."""
        body = strip_list_number(claim.text)
        if body == claim.text.strip():
            return self._verify(claim)
        verdict = self._verify(claim.model_copy(update={"text": body}))
        return dataclasses.replace(
            verdict, claim=verdict.claim.model_copy(update={"text": claim.text})
        )

    def _verify(self, claim: Claim) -> Verdict:
        unknown = [
            word
            for word in _WORD_MARKER.findall(claim.text)
            if word not in _KNOWN_WORD_MARKERS
        ]
        if unknown:
            verdict = self._verify_by_type(claim)
            finding = Finding(
                Violation.UNKNOWN_MARKER, f"[{unknown[0]}] is not a marker"
            )
            return dataclasses.replace(verdict, findings=(finding, *verdict.findings))
        verdict = self._verify_by_type(claim)
        if claim.type not in (ClaimType.COMPUTATION, ClaimType.GUIDANCE):
            body = MARKER.sub("", strip_non_citation_markers(claim.text))
            extra = []
            if _PERSONAL_TOTAL.search(body):
                extra.append(
                    Finding(
                        Violation.UNSUPPORTED_NUMBER,
                        "personal tax totals come only from the calculator",
                    )
                )
            if unverified_instruction(body):
                extra.append(
                    Finding(
                        Violation.OFF_ACT_PROCEDURE,
                        "unverified portal instruction or link",
                    )
                )
            if claim.type is ClaimType.EXAMPLE and personal_decision(body):
                extra.append(
                    Finding(
                        Violation.UNSUPPORTED_APPLICATION,
                        "an example cannot confirm eligibility",
                    )
                )
            if claim.type is ClaimType.UNKNOWN and personal_decision(body):
                extra.append(
                    Finding(
                        Violation.MALFORMED_UNKNOWN,
                        "uncertainty cannot assert eligibility",
                    )
                )
            units = [
                self._units[c.marker]
                for c in verdict.claim.citations
                if c.marker in self._units
            ]
            if units and not _rates_match(body, units):
                extra.append(
                    Finding(
                        Violation.UNSUPPORTED_NUMBER,
                        "rate and subject must match the same source",
                    )
                )
            if extra:
                return dataclasses.replace(
                    verdict, findings=(*verdict.findings, *extra)
                )
        return verdict

    def _verify_by_type(self, claim: Claim) -> Verdict:
        if claim.type is ClaimType.HEADING:
            return self._verify_heading(claim)
        if claim.type is ClaimType.NO_BASIS:
            return self._verify_no_basis(claim)
        if claim.type is ClaimType.UNKNOWN:
            return self._verify_unknown(claim)
        if claim.type is ClaimType.COMPUTATION:
            return self._verify_computation(claim)
        if claim.type is ClaimType.EXAMPLE:
            return self._verify_example(claim)
        if claim.type is ClaimType.GUIDANCE:
            return self._verify_guidance(claim)
        return self._verify_rule(claim)

    def _verify_guidance(self, claim: Claim) -> Verdict:
        """Retain specific diagnostics, even for a harmless-looking legacy step."""
        findings: list[Finding] = []
        text = claim.text.replace(GUIDE_MARKER, " ")
        if MARKER.search(text) or any(
            marker in text for marker in (CALC_MARKER, FACT_MARKER, EXAMPLE_MARKER)
        ):
            findings.append(
                Finding(
                    Violation.MALFORMED_GUIDANCE,
                    "a guidance line carries a citation or another line's marker",
                )
            )
        if numbers_in(_FORM_NAME.sub(" ", MARKER.sub(" ", text))):
            findings.append(
                Finding(
                    Violation.GUIDANCE_STATES_LAW, "a guidance line states a figure"
                )
            )
        law = _GUIDANCE_LAW.search(text) or _ACT.search(text)
        if law is not None:
            findings.append(
                Finding(
                    Violation.GUIDANCE_STATES_LAW,
                    f'a guidance line states law ("{law.group(0)}")',
                )
            )
        if _URL.search(text) or _GUIDANCE_EVASION.search(text):
            findings.append(
                Finding(
                    Violation.GUIDANCE_UNSAFE,
                    "a guidance line carries a link or describes hiding something",
                )
            )
        if len(_WORD.findall(line_body(text))) > GUIDANCE_MAX_WORDS:
            findings.append(
                Finding(
                    Violation.GUIDANCE_TOO_LONG,
                    f"a guidance line runs past {GUIDANCE_MAX_WORDS} words",
                )
            )
        findings.append(
            Finding(Violation.OFF_ACT_PROCEDURE, "unverified filing instruction")
        )
        return Verdict(claim=claim, findings=tuple(findings))

    def _verify_example(self, claim: Claim) -> Verdict:
        """The model may illustrate, never invent law."""
        findings: list[Finding] = []
        citations: list[Citation] = []
        allowed: set[Decimal] = set()
        markers = [int(m) for m in MARKER.findall(claim.text)]

        for marker in markers:
            unit = self._units.get(marker)
            if unit is None:
                findings.append(
                    Finding(
                        Violation.MARKER_NOT_IN_EVIDENCE,
                        f"[{marker}] does not name any passage shown",
                    )
                )
                continue
            citations.append(
                Citation(marker=marker, path=unit.citation, quote=_excerpt(unit))
            )
            allowed |= ground_numbers(unit)
        if not markers:
            findings.append(Finding(Violation.NO_CITATION, "cites nothing"))

        body = normalise(
            _EXAMPLE_BULLET.sub(
                "", MARKER.sub("", strip_non_citation_markers(claim.text))
            )
        ).strip()
        if not body.startswith(EXAMPLE_OPENERS):
            findings.append(
                Finding(
                    Violation.MALFORMED_EXAMPLE,
                    'an example must open with "For example" or "Suppose"',
                )
            )

        invented = sorted(_legal_numbers(body) - allowed)
        if invented:
            findings.append(
                Finding(
                    Violation.INVENTED_LAW,
                    "states a rate, limit or provision no cited passage gives: "
                    + ", ".join(str(n) for n in invented),
                )
            )

        opener = _OPENER_PREFIX.match(body)
        premise_start = opener.end() if opener else 0
        end = _PREMISE_END.search(body, premise_start)
        premise_end = end.start() if end else len(body)
        results: set[Decimal] = set()
        equations = list(_EQUATION.finditer(body))
        premise = _mask(body, equations)[:premise_end]
        if _PERMISSION.search(premise):
            # The "premise" states law, so its figures are checked like any
            # other rather than accepted as the example's own inputs.
            hypothetical: frozenset[Decimal] = frozenset()
            premise_end = 0
        else:
            hypothetical = numbers_in(premise) - _legal_numbers(body)
        for equation in equations:
            sides = equation.group(0).split("=")
            values = [_evaluate(side) for side in sides]
            if any(v is None for v in values) or max(values) - min(values) > 1:  # type: ignore[type-var]
                findings.append(
                    Finding(
                        Violation.BAD_ARITHMETIC,
                        f'"{equation.group(0)}" does not add up',
                    )
                )
                continue
            # Only the first side works from sourced figures; every later side
            # restates it (each is checked equal to it above), so its
            # sub-totals are the line's own results, not new claims.
            known_now = allowed | hypothetical | results
            unsourced = sorted(
                n
                for n in numbers_in(sides[0]) - known_now
                if not _is_sum_or_difference(n, known_now)
            )
            if unsourced:
                findings.append(_unsupported_finding(unsourced))
            for side, value in zip(sides, values, strict=True):
                results |= numbers_in(side)
                results.add(value.normalize())  # type: ignore[union-attr]
        masked = _mask(body, equations)

        known = allowed | hypothetical | results
        derived = sorted(
            n
            for n in numbers_in(masked[premise_end:]) - known
            if not _is_sum_or_difference(n, known)
        )
        if derived:
            findings.append(
                Finding(
                    Violation.UNSUPPORTED_NUMBER,
                    "no source or shown working for "
                    + ", ".join(str(n) for n in derived),
                )
            )

        cited_units = [self._units[m] for m in markers if m in self._units]
        if _names_an_unsourced_online_step(claim.text, cited_units):
            findings.append(
                Finding(
                    Violation.OFF_ACT_PROCEDURE,
                    "describes a website or portal step no cited passage mentions",
                )
            )
        if _denies_from_a_partial_passage(claim.text, cited_units):
            findings.append(
                Finding(
                    Violation.PARTIAL_PASSAGE_DENIAL,
                    "says what the Act does not require, citing a passage shown only in part",
                )
            )
        if cited_units and _asserts_the_opposite_of_its_source(claim.text, cited_units):
            findings.append(
                Finding(
                    Violation.MODAL_MISMATCH,
                    "the cited passage says this is not allowed, but the example asserts it is",
                )
            )

        return Verdict(
            claim=claim.model_copy(update={"citations": tuple(citations)}),
            findings=tuple(findings),
        )

    def _verify_heading(self, claim: Claim) -> Verdict:
        findings = []
        if (
            numbers_in(claim.text)
            or MARKER.search(claim.text)
            or _WORD_MARKER.search(claim.text)
            or personal_decision(claim.text.lstrip("# "))
            or _PORTAL_ACTION.search(claim.text)
            or _PERSONAL_TOTAL.search(claim.text)
            or _DENIAL.search(claim.text)
        ):
            findings.append(
                Finding(
                    Violation.MALFORMED_HEADING,
                    "a heading must be a plain label",
                )
            )
        return Verdict(claim=claim, findings=tuple(findings))

    def _verify_no_basis(self, claim: Claim) -> Verdict:
        return Verdict(
            claim,
            (
                Finding(
                    Violation.MALFORMED_NO_BASIS,
                    "absence of evidence cannot establish that the Act is silent or forbids this",
                ),
            ),
        )

    def _verify_computation(self, claim: Claim) -> Verdict:
        if not self.has_computation:
            return Verdict(
                claim,
                (Finding(Violation.NO_COMPUTATION, "no computation was provided"),),
            )
        if claim.text not in self._calculator_lines:
            return Verdict(
                claim,
                (
                    Finding(
                        Violation.UNSUPPORTED_NUMBER,
                        "only calculator-labelled amounts can be shown",
                    ),
                ),
            )
        return Verdict(claim, ())

    def _verify_rule(self, claim: Claim) -> Verdict:
        findings: list[Finding] = []
        markers = [int(m) for m in MARKER.findall(claim.text)]
        units = [self._units[m] for m in markers if m in self._units]
        citations = tuple(
            Citation(
                marker=m, path=self._units[m].citation, quote=_excerpt(self._units[m])
            )
            for m in markers
            if m in self._units
        )
        if not markers:
            findings.append(Finding(Violation.NO_CITATION, "cites nothing"))
        if len(markers) != len(units):
            findings.append(
                Finding(Violation.MARKER_NOT_IN_EVIDENCE, "unknown passage number")
            )

        text = MARKER.sub("", strip_non_citation_markers(claim.text))
        law = set().union(*(ground_numbers(unit) for unit in units))
        decision = personal_decision(text)
        application = claim.type is ClaimType.APPLICATION or decision
        allowed = law | self._user_numbers if application else law
        unsupported = (numbers_in(text) - allowed) | (
            (_legal_numbers(text) | _provision_numbers(text)) - law
        )
        if unsupported:
            findings.append(_unsupported_finding(sorted(unsupported)))
        if _names_an_unsourced_online_step(text, units):
            findings.append(
                Finding(Violation.OFF_ACT_PROCEDURE, "unverified portal instruction")
            )
        if _denies_from_a_partial_passage(text, units):
            findings.append(
                Finding(
                    Violation.PARTIAL_PASSAGE_DENIAL,
                    "a partial source cannot prove a denial",
                )
            )
        if units and _asserts_the_opposite_of_its_source(text, units):
            findings.append(
                Finding(
                    Violation.MODAL_MISMATCH, "the source contradicts this conclusion"
                )
            )

        if _SILENCE.search(text):
            findings.append(
                Finding(
                    Violation.MALFORMED_NO_BASIS,
                    "a retrieved passage cannot establish silence",
                )
            )
        negative = bool(_DENIAL.search(text) or _NEGATIVE_DECISION.search(text))
        if decision or (application and (_affirms(text) or negative)):
            governing = set(self._rule_text).intersection(markers)
            ids = {
                c for m in governing for c in self._condition_ids_by_marker.get(m, ())
            }
            # An extra citation cannot supply a different benefit, rate or cap.
            rules = [rule for marker in governing for rule in self._rule_text[marker]]
            rule_numbers = set().union(*(numbers_in(rule) for rule in rules))
            amounts = numbers_in(text) - _provision_numbers(text) - self._user_numbers
            # A salary or payment is not proof of an entitlement of that size.
            benefit = re.search(
                r"\b(?:deduct|claim|allowed|entitled to)\s+(?:up to\s+)?(₹|rs\.?|\d)",
                text,
                re.I,
            )
            if benefit:
                amounts |= numbers_in(text[benefit.start(1) :].split(" of ")[0])
            if self._question.count("?") <= 1 and not any(
                topic.search(text) for topic in _SUBJECTS
            ):
                if not _matching_subject(self._question, units):
                    findings.append(
                        Finding(
                            Violation.UNSUPPORTED_APPLICATION,
                            "the cited rule does not cover the requested subject",
                        )
                    )
            if (
                not amounts <= rule_numbers
                or not _rates(text) <= set().union(*(_rates(r) for r in rules))
                or not _matching_subject(
                    text, [self._units[m] for m in governing if m in self._units]
                )
            ):
                findings.append(
                    Finding(
                        Violation.UNSUPPORTED_APPLICATION,
                        "the amount or subject is outside the checked rule",
                    )
                )
            statuses = {self._condition_status.get(c, CheckStatus.UNKNOWN) for c in ids}
            expected = CheckStatus.NOT_SATISFIED if negative else CheckStatus.SATISFIED
            if (
                not governing
                or expected not in statuses
                or statuses - {CheckStatus.SATISFIED, CheckStatus.NOT_SATISFIED}
                or (not negative and CheckStatus.NOT_SATISFIED in statuses)
            ):
                findings.append(
                    Finding(
                        Violation.UNSUPPORTED_APPLICATION,
                        "the cited rule and confirmed facts do not establish this personal conclusion",
                    )
                )
        elif negative and not any(_supports_denial(text, u.text) for u in units):
            findings.append(
                Finding(
                    Violation.MODAL_MISMATCH, "the citation does not establish a denial"
                )
            )

        if units and not _matching_subject(text, units):
            findings.append(
                Finding(
                    Violation.UNSUPPORTED_APPLICATION,
                    "the cited rule concerns a different subject",
                )
            )
        return Verdict(
            claim.model_copy(update={"citations": citations}), tuple(findings)
        )

    def _verify_unknown(self, claim: Claim) -> Verdict:
        findings: list[Finding] = []
        if not line_body(claim.text).startswith(UNKNOWN_OPENERS):
            findings.append(
                Finding(
                    Violation.MALFORMED_UNKNOWN,
                    "an unknown claim must open by naming what can't yet be determined",
                )
            )
        if numbers_in(MARKER.sub("", claim.text)):
            findings.append(
                Finding(Violation.MALFORMED_UNKNOWN, "an unknown claim states a number")
            )

        markers = [int(m) for m in MARKER.findall(claim.text)]
        citations: list[Citation] = []
        names_unknown_condition = False
        for marker in markers:
            unit = self._units.get(marker)
            if unit is None:
                findings.append(
                    Finding(
                        Violation.MARKER_NOT_IN_EVIDENCE,
                        f"[{marker}] does not name any passage shown",
                    )
                )
                continue
            citations.append(
                Citation(marker=marker, path=unit.citation, quote=_excerpt(unit))
            )
            if any(
                self._condition_status.get(condition_id) is CheckStatus.UNKNOWN
                for condition_id in self._condition_ids_by_marker.get(marker, ())
            ):
                names_unknown_condition = True

        if not markers:
            findings.append(
                Finding(
                    Violation.MALFORMED_UNKNOWN,
                    "an unknown claim must cite the condition it can't yet determine",
                )
            )
        elif not names_unknown_condition:
            findings.append(
                Finding(
                    Violation.MALFORMED_UNKNOWN,
                    "no cited passage names a condition the analysis marked unknown",
                )
            )

        return Verdict(
            claim=claim.model_copy(update={"citations": tuple(citations)}),
            findings=tuple(findings),
        )


def _affirms(text: str) -> bool:
    """An affirmative modal with no negative one alongside it — shared by the
    content/application modal-mismatch check and the application-vs-analysis check, so a
    line reading e.g."""
    return bool(_AFFIRMATIVE_MODAL.search(text)) and not _NEGATIVE_MODAL.search(text)


def _legal_numbers(text: str) -> frozenset[Decimal]:
    """Figures a text states *as law*: whatever follows a limit/rate word or a provision
    name within its own clause, and every percentage."""
    numbers: set[Decimal] = set()
    for keyword in _LEGAL_KEYWORD.finditer(text):
        tail = text[keyword.end() : keyword.end() + 40]
        clause_end = _CLAUSE_END.search(tail)
        numbers |= numbers_in(tail[: clause_end.start()] if clause_end else tail)
    for percent in _PERCENT.finditer(text):
        numbers |= numbers_in(percent.group("digits") or percent.group("words"))
    return frozenset(numbers)


def _is_sum_or_difference(value: Decimal, known: set[Decimal]) -> bool:
    """A figure the example worked out in its head ("the remaining ₹1,00,000"): accepted
    only if it is exactly a + b or a − b of two figures the line already carries —
    checked arithmetic, never a new legal number."""
    return any(
        a + b == value or a - b == value for a in known for b in known if a is not b
    )


def _mask(text: str, spans: list[re.Match[str]]) -> str:
    """Blank out equation spans, keeping every other offset unchanged."""
    chars = list(text)
    for span in spans:
        chars[span.start() : span.end()] = " " * (span.end() - span.start())
    return "".join(chars)


def _operand_value(raw: str) -> Decimal | None:
    text = re.sub(r"^(?:₹|Rs\.?|INR)\s*", "", raw.strip(), flags=re.IGNORECASE)
    percent = text.endswith("%")
    text = text.rstrip("% ").strip()
    match = re.fullmatch(
        r"(\d[\d,]*(?:\.\d+)?)\s*(lakhs?|crores?)?", text, re.IGNORECASE
    )
    if match is None:
        return None
    try:
        value = Decimal(match.group(1).replace(",", ""))
    except InvalidOperation:
        return None
    if match.group(2):
        value *= _MULTIPLIERS[match.group(2).lower().rstrip("s")]
    return value / 100 if percent else value


def _evaluate(expression: str) -> Decimal | None:
    """One side of an equation."""
    tokens: list[tuple[str, str]] = []
    for token in _TOKEN.finditer(expression):
        kind = token.lastgroup or ""
        tokens.append((kind, token.group(0).strip()))
    position = 0

    def peek() -> tuple[str, str] | None:
        return tokens[position] if position < len(tokens) else None

    def factor() -> Decimal | None:
        nonlocal position
        token = peek()
        if token is None:
            return None
        position += 1
        kind, text = token
        if kind == "operand":
            return _operand_value(text)
        if kind == "paren" and text == "(":
            value = add()
            closing = peek()
            if value is None or closing != ("paren", ")"):
                return None
            position += 1
            return value
        return None

    def multiply() -> Decimal | None:
        nonlocal position
        value = factor()
        while value is not None and (token := peek()) and token[0] == "op":
            if token[1] in ("+", "-", "−", "–", "‑"):
                break
            position += 1
            right = factor()
            if right is None or (token[1] in ("/", "÷") and right == 0):
                return None
            value = value / right if token[1] in ("/", "÷") else value * right
        return value

    def add() -> Decimal | None:
        nonlocal position
        value = multiply()
        while value is not None and (token := peek()) and token[0] == "op":
            position += 1
            right = multiply()
            if right is None:
                return None
            value = value + right if token[1] == "+" else value - right
        return value

    result = add()
    return result if position == len(tokens) else None


_PROVISION_NUMBER = re.compile(
    r"\b(?:sub-?sections?|sections?|sec\.|s\.|u/s\.?|clauses?|rules?|schedules?)"
    r"\s*\(?(\d+)",
    re.IGNORECASE,
)


def _provision_numbers(text: str) -> frozenset[Decimal]:
    return frozenset(Decimal(m) for m in _PROVISION_NUMBER.findall(text))


def _unsupported_finding(unsupported: list[Decimal]) -> Finding:
    return Finding(
        Violation.UNSUPPORTED_NUMBER,
        "no source for " + ", ".join(str(number) for number in unsupported),
    )


def _excerpt(unit: EvidenceUnit, limit: int = 600) -> str:
    text = unit.text
    return text if len(text) <= limit else text[:limit].rstrip() + "…"


def ground_numbers(unit: EvidenceUnit) -> frozenset[Decimal]:
    """Every number an evidence unit itself grounds: its own text, its citation path,
    and its ancestor lead-in lines."""
    numbers = numbers_in(unit.text) | numbers_in(unit.citation)
    for line in unit.context:
        numbers |= numbers_in(line.text)
    # The Act prints a zero rate as "Nil" (section 202(1)'s first
    # slab), so a passage saying "Nil" grounds 0 — and only such a passage.
    if _NIL.search(unit.text) or any(_NIL.search(line.text) for line in unit.context):
        numbers |= {Decimal(0)}
    return numbers


# Match the subject of a rate in the passage that actually states it.
# A second citation cannot lend an unrelated expense the first one's rate.
_SUBJECTS = tuple(
    re.compile(pattern, re.I)
    for pattern in (
        r"\b(?:travell?ing|travel|journey|tour|transport|conveyance|airfare|fare)\b",
        r"\b(?:property|house|home|housing|annual value|flat)\b",
        r"\b(?:medical|hospital|health|treatment)\b",
        r"\b(?:education|tuition|school)\b",
        r"\b(?:insurance|premium)\b",
        r"\b(?:donations?|charity|charitable)\b",
        r"\b(?:shares?|stocks?|capital gains?)\b",
        r"\b(?:crypto\w*|virtual digital assets?)\b",
        r"\b(?:business|profession|freelanc\w*)\b",
    )
)


def _source(unit: EvidenceUnit) -> str:
    return " ".join([*(c.text for c in unit.context), unit.text])


def _matching_subject(text: str, units: list[EvidenceUnit]) -> bool:
    source = " ".join(_source(u) for u in units)
    return all(not term.search(text) or term.search(source) for term in _SUBJECTS)


def _rates(text: str) -> set[Decimal]:
    rates = set()
    for percent in _PERCENT.finditer(text):
        raw = percent.group("digits") or percent.group("words")
        rates.update(numbers_in(raw))
        if not percent.group("digits"):
            last = raw.split()[-1].lower()
            if last in ("one", "zero") and not numbers_in(raw):
                rates.add(Decimal(int(last == "one")))
    return rates


def _rate_bases_match(text: str, source: str, rate: Decimal) -> bool:
    """Check the basis after 'X% of ...', including expenses outside our vocabulary."""
    for match in _PERCENT.finditer(text):
        if rate not in _rates(match.group()):
            continue
        basis = re.match(
            r"\s+of\s+(?:(?:the|your|an?|their|its)\s+)?([a-z]+)\b",
            text[match.end() :],
            re.I,
        )
        if not basis or basis[1].lower() in {"it", "that", "this", "these", "those"}:
            continue
        word = basis[1].lower().rstrip("s")
        if not re.search(rf"\b{re.escape(word)}s?\b", source, re.I):
            return False
    return True


def _rates_match(text: str, units: list[EvidenceUnit]) -> bool:
    for rate in _rates(text):
        for unit in units:
            source = _source(unit)
            if rate not in _rates(source) and not (rate == 0 and _NIL.search(source)):
                continue
            if _matching_subject(text, [unit]) and _rate_bases_match(
                text, source, rate
            ):
                break
        else:
            return False
    return True


def _names_an_unsourced_online_step(text: str, units: list[EvidenceUnit]) -> bool:
    sources = " ".join(
        [unit.text for unit in units]
        + [line.text for unit in units for line in unit.context]
    ).lower()
    return any(
        re.search(rf"\b{re.escape(found.group(0).lower())}", sources) is None
        for found in _ONLINE_PROCEDURE.finditer(normalise(text))
    )


def _denies_from_a_partial_passage(text: str, units: list[EvidenceUnit]) -> bool:
    """A denial resting on an excerpt."""
    return any(unit.excerpt is not None for unit in units) and bool(
        _DENIAL.search(normalise(text))
    )


def _supports_denial(text: str, source: str) -> bool:
    if not _CEILING.search(text):
        source = _CEILING.sub("", source)
    return bool(_DENIAL.search(source) or _NEGATIVE_MODAL.search(source))


def _asserts_the_opposite_of_its_source(text: str, units: list[EvidenceUnit]) -> bool:
    """One-directional: a claim affirming what a cited passage denies."""
    if not _affirms(text):
        return False
    for unit in units:
        source = unit.text
        if _NEGATIVE_MODAL.search(source) and not _AFFIRMATIVE_MODAL.search(source):
            return True
    return False


def canonical_path(raw: str) -> str | None:
    """`Section 22 (2)` and `s. 22(2)` both name `22(2)`; anything else is None."""
    text = _SPACE_BEFORE_BRACKET.sub("(", _CITATION_PREFIX.sub("", raw.strip()))
    try:
        return NodePath.parse(text).render()
    except ValueError:
        return None


def numbers_in(text: str) -> frozenset[Decimal]:
    """Every figure a text states, in digits or in English words."""
    numbers = set()
    normalised = normalise(text)
    for match in _NUMBER.finditer(normalised):
        digits = match.group("digits").replace(",", "")
        fraction = match.group("fraction")
        try:
            value = Decimal(f"{digits}.{fraction}" if fraction else digits)
        except InvalidOperation:
            continue
        multiplier = match.group("multiplier")
        if multiplier:
            value *= _MULTIPLIERS[multiplier.lower().rstrip("s")]
        numbers.add(value.normalize())
    numbers |= _word_numbers_in(normalised)
    return frozenset(numbers)


def _word_numbers_in(text: str) -> frozenset[Decimal]:
    tokens = [t.lower() for t in _WORD.findall(text)]
    values: set[Decimal] = set()
    i, n = 0, len(tokens)
    while i < n:
        if tokens[i] not in _NUMBER_WORD_TOKEN:
            i += 1
            continue
        j = i
        total = Decimal(0)
        current = Decimal(0)
        length = 0
        while j < n and tokens[j] in _NUMBER_WORD_TOKEN:
            tok = tokens[j]
            if tok == "and":
                j += 1
                continue
            length += 1
            if tok in _ONES:
                current += _ONES[tok]
            elif tok in _TENS:
                current += _TENS[tok]
            elif tok == "zero":
                pass
            elif tok in _SCALES:
                # A scale word with nothing before it in this run ("lakh" on
                # its own, e.g. the leftover from "2 lakh" — the digit "2" is
                # not a *word* token, so the word-scanner never saw it) states
                # no figure by itself; only commit a contribution once a
                # preceding word-number actually set `current`.
                if current > 0:
                    scale = _SCALES[tok]
                    if scale == 100:
                        current *= scale
                    else:
                        total += current * scale
                        current = Decimal(0)
            j += 1
        total += current
        # A bare "one" or "zero" is almost always the ordinary English word,
        # not a figure ("one such condition") — only trust it as a number
        # once it combines with something else (a scale word, another digit
        # word).
        if length > 1 or (length == 1 and tokens[i] not in ("one", "zero")):
            if total > 0:
                values.add(total.normalize())
        i = j
    return frozenset(values)


def _fact_numbers(facts: UserFacts | None) -> frozenset[Decimal]:
    if facts is None:
        return frozenset()
    numbers: set[Decimal] = set()
    for fact in facts.facts:
        # A profile default is unconfirmed, so it grounds nothing.
        if fact.status not in (FactStatus.STATED, FactStatus.INFERRED):
            continue
        if isinstance(fact.value, bool):
            continue
        if isinstance(fact.value, (Decimal, int)):
            numbers.add(Decimal(fact.value).normalize())
            numbers.add(abs(Decimal(fact.value)).normalize())
        elif isinstance(fact.value, str):
            numbers |= numbers_in(fact.value)
    return frozenset(numbers)
