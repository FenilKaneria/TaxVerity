"""Keep supported statements and account for unanswered parts of a request."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from taxverity.generation.claims import (
    MARKER,
    ClaimEvent,
    ClaimType,
    WithheldEvent,
    personal_decision,
    strip_all_markers,
)
from taxverity.generation.verifier import Violation
from taxverity.retrieval.evidence import EvidencePack

EVIDENCE_GATE_STAGE_VERSION = 6

INSUFFICIENT_EVIDENCE_MESSAGE = (
    "I couldn't verify an answer from the available sources. "
    "Check the Income Tax Department’s e-Filing portal before acting."
)
FILING_GAP = (
    "I couldn't verify the filing step. Check the Income Tax Department’s e-Filing portal "
    "for the instructions for your form."
)
ELIGIBILITY_GAP = (
    "I couldn't verify whether you qualify. Check the conditions for your situation "
    "on the Income Tax Department’s e-Filing portal before claiming this."
)
CALCULATION_GAP = (
    "I can't confirm the full amount for this case. Check the Income Tax Department’s "
    "Income and Tax Estimator with your income, deductions and payments."
)

GROUNDED_CLAIM_TYPES = (ClaimType.CONTENT, ClaimType.APPLICATION)


def served_grounded_claims(events: Sequence[ClaimEvent | WithheldEvent]) -> int:
    """Count only released statements with at least one resolved citation."""
    return sum(
        1
        for event in events
        if isinstance(event, ClaimEvent)
        and event.type in GROUNDED_CLAIM_TYPES
        and event.citations
    )


def gate(
    pack: EvidencePack, events: Sequence[ClaimEvent | WithheldEvent]
) -> str | None:
    """The fixed insufficient-evidence response, or None to serve the answer."""
    if not pack.units:
        return INSUFFICIENT_EVIDENCE_MESSAGE
    if served_grounded_claims(events) == 0:
        return INSUFFICIENT_EVIDENCE_MESSAGE
    return None


def release(
    pack: EvidencePack, events: Sequence[ClaimEvent | WithheldEvent]
) -> tuple[str | None, list[ClaimEvent | WithheldEvent]]:
    """A valid citation on one line cannot authorise another uncited line."""
    if text := gate(pack, events):
        return text, []
    return None, [
        event
        for event in events
        if isinstance(event, WithheldEvent)
        or (
            event.type not in (ClaimType.GUIDANCE, ClaimType.NO_BASIS)
            and (
                event.type in (ClaimType.HEADING, ClaimType.COMPUTATION)
                or event.citations
            )
        )
    ]


def merge_replies(
    previous: Sequence[ClaimEvent | WithheldEvent],
    retry: Sequence[ClaimEvent | WithheldEvent],
    gaps: Sequence[Gap] = (),
) -> list[ClaimEvent | WithheldEvent]:
    """Keep verified parts. Retry citations get their own marker namespace."""
    if not retry:
        return list(previous)
    if gaps:
        # A second answer to the resolved part must not change its conclusion.
        retry = [
            e
            for e in retry
            if isinstance(e, ClaimEvent) and any(_covers_gap(e, gap) for gap in gaps)
        ]
        if not retry:
            return list(previous)
    kept = [e for e in previous if isinstance(e, ClaimEvent)]
    seen = {strip_all_markers(e.text).casefold() for e in kept}
    offset = max((c.marker for event in kept for c in event.citations), default=0)
    merged: list[ClaimEvent | WithheldEvent] = list(kept)
    for event in retry:
        if isinstance(event, ClaimEvent):
            key = strip_all_markers(event.text).casefold()
            if key in seen or event.type in (ClaimType.HEADING, ClaimType.COMPUTATION):
                continue
            seen.add(key)
            event = event.model_copy(
                update={
                    "text": MARKER.sub(lambda m: f"[{int(m[1]) + offset}]", event.text),
                    "citations": tuple(
                        c.model_copy(update={"marker": c.marker + offset})
                        for c in event.citations
                    ),
                }
            )
        merged.append(event)
    return [e.model_copy(update={"id": i}) for i, e in enumerate(merged, 1)]


@dataclass(frozen=True)
class Gap:
    query: str
    message: str
    part: int | None = None


def _topics(text: str) -> set[str]:
    return {
        word.rstrip("s")
        for word in re.findall(r"[a-z]{3,}", text.lower())
        if word not in _GENERIC
    }


def _covers_gap(event: ClaimEvent, gap: Gap) -> bool:
    if event.type not in GROUNDED_CLAIM_TYPES or not event.citations:
        return False
    if gap.message in (FILING_GAP, CALCULATION_GAP):
        return False
    if gap.message == ELIGIBILITY_GAP and not personal_decision(event.text):
        return False
    topics = _topics(gap.query)
    return not topics or bool(topics & _topics(event.text))


_SPLIT = re.compile(
    r"[?;\n]+|(?:,\s*|\s+(?:and|also|plus)\s+)(?=(?:how|where|when|what|which|"
    r"can|do|am|is|should|must|will|calculate|explain|show|help|guide|file)\b)",
    re.I,
)
_FILING = re.compile(
    r"\b(?:portal|click|e[- ]?verif(?:y|ication)|e[- ]?filing|which (?:itr|form|return form)|"
    r"(?:how(?! much)|where|steps?|help|walk me|guide me).{0,70}\b(?:enter|file|filing|"
    r"claim|report|put|submit|verify|fill|upload|download|show|declare)|"
    r"file (?:my|the|an?) (?:itr|return|income tax return))\b",
    re.I,
)
_PERSONAL = re.compile(
    r"(?:(?:^|[.!]\s*)(?:can|may|could|should|do|am)\s+i\b.{0,45}\b(?:claim|deduct|eligible|"
    r"qualify|entitled|use|get|exempt)|my eligibility|does .{1,35} apply to me)\b",
    re.I,
)
_CALCULATE = re.compile(
    r"\b(?:calculate|estimate|work out|how much (?:income[- ]?)?tax|"
    r"how much (?:do|will|would) i (?:owe|pay)|(?:my|a) refund|tax (?:do|will) i owe)\b",
    re.I,
)
_GENERIC = set(
    "and the with from what how which are for can does this that about please "
    "tell explain also give show have will tax income claim deduction deductions "
    "deduct qualify eligible eligibility entitled get could should would "
    "apply use able".split()
)


def requests_calculation(query: str, intent: str | None) -> bool:
    if re.match(
        r"^\s*(?:what (?:is|does)|define|explain)\b", query, re.I
    ) and not re.search(r"\b(?:my|calculate|owe)\b", query, re.I):
        return False
    return intent == "calculation" or bool(_CALCULATE.search(query))


def answer_gaps(
    query: str,
    events: Sequence[ClaimEvent | WithheldEvent],
    *,
    intent: str | None = None,
    sub_queries: Sequence[str] = (),
    calculated: bool = False,
    questions: Sequence[str] = (),
) -> tuple[Gap, ...]:
    """Use the actual requests, not the number of citations, to decide coverage.

    Search rewrites may describe several conditions for one question. Use them
    only for a multi-issue request that has no explicit question boundaries.
    """
    claims = [
        e
        for e in events
        if isinstance(e, ClaimEvent) and e.type in GROUNDED_CLAIM_TYPES and e.citations
    ]
    reasons = {e.reason for e in events if isinstance(e, WithheldEvent)}
    parts = [s.strip(" ,.") for s in _SPLIT.split(query) if s.strip(" ,.")]
    if len(parts) < 2 and intent == "multi_issue" and len(sub_queries) > 1:
        parts = list(sub_queries)
    gaps = []
    multiple_decisions = sum(bool(_PERSONAL.search(part)) for part in parts) > 1
    for index, part in enumerate(parts, 1):
        if _FILING.search(part) and not re.match(r"^(?:what is|define)\b", part, re.I):
            # The current corpus contains legislation, not portal manuals.
            gaps.append(Gap(part, FILING_GAP, index))
        elif _PERSONAL.search(part) or (intent == "eligibility" and len(parts) == 1):
            gap = Gap(part, ELIGIBILITY_GAP, index)
            answered = any(
                _covers_gap(e, gap) if multiple_decisions else personal_decision(e.text)
                for e in claims
            )
            if not answered and (not questions or len(parts) > 1):
                gaps.append(gap)
        elif requests_calculation(part, intent if len(parts) == 1 else None):
            if not calculated and (not questions or len(parts) > 1):
                gaps.append(Gap(part, CALCULATION_GAP, index))
        elif len(parts) > 1:
            # A statement added to answer a clarification is context, not
            # another request. Do not ask to verify it as a separate part.
            if re.match(r"^(?:I |I'm |my |we |our )", part, re.I) and not re.search(
                r"\b(?:what|how|when|why|can I|should I|explain)\b", part, re.I
            ):
                continue
            if not any(_topics(part) & _topics(e.text) for e in claims):
                gaps.append(
                    Gap(
                        part,
                        f"I couldn't verify part {index} of your question. "
                        "Check the Income Tax Department’s e-Filing portal for that detail.",
                    )
                )
    if Violation.OFF_ACT_PROCEDURE in reasons and not any(
        g.message == FILING_GAP for g in gaps
    ):
        gaps.append(Gap(query, FILING_GAP))
    if (
        not gaps
        and claims
        and not questions
        and Violation.UNSUPPORTED_APPLICATION in reasons
    ):
        gaps.append(Gap(query, ELIGIBILITY_GAP))
    if not gaps and claims and Violation.MALFORMED_NO_BASIS in reasons:
        gaps.append(
            Gap(
                query,
                "I couldn't verify the remaining point. A missing source cannot establish a prohibition.",
            )
        )
    return tuple(gaps)


def gap_text(gaps: Sequence[Gap]) -> str:
    """Keep the part number when two unresolved requests have the same outcome."""
    messages = []
    for gap in gaps:
        message = gap.message
        if gap.part and sum(g.message == message for g in gaps) > 1:
            message = f"Part {gap.part}. {message}"
        if gap.message == FILING_GAP:
            # Use fixed labels. Never echo model search rewrites as instructions.
            for pattern, task in (
                (r"\b(?:e[- ]?)?verif(?:y|ication)\b", "how to verify your return"),
                (r"\bwhich (?:itr|form|return form)\b", "which return form to use"),
                (
                    r"\b(?:enter|report|put|declare)\b",
                    "where to enter this on your return",
                ),
                (r"\b(?:upload|submit)\b", "how to submit your return"),
            ):
                if re.search(pattern, gap.query, re.I):
                    message = message.replace("the filing step", task)
                    break
        messages.append(message)
    return "\n".join(messages)
