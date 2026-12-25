"""What the generator emits, and how a stream becomes it."""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

CLAIMS_STAGE_VERSION = 8

# Legacy openers stay recognisable so they can be withheld explicitly.
NO_BASIS_OPENERS = ("The Act does not", "The Act is silent on", "Nothing in the Act")

UNKNOWN_OPENERS = ("This can't yet be determined", "This cannot yet be determined")

_HEADING = re.compile(r"^#{1,6}\s+\S")
CALC_MARKER = "[calc]"
FACT_MARKER = "[fact]"
# An EXAMPLE line illustrates a cited rule with hypothetical
# figures. The marker says "illustration", and the fixed openers make the
# hypothetical framing visible to the reader, not only to the verifier.
EXAMPLE_MARKER = "[eg]"
EXAMPLE_OPENERS = (
    "For example", "For instance", "Suppose", "Say ", "Say,", "Imagine", "E.g.", "e.g.",
)  # fmt: skip
# Legacy drafts can still use this marker. It never authorizes a step.
GUIDE_MARKER = "[guide]"
MARKER = re.compile(r"\[(\d+)\]")
_NON_CITATION_MARKERS = (CALC_MARKER, FACT_MARKER, EXAMPLE_MARKER, GUIDE_MARKER)


class ClaimType(StrEnum):
    # A "### " section label ("In short", "What to do next") or any other
    # markdown heading. Structural only — no citation, no figure, never
    # restates the Act.
    HEADING = "heading"
    # General rule or explanation with a citation to its supporting passage.
    CONTENT = "content"
    # Only the calculator may supply labelled amounts.
    COMPUTATION = "computation"
    # A personal conclusion needs verified conditions, with or without [fact].
    APPLICATION = "application"
    # Classified for rejection. Retrieval cannot prove that the Act is silent.
    NO_BASIS = "no_basis"
    # "This can't yet be determined because …" — unlike NO_BASIS, this cites
    # the `[n]` of the specific condition the reasoning analysis marked
    # `unknown` (verifier.py).
    UNKNOWN = "unknown"
    # "Suppose your loss is ₹3,00,000 … [2][eg]". Illustrates
    # a cited rule; hypothetical inputs need no source, but a rate, limit,
    # threshold or section number must still ground in the cited passage, and
    # any equation it shows must add up (verifier.py). Never counts towards
    # the evidence gate on its own.
    EXAMPLE = "example"
    # Classified for rejection until procedural sources can be verified.
    GUIDANCE = "guidance"


class Citation(BaseModel):
    """Resolved by the verifier from a `[n]` marker — never trusted from the model,
    which supplies only the bare integer inline in the claim's text."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    marker: int = Field(ge=1)
    path: str = Field(min_length=1)
    # An excerpt of the cited passage, for the frontend's citation popup —
    # not a model-chosen quote (there is none to choose anymore).
    quote: str = Field(min_length=1)


class Claim(BaseModel):
    """One released line, its citations filled in by the verifier."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    type: ClaimType
    text: str = Field(min_length=1)
    citations: tuple[Citation, ...] = ()


class MalformedClaim(ValueError):
    """A line with no usable content once markers are stripped, or one that is nothing
    but a marker."""


class ClaimEvent(BaseModel):
    """A released claim."""

    model_config = ConfigDict(frozen=True)

    id: int
    type: ClaimType
    text: str
    citations: tuple[Citation, ...]
    verified: Literal[True] = True


class WithheldEvent(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: int
    reason: str


DISCLAIMER = (
    "This is general information about the Income-tax Act, 2025, not "
    "professional tax advice. Confirm anything material with a qualified "
    "professional before acting on it."
)


_BULLET = re.compile(r"^[-*•]\s+")
# A numbered step, "1. " or "1) ". The digits are list syntax,
# never a figure the line states; the frontend numbers the list itself.
_LIST_NUMBER = re.compile(r"^\d{1,2}[.)]\s+")


def strip_list_number(text: str) -> str:
    """The line without a leading step number, so the verifier never reads the "2" of
    "2."""
    return _LIST_NUMBER.sub("", text.strip())


def line_body(text: str) -> str:
    """The line without its bullet or step number, so a fixed opener is recognised
    however the model listed it."""
    return _BULLET.sub("", strip_list_number(text))


_PERSONAL_DECISION = re.compile(
    r"\byou(?:['’]re|\s+are|\s+aren['’]t)?\s+(?:(?:do|did|will|would)\s+)?"
    r"(?:(?:not|don['’]t|definitely|also|still|fully|now|clearly|no longer)\s+)*"
    r"(?:qualif\w*|eligible|ineligible|entitled|allowed|permitted|exempt|liable|"
    r"meet|satisfy|can(?:not|['’]t)?|may|must|should|need to|have to|owe|get)\b"
    r"|\byour\s+[^.?!]{0,60}\b(?:qualif\w*|eligible|ineligible|allowed|disallowed|"
    r"deductible|taxable|exempt|approved|denied)\b"
    r"|\b(?:applies|does not apply|is available)\s+to you\b"
    r"|\b(?:eligible|available|allowed|deductible|exempt)\s+(?:for you|in your case)\b"
    r"|^(?:yes|no)[,!. –—-]|^(?:claim|deduct|choose|use|opt for)\s+",
    re.IGNORECASE,
)


def personal_decision(text: str) -> bool:
    return bool(_PERSONAL_DECISION.search(line_body(text).replace("*", "")))


def classify_line(text: str) -> ClaimType:
    if _HEADING.match(text):
        return ClaimType.HEADING
    # Checked before every opener, so a line marked [guide] is
    # always verified as guidance — its stricter checks then catch any law
    # it states, whatever words it opens with.
    if GUIDE_MARKER in text:
        return ClaimType.GUIDANCE
    body = line_body(text)
    # "The Act does not allow X [3]" cites the passage that says so — a
    # grounded statement, verified as content. Only an uncited opener line is
    # the Act's silence.
    if body.startswith(NO_BASIS_OPENERS) and not MARKER.search(text):
        return ClaimType.NO_BASIS
    if body.startswith(UNKNOWN_OPENERS):
        return ClaimType.UNKNOWN
    if EXAMPLE_MARKER in text:
        return ClaimType.EXAMPLE
    if CALC_MARKER in text:
        return ClaimType.COMPUTATION
    if FACT_MARKER in text or personal_decision(text):
        return ClaimType.APPLICATION
    return ClaimType.CONTENT


def parse_claim(line: str) -> Claim:
    text = line.strip()
    without_markers = MARKER.sub("", strip_non_citation_markers(text))
    if not without_markers.lstrip("#-* ").strip():
        raise MalformedClaim(
            "no content once markers and markdown punctuation are stripped"
        )
    return Claim(type=classify_line(text), text=text)


def strip_non_citation_markers(text: str) -> str:
    for marker in _NON_CITATION_MARKERS:
        text = text.replace(marker, "")
    return text


def strip_all_markers(text: str) -> str:
    """Plain prose of a served line, for re-use as context on a follow-up — its `[n]`
    numbers belonged to that turn's pack and mean nothing now."""
    return re.sub(
        r"\s+([.,;:])", r"\1", MARKER.sub("", strip_non_citation_markers(text))
    ).strip()


class LineBuffer:
    """Complete lines out of arbitrarily split text deltas."""

    def __init__(self) -> None:
        self._partial = ""

    def feed(self, delta: str) -> list[str]:
        text = self._partial + delta
        *complete, self._partial = text.split("\n")
        return [line for line in (_clean(raw) for raw in complete) if line]

    def flush(self) -> list[str]:
        # The last line of a stream has no trailing newline.
        line, self._partial = _clean(self._partial), ""
        return [line] if line else []


def split_lines(text: str) -> list[str]:
    buffer = LineBuffer()
    return buffer.feed(text) + buffer.flush()


def iter_lines(deltas: Iterable[str]) -> Iterator[str]:
    """Closing this closes the source too, so a stopped answer stops its stream."""
    source = iter(deltas)
    buffer = LineBuffer()
    try:
        for delta in source:
            yield from buffer.feed(delta)
        yield from buffer.flush()
    finally:
        close = getattr(source, "close", None)
        if close is not None:
            close()


def _clean(raw: str) -> str:
    line = raw.strip()
    # A model sometimes fences its output despite the prompt. A fence carries no
    # claim, so it is dropped rather than withheld as a malformed one.
    if line.startswith("```"):
        return ""
    return line
