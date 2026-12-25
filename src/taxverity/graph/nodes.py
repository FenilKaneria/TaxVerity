from __future__ import annotations

import re
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from langgraph.config import get_stream_writer

from taxverity.calculator.materiality import (
    OTHER_INCOME_FIELDS,
    Outcome,
    probe,
    provisional_fields,
)
from taxverity.calculator.presentation import summarize as _computation_summary
from taxverity.calculator.scope import (
    Blocker,
    Computation,
    OutOfScope,
    Route,
    compute,
    route,
)
from taxverity.calculator.scope import run as run_calculator
from taxverity.facts import (
    FIELDS,
    FactField,
    FactStatus,
    UnmappedFact,
    UserFacts,
    ValueKind,
)
from taxverity.generation.claims import (
    ClaimEvent,
    ClaimType,
    WithheldEvent,
    strip_all_markers,
)
from taxverity.generation.verifier import numbers_in
from taxverity.graph.state import (
    CALCULATION_CLARIFY,
    CLARIFY_TEMPLATES,
    OTHER_INCOME_CLARIFY,
    RECENT_TURNS_WINDOW,
    ClarifyEvent,
    FinalEvent,
    GraphDeps,
    GraphState,
    StageEvent,
    TraceEntry,
)
from taxverity.llm.client import LLMError
from taxverity.llm.extract import no_facts
from taxverity.memory.contextualize import (
    is_style_followup,
    needs_contextualization,
)
from taxverity.memory.fact_state import (
    ThreadFactState,
    load_fact_state,
    merge_turn,
    save_fact_state,
)
from taxverity.observability import get_logger
from taxverity.reasoning.validate import (
    ValidatedAnalysis,
    confirmed_situation_refs,
    validate,
)
from taxverity.retrieval.base import ScoredChunk
from taxverity.retrieval.dense import DenseRetrievalError
from taxverity.retrieval.rerank import RerankError
from taxverity.safety.classifier import Intent, ScopeCategory
from taxverity.safety.evidence_gate import (
    CALCULATION_GAP,
    answer_gaps,
    gap_text,
    merge_replies,
    release,
    requests_calculation,
)
from taxverity.threads.store import append_message, list_messages

logger = get_logger(__name__)

Writer = Callable[[Any], None]

RETRY_POOL = 40

# Sub-query searches run concurrently, two at a time. Each search
# makes its Jina calls (embed, then rerank) one after another, so two workers
# never exceed Jina's free-tier concurrency limit of 2.
SUBQUERY_WORKERS = 2

_AMOUNT_FIELDS = tuple(f for f in FactField if FIELDS[f].kind is ValueKind.MONEY)


# A possessive, or a first-person statement of the kind that
# carries a fact ("I earn", "I'm 65", "we sold"). Deliberately not a bare "I"
# or "me": "I didn't understand, give me an example" states nothing.
_FACT_CUE = re.compile(
    r"\b(?:my|mine|our|ours|i'?m|i am|i was|i have|i've|i had|we are|we're|we "
    r"have|we've|(?:i|we) (?:earn|earned|pay|paid|live|lived|own|owned|sold|bought|"
    r"work|worked|get|got|receive|received|invest|invested|rent|rented|retired|"
    r"turned|spend|spent|hold|held|inherited|gifted))\b",
    re.IGNORECASE,
)


# "section 22(1)", "Schedule XV(1)", "the Act, 2025": numbers that name law,
# not the person. Masked before the figure check; anything this misses (a bare
# "80C") only makes the gate call extraction when it need not.
_PROVISION_REF = re.compile(
    r"\b(?:sections?|sec\.|s\.|u/s|sub-sections?|clauses?|schedules?|chapters?)"
    r"\s+[\w()]+|\bAct,?\s+\d{4}\b",
    re.IGNORECASE,
)


def may_state_facts(turn: str) -> bool:
    """Whether a turn could carry a fact worth an extraction call: a figure (digits or
    number words) or a fact-bearing first-person cue."""
    figures = numbers_in(_PROVISION_REF.sub(" ", turn))
    return bool(figures) or _FACT_CUE.search(turn) is not None


def _has_amount_fact(facts: UserFacts) -> bool:
    return any(
        (known := facts.get(field_)) is not None
        and known.status in (FactStatus.STATED, FactStatus.INFERRED)
        for field_ in _AMOUNT_FIELDS
    )


def load_thread(
    state: GraphState, deps: GraphDeps, writer: Writer | None = None
) -> dict:
    emit = writer or get_stream_writer()
    emit(StageEvent(stage="thinking").model_dump())
    messages = list_messages(deps.conn, state["user_id"], state["thread_id"])
    user_turns = [message.content for message in messages if message.role == "user"]
    fact_state = load_fact_state(deps.conn, state["user_id"], state["thread_id"])
    previous_answer = _previous_answer(messages)
    return {
        "prior_turns": user_turns[-RECENT_TURNS_WINDOW:],
        "previous_answer": previous_answer,
        "previous_citations": _previous_citations(messages),
        "style_followup": is_style_followup(state.get("question", ""), previous_answer),
        "turn": len(user_turns) + 1,
        "fact_state": fact_state,
    }


def _previous_answer(messages: Sequence[Any]) -> str:
    for message in reversed(messages):
        if message.role != "assistant":
            continue
        lines = (strip_all_markers(line) for line in message.content.splitlines())
        return "\n".join(line for line in lines if line)
    return ""


def _previous_citations(messages: Sequence[Any]) -> tuple[str, ...]:
    for message in reversed(messages):
        if message.role != "assistant":
            continue
        records = (message.payload or {}).get("citations") or ()
        paths = (record.get("path") for record in records if isinstance(record, dict))
        return tuple(dict.fromkeys(path for path in paths if path))
    return ()


def classify(state: GraphState, deps: GraphDeps, writer: Writer | None = None) -> dict:
    """Also resolves a follow-up, replacing the separate contextualize call."""
    question = state["question"]
    prior_turns = state.get("prior_turns") or []
    follow_up = needs_contextualization(question, prior_turns)
    result = deps.classifier.classify(
        question,
        prior_turns=prior_turns if follow_up else (),
        previous_answer=state.get("previous_answer", "") if follow_up else "",
    )
    # A follow-up is answered as the classifier's resolved restatement of it,
    # a standalone question as the person wrote it.
    query = (getattr(result, "tax_request", "") or question) if follow_up else question
    search_query = getattr(result, "search_query", None) or query
    sub_queries = tuple(getattr(result, "sub_queries", None) or ())
    reopened = False
    if (
        follow_up
        and result.category is ScopeCategory.IN_SCOPE
        and "?" not in question
        and query.strip() == question.strip()
        and may_state_facts(question)
    ):
        query = f"{prior_turns[-1]}\n{question}"
        result = deps.classifier.classify(query, prior_turns=(), previous_answer="")
        search_query = getattr(result, "search_query", None) or query
        sub_queries = tuple(getattr(result, "sub_queries", None) or ())
        reopened = True
    intent = getattr(result, "intent", None) or Intent.EXPLANATION
    return {
        "query": query,
        "category": result.category,
        "fixed_response": result.response,
        "search_query": search_query,
        "sub_queries": sub_queries,
        "intent": intent,
        "reopened": reopened,
    }


def respond_fixed(
    state: GraphState, deps: GraphDeps, writer: Writer | None = None
) -> dict:
    """Reached only for `adjacent | out_of_scope | prohibited`."""
    return {
        "answer_text": state["fixed_response"],
        "events": [],
        "computation": None,
        "clarify_questions": (),
    }


def respond_conversational(
    state: GraphState, deps: GraphDeps, writer: Writer | None = None
) -> dict:
    """Reached only for `conversational`."""
    return {
        "answer_text": deps.conversational.reply(state["query"]),
        "events": [],
        "computation": None,
        "clarify_questions": (),
    }


def extract_facts(
    state: GraphState, deps: GraphDeps, writer: Writer | None = None
) -> dict:
    # The raw turn, never the contextualized query: a follow-up
    # rewrite resolves references for retrieval, it is never fact truth.
    question = state["question"]
    # Rule 01's deterministic pre-check, the same shape as the
    # contextualizer's skip. A reasoning intent always extracts, since its
    # answer applies the person's facts; any other intent extracts only when
    # the turn itself could state one.
    intent = state.get("intent", Intent.EXPLANATION)
    if intent not in _REASONING_INTENTS and not may_state_facts(question):
        return {"extraction": no_facts()}
    return {"extraction": deps.extractor.extract(question)}


def merge_facts(
    state: GraphState, deps: GraphDeps, writer: Writer | None = None
) -> dict:
    emit = writer or get_stream_writer()
    extraction = state["extraction"]
    situation_facts = getattr(extraction, "situation_facts", None) or ()
    merged = merge_turn(
        state["fact_state"],
        extraction.facts,
        turn=state["turn"],
        situation_facts=situation_facts,
    )
    save_fact_state(deps.conn, state["user_id"], state["thread_id"], merged)
    emit(StageEvent(stage="facts", facts=_facts_payload(merged)).model_dump())
    return {"fact_state": merged}


def retrieve(state: GraphState, deps: GraphDeps, writer: Writer | None = None) -> dict:
    return _retrieve(state, deps, writer, k=deps.pool_k, expand=False)


def retrieve_retry(
    state: GraphState, deps: GraphDeps, writer: Writer | None = None
) -> dict:
    emit = writer or get_stream_writer()
    emit(StageEvent(stage="refining search").model_dump())
    focus = tuple(dict.fromkeys(gap.query for gap in state.get("gaps", ())))[:4]
    retry_state = {**state, "sub_queries": focus} if focus else state
    try:
        result = _retrieve(retry_state, deps, writer, k=RETRY_POOL, expand=True)
        # Passage numbers are local to one pack. Recheck conditions if they change.
        if result["pack"].units != state.get("pack", result["pack"]).units:
            analysis = reason({**state, **result}, deps, writer=emit)
            result.update(analysis)
            previous_questions = {m.question for m in state.get("missing_facts", ())}
            retained = tuple(
                q
                for q in state.get("clarify_questions", ())
                if q not in previous_questions
            )
            result.update(
                decide(
                    {**state, **result, "clarify_questions": retained},
                    deps,
                    writer=emit,
                )
            )
    except (LLMError, DenseRetrievalError, RerankError, TimeoutError, ConnectionError):
        logger.warning("Corrective search failed. Preserving the first response.")
        return {"retried": True, "retry_failed": True}
    result["retried"] = True
    return result


def _merge_subquery_results(
    per_query: Sequence[Sequence[ScoredChunk]], limit: int
) -> list[ScoredChunk]:
    seen: set[str] = set()
    merged: list[ScoredChunk] = []
    depth = max((len(results) for results in per_query), default=0)
    for i in range(depth):
        for results in per_query:
            if len(merged) >= limit:
                return merged
            if i >= len(results):
                continue
            result = results[i]
            if result.chunk.chunk_id in seen:
                continue
            seen.add(result.chunk.chunk_id)
            merged.append(result)
    return merged


def pinned_first(
    pins: Sequence[ScoredChunk], results: Sequence[ScoredChunk]
) -> list[ScoredChunk]:
    """The calculator's own provisions ahead of the ranking for a calculation question:
    a first "can you calculate my tax?" names no section, so the citation shortcut never
    fires, and the ranking alone surfaced ss.190/405 rather than the slab rates on a
    live turn."""
    pinned = {pin.chunk.chunk_id for pin in pins}
    return [
        *pins,
        *(result for result in results if result.chunk.chunk_id not in pinned),
    ]


def _style_pins(state: GraphState, deps: GraphDeps) -> list[ScoredChunk]:
    """The passages the last answer cited, for a style follow-up ("explain simply")."""
    if not state.get("style_followup") or deps.citation_lookup is None:
        return []
    found = (deps.citation_lookup(path) for path in state.get("previous_citations", ()))
    # Two cited paths can resolve to the same chunk (an ancestor fallback).
    unique = {hit.chunk.chunk_id: hit for hit in found if hit is not None}
    return list(unique.values())


def _retrieve(
    state: GraphState, deps: GraphDeps, writer: Writer | None, *, k: int, expand: bool
) -> dict:
    emit = writer or get_stream_writer()
    # The first pass only: a corrective retry searches afresh, which is also
    # what rescues a message misread as a style follow-up.
    style_pins = [] if expand else _style_pins(state, deps)
    if style_pins:
        pack = deps.packer.pack(pinned_first(style_pins, []), expand=False)
        emit(
            StageEvent(
                stage="evidence", chunks=tuple(unit.citation for unit in pack.units)
            ).model_dump()
        )
        return {"pack": pack, "trace": []}
    base_query = state.get("search_query") or state["query"]
    sub_queries = tuple(state.get("sub_queries") or ())
    own = state["query"]
    if own.strip() and own.strip() != base_query.strip() and own not in sub_queries:
        sub_queries = (*(sub_queries or (base_query,)), own)
    sub_trace: list[dict[str, str | float]] = []
    if sub_queries:

        def timed_search(sub_query: str) -> tuple[Sequence[ScoredChunk], float]:
            started = time.perf_counter()
            try:
                found = deps.retriever.search(sub_query, k)
            except (DenseRetrievalError, RerankError, TimeoutError, ConnectionError):
                if expand or len(sub_queries) == 1:
                    raise
                # Keep other searches usable and retry only the unanswered part.
                logger.warning("One part of a multi-part search failed.")
                found = []
            return found, (time.perf_counter() - started) * 1000

        with ThreadPoolExecutor(max_workers=SUBQUERY_WORKERS) as pool:
            timed = list(pool.map(timed_search, sub_queries))
        per_query = [found for found, _ in timed]
        sub_trace = [
            {"node": f"retrieve.subquery.{i}", "ms": ms}
            for i, (_, ms) in enumerate(timed, start=1)
        ]
        results = _merge_subquery_results(per_query, k)
    else:
        results = list(deps.retriever.search(base_query, k))
    if state.get("intent") is Intent.CALCULATION:
        results = pinned_first(deps.calc_pins, results)
    # A first pass fills leftover budget with what its hits refer
    # to; the retry's `expand` already brings references, ahead of the tail.
    # The question's own words and the rewrite both choose what an
    # oversize hit is excerpted to.
    pack = deps.packer.pack(
        results,
        expand=expand,
        fill_refs=not expand,
        query=f"{state['query']} {base_query}",
    )
    emit(
        StageEvent(
            stage="evidence", chunks=tuple(unit.citation for unit in pack.units)
        ).model_dump()
    )
    return {"pack": pack, "trace": sub_trace}


def route_calc(
    state: GraphState, deps: GraphDeps, writer: Writer | None = None
) -> dict:
    emit = writer or get_stream_writer()
    thread = state["fact_state"]
    facts = thread.as_user_facts()
    intent = state.get("intent")
    if intent is not None and not requests_calculation(state.get("query", ""), intent):
        # A definition should not trigger a calculator questionnaire just
        # because this thread already contains a salary.
        return {"computation": None, "assumed_nil": (), "clarify_questions": ()}
    extraction = state.get("extraction")
    unmodelled = list(extraction.facts.unmapped) if extraction else []
    for fact in thread.situation_facts():
        description = f"{fact.name} {fact.raw_value} {fact.source_span}".replace(
            "_", " "
        )
        if re.search(
            r"\b(?:income|earn\w*|freelanc\w*|business|gains?|dividends?|rental|crypto\w*)\b",
            description,
            re.I,
        ):
            unmodelled.append(
                UnmappedFact(
                    name=fact.name,
                    raw_value=fact.raw_value,
                    source_span=fact.source_span,
                )
            )
    decision = route(facts.model_copy(update={"unmapped": tuple(unmodelled)}))
    computation: Computation | None = None
    clarify_questions: tuple[str, ...] = ()
    assumed: tuple[FactField, ...] = ()
    if decision.route is Route.COMPUTE:
        computation = compute(decision)
    elif decision.route is Route.INCOMPLETE and _has_amount_fact(facts):
        # A stated salary is answered with a figure where it can be: other
        # income never mentioned is taken as nil (`Reason.PROVISIONAL`), the
        # answer says so in fixed text, and one question covers it. A fact
        # that moves the tax and has a fixed set of values (residential
        # status) is asked and the figure waits. So the questions follow the
        # facts: none when everything is known, one per real gap otherwise.
        found = probe(facts, decision, provisional=True)
        assumed = provisional_fields(found)
        if found.inputs is not None:
            computation = run_calculator(found.inputs)
        else:
            assumed = ()
        asked = [
            CLARIFY_TEMPLATES[finding.field]
            for finding in found.by_outcome(Outcome.ASK)
        ]
        if any(f in provisional_fields(found) for f in OTHER_INCOME_FIELDS):
            asked.append(OTHER_INCOME_CLARIFY)
        clarify_questions = tuple(asked)
    elif decision.route is Route.INCOMPLETE and intent in (
        Intent.CALCULATION,
        Intent.MULTI_ISSUE,
    ):
        clarify_questions = (CALCULATION_CLARIFY,)
    if clarify_questions:
        emit(ClarifyEvent(questions=clarify_questions).model_dump())
    return {
        "scope_decision": decision,
        "computation": computation,
        "assumed_nil": assumed,
        "clarify_questions": clarify_questions,
    }


_REASONING_INTENTS = frozenset(
    {
        Intent.ELIGIBILITY,
        Intent.DEDUCTION_EXEMPTION,
        Intent.CALCULATION,
        Intent.COMPARISON,
        Intent.APPLICABILITY,
        Intent.MULTI_ISSUE,
    }
)

_NO_ANALYSIS: dict[str, Any] = {
    "legal_rules": (),
    "applicability": (),
    "missing_facts": (),
    "answer_plan": None,
}


def reason(state: GraphState, deps: GraphDeps, writer: Writer | None = None) -> dict:
    """Structured legal analysis of the pack, joined after `retrieve` and the
    facts/calculator branch (`build.py`, `defer=True`) and feeding `decide`."""
    intent = state.get("intent", Intent.EXPLANATION)
    if intent not in _REASONING_INTENTS:
        return dict(_NO_ANALYSIS)

    emit = writer or get_stream_writer()
    emit(StageEvent(stage="analysing").model_dump())
    result = deps.reasoner.reason(
        state["query"], state["pack"], state["fact_state"], state.get("computation")
    )
    if result.analysis is None:
        return dict(_NO_ANALYSIS)

    validated = validate(result.analysis, state["pack"], fact_state=state["fact_state"])
    if not validated.has_governing_rule:
        logger.warning("no legal rule survived reasoning validation for this turn")
        return dict(_NO_ANALYSIS)

    return {
        "legal_rules": validated.legal_rules,
        "applicability": validated.applicability,
        "missing_facts": validated.missing_facts,
        "answer_plan": validated.answer_plan,
    }


def decide(state: GraphState, deps: GraphDeps, writer: Writer | None = None) -> dict:
    """Deterministic clarify | answer gate, downstream of `reason` (20.5), wired between
    `reason` and `generate_verify` (`build.py`)."""
    emit = writer or get_stream_writer()
    existing = state.get("clarify_questions", ())
    if CALCULATION_CLARIFY in existing:
        # The calculator's income question comes first: reasoning questions
        # asked before any figure exists re-ask it in other words, and any
        # still material once the income is known are asked on that turn.
        return {"clarify_questions": existing}
    material_questions = tuple(
        missing.question
        for missing in state.get("missing_facts", ())
        if missing.material
    )
    new_questions: tuple[str, ...] = ()
    asked_topics = {topic for q in existing for topic in _question_topics(q)}
    if state.get("computation") is not None:
        # The calculator already worked the figure out; never ask for it.
        asked_topics.add("computed_tax")
    for question in material_questions:
        topics = _question_topics(question)
        if question in existing or topics & asked_topics:
            continue
        new_questions += (question,)
        asked_topics |= topics
    if new_questions:
        emit(ClarifyEvent(questions=new_questions).model_dump())
    return {"clarify_questions": existing + new_questions}


def _answers_the_last_questions(state: GraphState) -> bool:
    question = state.get("question", "")
    return bool(state.get("reopened")) or (
        state.get("computation") is not None
        and "?" not in question
        and may_state_facts(question)
    )


# Facts a clarify question can be about, by a word it must use to ask for it.
# Only for recognising a repeat; a question matching none is always kept.
_QUESTION_TOPICS = {
    "residency": re.compile(r"\bresiden", re.IGNORECASE),
    "age": re.compile(r"\b(?:age|aged|senior citizen|years old)\b", re.IGNORECASE),
    "salary": re.compile(r"\bsalary\b", re.IGNORECASE),
    "regime": re.compile(r"\bregime\b|\bopt(?:ed|ing)? out\b", re.IGNORECASE),
    "computed_tax": re.compile(
        r"\btax (?:payable|amount)\b|\bincome.?tax payable\b|\brebate\b",
        re.IGNORECASE,
    ),
}


def _question_topics(question: str) -> set[str]:
    return {name for name, cue in _QUESTION_TOPICS.items() if cue.search(question)}


def _analysis_from_state(state: GraphState) -> ValidatedAnalysis | None:
    legal_rules = state.get("legal_rules") or ()
    if not legal_rules:
        return None
    return ValidatedAnalysis(
        legal_rules=legal_rules,
        applicability=state.get("applicability") or (),
        missing_facts=state.get("missing_facts") or (),
        answer_plan=state["answer_plan"],
        situation_refs=confirmed_situation_refs(state["fact_state"]),
    )


def generate_verify(
    state: GraphState, deps: GraphDeps, writer: Writer | None = None
) -> dict:
    """Releases only what will be served."""
    emit = writer or get_stream_writer()
    if state.get("retry_failed"):
        for event in state.get("released", []):
            emit(event.model_dump())
        return {}
    try:
        return _generate_response(state, deps, emit)
    except (LLMError, TimeoutError, ConnectionError):
        if not state.get("retried"):
            raise
        logger.warning("Corrective generation failed. Preserving the first response.")
        for event in state.get("released", []):
            emit(event.model_dump())
        return {}


def _generate_response(state: GraphState, deps: GraphDeps, emit: Writer) -> dict:
    facts = state["fact_state"].as_user_facts()
    emit(StageEvent(stage="writing").model_dump())
    events = deps.generator.generate(
        state["query"],
        state["pack"],
        facts=facts,
        computation=state["computation"],
        analysis=_analysis_from_state(state),
        request=state.get("question"),
        # A statement answering the last turn's questions ("I'm resident, my
        # salary is my only income") gets a fresh answer to the reopened
        # request, figure first, not a follow-up note on the last answer.
        previous_answer=None
        if _answers_the_last_questions(state)
        else state.get("previous_answer") or None,
        calculation_pending=CALCULATION_CLARIFY in state.get("clarify_questions", ()),
        style_request=bool(state.get("style_followup")),
        intent=state.get("intent"),
        assumed_nil=state.get("assumed_nil", ()),
        on_repair=lambda: emit(StageEvent(stage="checking").model_dump()),
    )
    answer_text, released = release(state["pack"], events)
    previous = state.get("released") or []
    if state.get("retried") and previous:
        released = merge_replies(previous, released, state.get("gaps", ()))
        answer_text = None
    gaps = answer_gaps(
        state["query"],
        released or events,
        intent=state.get("intent"),
        sub_queries=state.get("sub_queries", ()),
        calculated=any(
            isinstance(e, ClaimEvent) and e.type is ClaimType.COMPUTATION
            for e in released
        ),
        questions=state.get("clarify_questions", ()),
    )
    if gaps:
        answer_text = gap_text(gaps)
    decision = state.get("scope_decision")
    if decision and decision.route is Route.TEXT_ONLY:
        explanation = _unsupported_calculation(decision.blockers)
        answer_text = "\n".join(filter(None, (explanation, answer_text)))
        if CALCULATION_GAP not in answer_text:
            answer_text += "\n" + CALCULATION_GAP
    elif released and state.get("computation") and state["computation"].not_computed:
        answer_text = "\n".join(filter(None, [answer_text, CALCULATION_GAP]))
    # Wait for the one retry before emitting anything. The first answer can
    # still supply a verified part if the new search turns up nothing.
    if state.get("retried") or (released and not gaps):
        for event in released:
            emit(event.model_dump())
    return {
        "events": released or list(events),
        "released": released,
        "answer_text": answer_text,
        "gaps": gaps,
    }


def _unsupported_calculation(blockers: Sequence[Blocker]) -> str:
    explanations = {
        OutOfScope.UNSUPPORTED_REGIME: "I don’t have verified old regime rates.",
        OutOfScope.UNSUPPORTED_TAX_YEAR: "I don’t have verified rates for that period.",
        OutOfScope.DEDUCTION_NOT_IDENTIFIED: "I need the name of the deduction to check how it affects your tax.",
        OutOfScope.UNMAPPED_FACT: "The calculator can’t account for all the details you gave.",
    }
    income = {
        FactField.HOUSE_PROPERTY_INCOME: "income or losses from house property",
        FactField.BUSINESS_INCOME: "business income or losses",
        FactField.CAPITAL_GAINS_SHORT_TERM: "short-term capital gains or losses",
        FactField.CAPITAL_GAINS_LONG_TERM: "long-term capital gains or losses",
    }
    messages = []
    for blocker in blockers:
        if blocker.reason is OutOfScope.HEAD_NOT_COMPUTED:
            messages.append(f"The calculator doesn’t cover {income[blocker.field]}.")
        else:
            messages.append(explanations[blocker.reason])
    return " ".join(dict.fromkeys(messages))


def finalize(state: GraphState, deps: GraphDeps, writer: Writer | None = None) -> dict:
    """Persists the turn — this node, not `merge_facts`, owns messages, so a crash mid-
    generation leaves no assistant message for a user turn nobody saw answered."""
    emit = writer or get_stream_writer()
    decision = state.get("scope_decision")
    route_label = (
        decision.route.value if decision is not None else state["category"].value
    )
    events = state.get("released", state.get("events", []))
    answer_text = state.get("answer_text")
    text = "\n".join(filter(None, [answer_text, _served_text(events)]))
    computation = state.get("computation")
    summary = None
    if computation is not None and any(
        isinstance(e, ClaimEvent) and e.type is ClaimType.COMPUTATION for e in events
    ):
        summary = _computation_summary(computation, state.get("assumed_nil", ()))
    citations = _served_citations(events)
    pack = state.get("pack")
    searched = (
        tuple(unit.citation for unit in pack.units)
        if answer_text is not None and pack is not None and not events
        else ()
    )
    trace = tuple(TraceEntry(**entry) for entry in state.get("trace", []))
    final_event = FinalEvent(
        route=route_label,
        computation=summary,
        citations=citations,
        text=answer_text,
        searched=searched,
        trace=trace,
    )
    append_message(
        deps.conn, state["user_id"], state["thread_id"], "user", state["question"]
    )
    append_message(
        deps.conn,
        state["user_id"],
        state["thread_id"],
        "assistant",
        text,
        payload={
            "citations": _served_citation_records(events),
            "computation": summary,
            "withheld": _withheld_records(events),
            "clarify_questions": list(state.get("clarify_questions", ())),
            "trace": [entry.model_dump() for entry in trace],
            "structured": answer_text is None or bool(events),
        },
    )
    emit(final_event.model_dump())
    return {"final": final_event}


def _facts_payload(state: ThreadFactState) -> dict[str, str]:
    return {fact.field.value: str(fact.value) for fact in state.facts.values()}


def _served_text(events: list[ClaimEvent | WithheldEvent]) -> str:
    return "\n".join(event.text for event in events if isinstance(event, ClaimEvent))


def _served_citations(events: list[ClaimEvent | WithheldEvent]) -> tuple[str, ...]:
    seen: list[str] = []
    for event in events:
        if not isinstance(event, ClaimEvent):
            continue
        for citation in event.citations:
            if citation.path not in seen:
                seen.append(citation.path)
    return tuple(seen)


def _served_citation_records(
    events: list[ClaimEvent | WithheldEvent],
) -> list[dict[str, str | int]]:
    """First-seen (marker, path, quote) triples, persisted on the message so history can
    both reopen the citation dialog and resolve the `[n]` markers still embedded in the
    persisted text — without a live turn's own `cited` state."""
    seen: set[int] = set()
    records: list[dict[str, str | int]] = []
    for event in events:
        if not isinstance(event, ClaimEvent):
            continue
        for citation in event.citations:
            if citation.marker in seen:
                continue
            seen.add(citation.marker)
            records.append(
                {
                    "marker": citation.marker,
                    "path": citation.path,
                    "quote": citation.quote,
                }
            )
    return records


def _withheld_records(events: list[ClaimEvent | WithheldEvent]) -> list[dict[str, str]]:
    return [
        {"id": str(event.id), "reason": event.reason}
        for event in events
        if isinstance(event, WithheldEvent)
    ]
