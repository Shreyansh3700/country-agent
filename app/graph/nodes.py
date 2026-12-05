"""Graph nodes. Each node takes the state and returns a partial state update."""
import asyncio
import logging
import re
from typing import Any

from app.graph.state import AgentState
from app.llm import LLMService
from app.logging_setup import log
from app.schemas import Intent
from app.tools.countries_client import (
    ALIASES,
    AmbiguousCountry,
    CountriesClient,
    CountryNotFound,
    UpstreamError,
)
from app.tools.fields import DEFAULT_FIELDS, FIELD_NAMES, extract_fields

logger = logging.getLogger(__name__)

MAX_COUNTRIES = 5
SUPPORTED_TEXT = ", ".join(f.replace("_", " ") for f in FIELD_NAMES)
OFF_TOPIC_MSG = (
    f"I answer questions about countries: {SUPPORTED_TEXT}. "
    "Which country do you want to know about?"
)


FOLLOWUP_NO_CONTEXT_MSG = (
    "Which country do you mean? Ask with a country name, for example: Capital of Japan."
)


def _dedupe(items: list[str]) -> list[str]:
    return list(dict.fromkeys(i.strip() for i in items if i.strip()))


def _has_phrase(phrase: str, text: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text) is not None


# Aliases that are also ordinary English words: they count only in capitals ("US", not "us").
_WORD_ALIASES = {"us"}


def _alias_in(alias: str, question: str) -> bool:
    if alias in _WORD_ALIASES:
        return _has_phrase(alias.upper(), question)
    return _has_phrase(alias, question.casefold())


def _named_in(country: str, question: str) -> bool:
    """True if the question itself names the country, directly or by a known alias.

    'What about Spain?' names Spain; 'What about the USA?' names United States
    through ALIASES; 'And its capital?' names nothing.
    """
    c = country.casefold().strip()
    if c and _has_phrase(c, question.casefold()):
        return True
    code = ALIASES.get(c)
    return code is not None and any(
        v == code and _alias_in(alias, question) for alias, v in ALIASES.items()
    )


def _grounded_countries(countries: list[str], question: str, context_countries: list[str]) -> list[str]:
    """For a follow-up, keep only countries the user named or the conversation already had.

    The LLM fills a missing country with a guess ('And its capital?' -> United States).
    A country is real input only if the question names it or the previous answer was about it.
    """
    known = {c.casefold() for c in context_countries}
    return [c for c in countries if _named_in(c, question) or c.casefold() in known]


_FIELD_WORDS = {w for f in FIELD_NAMES for w in f.split("_")} | {"currency", "language", "timezone"}


def _mentions_supported_field(text: str) -> bool:
    """'population of mars' -> True: the fact is supported, the place is not a country."""
    return bool(_FIELD_WORDS & set(text.casefold().replace("_", " ").split()))


def unsupported_msg(unsupported: list[str]) -> str:
    what = ", ".join(unsupported) if unsupported else "that"
    return f"I don't have data on {what}. I can answer: {SUPPORTED_TEXT}."


def classify(intent: Intent, countries: list[str], fields: list[str],
             unsupported: list[str], data_as_of: str) -> str | None:
    """Return a clarification message if the graph should stop here, else None.

    Every message is fixed text from code: the LLM only extracts structure, it never
    writes what the user reads at this step.
    """
    if countries and intent.time_qualifier:
        # One data snapshot only: answering "in 1950" with today's figure is a grounding failure.
        return (
            f"I only have one snapshot of country data (from around {data_as_of}), "
            f"so I can't answer for {intent.time_qualifier}. "
            "Ask without a date and I'll give the figure I have."
        )
    if countries and fields:
        # A named place plus a supported fact always goes to the API, even if the LLM
        # thinks the place is not a country ("Atlantis"): the data decides, not the model.
        return None
    if unsupported and (countries or not any(map(_mentions_supported_field, unsupported))):
        # Before the no-country check: for "National anthem of Japan" the LLM may drop
        # the country but still name the unsupported fact. But "population of mars" is a
        # supported fact about a place that is not a country: that is off-topic.
        return unsupported_msg(unsupported)
    if not countries:
        return OFF_TOPIC_MSG
    if not intent.is_country_question:
        return unsupported_msg([])
    return None  # a country with no specific fact: answer with the default fields


class AgentNodes:
    def __init__(self, llm: LLMService, countries: CountriesClient, data_as_of: str = "2020-2021"):
        self._llm = llm
        self._countries = countries
        self._data_as_of = data_as_of

    # Step 1: intent / field identification
    async def extract_intent(self, state: AgentState) -> AgentState:
        try:
            context = state.get("context")
            intent = await self._llm.extract_intent(state["question"], context)
        except Exception:
            logger.exception("intent extraction failed")
            return {
                "intent": Intent(is_country_question=False),
                "status": "error",
                "answer": "I could not understand the question right now. Please try again.",
            }

        countries = _dedupe(intent.countries)
        context_countries = list(context.countries) if context else []
        if intent.is_followup:
            grounded = _grounded_countries(countries, state["question"], context_countries)
            if guessed := [c for c in countries if c not in grounded]:
                log(logger, "followup_guess_dropped", guessed=guessed)
            countries = grounded
            if not countries and not context_countries:
                # "And its capital?" as the first question: there is no country to refer to.
                # Ask, never guess. Fixed text from code, like every other clarification.
                log(logger, "intent", countries=[], clarify=True, reason="followup_without_context")
                return {"intent": intent.model_copy(update={"countries": []}), "notes": [],
                        "fields": [], "skip": [], "clarification": FOLLOWUP_NO_CONTEXT_MSG}
        if not countries and intent.fields and context and context.countries:
            # Safety net for follow-ups: "And its population?" names a fact but no country.
            countries = _dedupe(context.countries)
        kept, dropped = countries[:MAX_COUNTRIES], countries[MAX_COUNTRIES:]
        intent = intent.model_copy(update={"countries": kept})
        fields = list(dict.fromkeys(intent.fields))
        unsupported = _dedupe(intent.unsupported)
        if intent.is_followup and not fields and not unsupported and context and context.fields:
            # "What about Spain?" after a currency question: keep the previous fact.
            # The LLM only flags the follow-up; code reuses the validated field ids.
            fields = list(context.fields)

        update: AgentState = {"intent": intent, "notes": [], "fields": [], "skip": []}
        clarification = classify(intent, kept, fields, unsupported, self._data_as_of)
        if clarification:
            update["clarification"] = clarification
        else:
            update["notes"] = self._intent_notes(dropped, unsupported)
            update["fields"] = fields or list(DEFAULT_FIELDS)
            update["skip"] = dropped + unsupported

        log(logger, "intent", countries=kept, dropped=dropped, fields=update["fields"],
            unsupported=unsupported, time_qualifier=intent.time_qualifier,
            is_country_question=intent.is_country_question, clarify=bool(clarification))
        return update

    @staticmethod
    def _intent_notes(dropped: list[str], unsupported: list[str]) -> list[str]:
        notes = []
        if dropped:
            notes.append(f"I answer at most {MAX_COUNTRIES} countries per question, "
                         f"so I skipped: {', '.join(dropped)}.")
        if unsupported:
            notes.append(f"I don't have data on {', '.join(unsupported)}.")
        return notes

    def route_after_intent(self, state: AgentState) -> str:
        if state.get("status") == "error":
            return "end"
        if state.get("clarification"):
            return "clarify"
        return "fetch_country"

    # Step 2: tool invocation
    async def fetch_country(self, state: AgentState) -> AgentState:
        intent, fields = state["intent"], state["fields"]
        results = await asyncio.gather(
            *(self._countries.get_country(c) for c in intent.countries),
            return_exceptions=True,
        )
        facts: dict[str, dict[str, Any]] = {}
        unavailable: dict[str, list[str]] = {}
        notes = list(state.get("notes", []))
        skip = list(state.get("skip", []))
        upstream_failed = False
        for asked, res in zip(intent.countries, results, strict=True):
            if isinstance(res, BaseException):
                skip.append(asked)
                notes.append(self._failure_note(asked, res))
                upstream_failed |= not isinstance(res, (CountryNotFound, AmbiguousCountry))
                continue
            name = (res.get("name") or {}).get("common", asked)
            if res.get("_alternatives"):
                notes.append(
                    f"More than one country matches '{asked}': this answer is for the one "
                    f"named exactly '{name}'. If you meant {' or '.join(res['_alternatives'])}, "
                    "ask with that name."
                )
            found, missing = extract_fields(res, fields)
            facts[name] = found
            if missing:
                unavailable[name] = missing
        log(logger, "fetched", found=list(facts), notes=len(notes))
        return {"facts": facts, "unavailable": unavailable, "notes": notes, "skip": skip,
                "upstream_failed": upstream_failed}

    @staticmethod
    def _failure_note(asked: str, exc: BaseException) -> str:
        if isinstance(exc, CountryNotFound):
            return f"No country named '{asked}' was found."
        if isinstance(exc, AmbiguousCountry):
            return (f"'{asked}' matches several countries ({', '.join(exc.candidates)}). "
                    "Ask again with the full name.")
        if isinstance(exc, UpstreamError):
            return f"The country data service did not answer for '{asked}'."
        logger.error("unexpected fetch error", exc_info=exc)
        return f"Could not get data for '{asked}'."

    def route_after_fetch(self, state: AgentState) -> str:
        return "synthesize" if state.get("facts") else "no_data"

    # Step 3: answer synthesis
    async def synthesize(self, state: AgentState) -> AgentState:
        facts, unavailable = state["facts"], state.get("unavailable", {})
        notes = state.get("notes", [])
        status = "partial" if (notes or unavailable) else "ok"
        # "skip" lists what code reports in notes (skipped/unknown countries, unsupported
        # facts) so the LLM does not repeat or contradict it.
        payload = {"data": facts, "unavailable": unavailable, "skip": state.get("skip", [])}
        try:
            # The restated question leaves out unsupported facts, so the LLM has nothing to
            # comment on beyond FACTS. The raw question is the fallback.
            question = state["intent"].answerable_question or state["question"]
            answer = await self._llm.synthesize(question, payload)
            if not answer:
                raise ValueError("empty answer")
            # Notes (skipped, not found, unsupported, near-miss names) are added by code,
            # word for word: the LLM once rewrote "skipped" as "not available".
            answer = " ".join([answer, *self._caveats(facts), *notes])
        except Exception:
            logger.exception("synthesis failed, using template")
            answer = " ".join([self._template(facts, unavailable, notes), *self._caveats(facts)])
        return {"answer": answer, "status": status}

    def _caveats(self, facts: dict[str, dict[str, Any]]) -> list[str]:
        """Data-age caveat, added by code so it never depends on the LLM's wording."""
        if any("population" in values for values in facts.values()):
            return [f"(Population figures are from around {self._data_as_of}.)"]
        return []

    @staticmethod
    def _template(facts: dict[str, dict[str, Any]], unavailable: dict[str, list[str]],
                  notes: list[str]) -> str:
        """Fallback when the LLM fails. Still grounded in API data."""
        parts = []
        for country, values in facts.items():
            items = "; ".join(f"{k}: {v}" for k, v in values.items())
            parts.append(f"{country} - {items}" if items else f"{country} - no data")
        for country, fields in unavailable.items():
            parts.append(f"Not available for {country}: {', '.join(fields)}")
        parts.extend(notes)
        return ". ".join(parts)

    # Terminal nodes
    async def clarify(self, state: AgentState) -> AgentState:
        return {"answer": state.get("clarification") or OFF_TOPIC_MSG, "status": "clarify"}

    async def no_data(self, state: AgentState) -> AgentState:
        notes = state.get("notes", [])
        if state.get("upstream_failed"):
            msg = "The country data service is not available right now. Please try again soon."
            return {"answer": msg, "status": "error"}
        msg = " ".join(notes) or "I could not find that country."
        return {"answer": msg, "status": "not_found"}
