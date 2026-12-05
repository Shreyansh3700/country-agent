from typing import Any, TypedDict

from app.schemas import AskContext, Intent


class AgentState(TypedDict, total=False):
    question: str
    context: AskContext | None        # previous turn's countries/fields (validated, data only)
    intent: Intent
    fields: list[str]                 # fields actually used (after defaults)
    facts: dict[str, dict[str, Any]]  # country -> {field: value}, grounded in API data
    unavailable: dict[str, list[str]] # country -> fields with no data
    notes: list[str]                  # problems to tell the user (not found, ambiguous, ...)
    skip: list[str]                   # topics covered by notes; the LLM must not mention them
    upstream_failed: bool
    clarification: str                # set by the intent step to stop early
    answer: str
    status: str
