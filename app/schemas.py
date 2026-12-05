"""Pydantic models shared by the API, the graph and the LLM layer."""
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, StringConstraints

from app.tools.fields import FIELD_NAMES

FieldName = Literal[FIELD_NAMES]  # type: ignore[valid-type]


# A country name from a previous answer: plain text, short, no markup or control characters.
ContextCountry = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=60, pattern=r"^[\w .,'()-]+$")
]


class AskContext(BaseModel):
    """What the previous answer was about, so "And its population?" can work.

    Only names and field ids from the LAST answered turn, never free text or history:
    free text would be a prompt-injection path and a cost path. The countries are looked
    up in the provider again, so they never become facts by themselves.
    """

    countries: list[ContextCountry] = Field(default_factory=list, max_length=5)
    fields: list[FieldName] = Field(default_factory=list, max_length=len(FIELD_NAMES))


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    context: AskContext | None = None


class Intent(BaseModel):
    """What the user wants. Produced by the LLM in the intent step."""

    is_country_question: bool = Field(
        description="True only if the question asks for facts about one or more countries."
    )
    countries: list[str] = Field(
        default_factory=list,
        description="Country names in common English form, e.g. 'United States' for 'USA'.",
    )
    fields: list[FieldName] = Field(
        default_factory=list,
        description="Requested facts. Empty if the user names a country but no specific fact.",
    )
    is_followup: bool = Field(
        default=False,
        description="True only for a short follow-up that changes just the country and keeps "
        "the previous fact, e.g. 'What about Spain?', 'And Italy?', 'Same for France'. "
        "False for 'Tell me about Spain' or any question that names its own fact.",
    )
    unsupported: list[str] = Field(
        default_factory=list,
        description="Facts the user asks for that are NOT in the allowed fields, "
        "e.g. 'president', 'GDP', 'weather'. Short lowercase phrases.",
    )
    time_qualifier: str | None = Field(
        default=None,
        description="Set if the user asks about a specific past or future time instead of now, "
        "e.g. '1950', 'in the 1990s', 'in 2050', 'historically'. Otherwise null.",
    )
    answerable_question: str | None = Field(
        default=None,
        description="The question restated to ask only for the allowed fields of the listed countries. "
        "Drop unsupported facts. Keep comparisons. "
        "E.g. 'Capital and GDP of Germany' -> 'What is the capital of Germany?'",
    )
    clarification: str | None = Field(
        default=None,
        description="A short question to the user if the request is unclear or off-topic.",
    )


class AskResponse(BaseModel):
    answer: str
    status: Literal["ok", "partial", "clarify", "not_found", "error"]
    countries: list[str] = Field(default_factory=list)
    fields: list[str] = Field(default_factory=list)
    data: dict[str, Any] = Field(default_factory=dict)
    request_id: str = "-"
