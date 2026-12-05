"""LLM layer. The graph depends on the LLMService protocol, so tests can use a fake."""
import asyncio
import json
from typing import Any, Protocol

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from app.config import Settings
from app.prompts import INTENT_SYSTEM, SYNTH_SYSTEM
from app.schemas import AskContext, Intent
from app.tools.fields import FIELD_NAMES


class LLMService(Protocol):
    async def extract_intent(self, question: str, context: AskContext | None = None) -> Intent: ...

    async def synthesize(self, question: str, facts: dict[str, Any]) -> str: ...


class OpenAILLM:
    def __init__(self, settings: Settings, chat: Any | None = None):
        # `chat` lets tests pass a stub; production builds the real client.
        self._chat = chat or ChatOpenAI(
            model=settings.openai_model,
            api_key=SecretStr(settings.openai_api_key),
            temperature=0,
            timeout=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
        )
        self._intent_chat = self._chat.with_structured_output(Intent)
        self._intent_system = f"{INTENT_SYSTEM}\nAllowed fields: {', '.join(FIELD_NAMES)}"
        self._synth_system = SYNTH_SYSTEM.format(data_as_of=settings.data_as_of)
        # Caps in-flight OpenAI calls so a burst queues here instead of hitting provider 429s.
        self._slots = asyncio.Semaphore(settings.llm_max_concurrency)

    async def extract_intent(self, question: str, context: AskContext | None = None) -> Intent:
        content = question
        if context and (context.countries or context.fields):
            # Structured, validated data only (names and field ids), labelled as data.
            content = (
                f"QUESTION: {question}\n"
                f"CONTEXT_COUNTRIES: {json.dumps(context.countries, ensure_ascii=False)}\n"
                f"CONTEXT_FIELDS: {json.dumps(context.fields)}"
            )
        async with self._slots:
            result = await self._intent_chat.ainvoke(
                [SystemMessage(content=self._intent_system), HumanMessage(content=content)]
            )
        if not isinstance(result, Intent):
            raise TypeError(f"structured output returned {type(result).__name__}")
        return result

    async def synthesize(self, question: str, facts: dict[str, Any]) -> str:
        answer_for = list((facts.get("data") or {}).keys())
        payload = (
            f"QUESTION: {question}\nANSWER_FOR: {answer_for}\n"
            f"FACTS: {json.dumps(facts, ensure_ascii=False)}"
        )
        async with self._slots:
            msg = await self._chat.ainvoke(
                [SystemMessage(content=self._synth_system), HumanMessage(content=payload)]
            )
        return str(msg.content).strip()
