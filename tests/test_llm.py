"""OpenAILLM with a stubbed chat model: covers prompt assembly and the concurrency cap."""
import asyncio

import pytest

from app.config import Settings
from app.llm import OpenAILLM
from app.schemas import Intent


class StubMsg:
    def __init__(self, content):
        self.content = content


class StubChat:
    def __init__(self, intent_result=None):
        self.calls, self.active, self.peak = [], 0, 0
        self.intent_result = intent_result if intent_result is not None else Intent(is_country_question=True)

    def with_structured_output(self, _schema):
        outer = self

        class Structured:
            async def ainvoke(self, messages):
                outer.calls.append(("intent", messages))
                return outer.intent_result
        return Structured()

    async def ainvoke(self, messages):
        self.active += 1
        self.peak = max(self.peak, self.active)
        await asyncio.sleep(0.01)
        self.active -= 1
        self.calls.append(("synth", messages))
        return StubMsg("  Berlin.  ")


def llm(chat, **kw):
    return OpenAILLM(Settings(openai_api_key="x", **kw), chat=chat)


async def test_intent_prompt_lists_allowed_fields():
    chat = StubChat()
    await llm(chat).extract_intent("capital of Germany")
    system = chat.calls[0][1][0].content
    assert "Allowed fields: population, capital" in system


async def test_intent_rejects_non_intent_output():
    with pytest.raises(TypeError):
        await llm(StubChat(intent_result={"raw": 1})).extract_intent("x")


async def test_synthesis_payload_and_strip():
    chat = StubChat()
    out = await llm(chat, data_as_of="2020").synthesize("q", {"data": {"Germany": {"capital": ["Berlin"]}}})
    assert out == "Berlin."
    human = chat.calls[0][1][1].content
    assert "ANSWER_FOR: ['Germany']" in human and '"capital": ["Berlin"]' in human


async def test_concurrency_cap():
    chat = StubChat()
    service = llm(chat, llm_max_concurrency=3)
    await asyncio.gather(*(service.synthesize("q", {"data": {}}) for _ in range(12)))
    assert chat.peak == 3


async def test_context_is_sent_as_labelled_data():
    from app.schemas import AskContext

    chat = StubChat()
    await llm(chat).extract_intent("And its capital?", AskContext(countries=["Japan"], fields=["currencies"]))
    human = chat.calls[0][1][1].content
    assert human.startswith("QUESTION: And its capital?\n")
    assert 'CONTEXT_COUNTRIES: ["Japan"]' in human and 'CONTEXT_FIELDS: ["currencies"]' in human


async def test_no_context_sends_bare_question():
    chat = StubChat()
    await llm(chat).extract_intent("capital of Japan")
    assert chat.calls[0][1][1].content == "capital of Japan"
