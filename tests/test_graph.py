import respx

from app.graph.builder import build_graph
from app.graph.nodes import OFF_TOPIC_MSG
from app.schemas import Intent
from app.tools.countries_client import CountriesClient
from tests.conftest import BASE, GERMANY_RAW, JAPAN_RAW, FakeLLM


def graph(http_client, intent, **llm_kw):
    client = CountriesClient(base_url=BASE, http=http_client, max_retries=2)
    return build_graph(FakeLLM(intent, **llm_kw), client)


@respx.mock
async def test_happy_path(http_client):
    respx.get(f"{BASE}/name/germany").respond(200, json=[GERMANY_RAW])
    g = graph(http_client, Intent(is_country_question=True, countries=["Germany"], fields=["population"]))
    s = await g.ainvoke({"question": "population of Germany"})
    assert s["status"] == "ok"
    assert s["facts"] == {"Germany": {"population": 83240525}}
    assert "83240525" in s["answer"]


@respx.mock
async def test_partial_data(http_client):
    respx.get(f"{BASE}/name/japan").respond(200, json=[JAPAN_RAW])
    g = graph(http_client, Intent(is_country_question=True, countries=["Japan"],
                                  fields=["capital", "languages"]))
    s = await g.ainvoke({"question": "capital and languages of Japan"})
    assert s["status"] == "partial"
    assert s["unavailable"] == {"Japan": ["languages"]}


@respx.mock
async def test_population_answer_gets_date_caveat_from_code(http_client):
    respx.get(f"{BASE}/name/germany").respond(200, json=[GERMANY_RAW])
    g = graph(http_client, Intent(is_country_question=True, countries=["Germany"], fields=["population"]))
    s = await g.ainvoke({"question": "population of Germany"})
    assert "(Population figures are from around 2020-2021.)" in s["answer"]


@respx.mock
async def test_one_of_two_countries_missing(http_client):
    respx.get(f"{BASE}/name/germany").respond(200, json=[GERMANY_RAW])
    respx.get(f"{BASE}/name/atlantis").respond(404)
    g = graph(http_client, Intent(is_country_question=True, countries=["Germany", "Atlantis"],
                                  fields=["capital"]))
    s = await g.ainvoke({"question": "x"})
    assert s["status"] == "partial"
    assert "Atlantis" in s["answer"]


@respx.mock
async def test_unknown_country(http_client):
    respx.get(f"{BASE}/name/atlantis").respond(404)
    g = graph(http_client, Intent(is_country_question=True, countries=["Atlantis"], fields=["population"]))
    s = await g.ainvoke({"question": "population of Atlantis"})
    assert s["status"] == "not_found"
    assert "Atlantis" in s["answer"]


async def test_off_topic_never_calls_api(http_client):
    # No respx mock: any HTTP call would fail the test.
    # The LLM's own clarification text is ignored: users only see fixed text from code.
    g = graph(http_client, Intent(is_country_question=False, clarification="Paris is lovely."))
    s = await g.ainvoke({"question": "weather in Paris"})
    assert s["status"] == "clarify"
    assert s["answer"] == OFF_TOPIC_MSG


@respx.mock
async def test_api_down_gives_error_status(http_client):
    respx.get(f"{BASE}/name/germany").respond(500)
    g = graph(http_client, Intent(is_country_question=True, countries=["Germany"], fields=["capital"]))
    s = await g.ainvoke({"question": "x"})
    assert s["status"] == "error"


@respx.mock
async def test_llm_synthesis_failure_falls_back_to_template(http_client):
    respx.get(f"{BASE}/name/germany").respond(200, json=[GERMANY_RAW])
    g = graph(http_client, Intent(is_country_question=True, countries=["Germany"], fields=["capital"]),
              fail_synthesis=True)
    s = await g.ainvoke({"question": "capital of Germany"})
    assert "Berlin" in s["answer"]


@respx.mock
async def test_no_fields_uses_defaults(http_client):
    respx.get(f"{BASE}/name/germany").respond(200, json=[GERMANY_RAW])
    g = graph(http_client, Intent(is_country_question=True, countries=["Germany"], fields=[]))
    s = await g.ainvoke({"question": "tell me about Germany"})
    assert "capital" in s["fields"] and "population" in s["fields"]




async def test_time_qualifier_refuses_without_api_call(http_client):
    # No respx mock: an HTTP call would fail. Answering "1950" with today's figure is a grounding bug.
    intent = Intent(is_country_question=True, countries=["Germany"], fields=["population"],
                    time_qualifier="1950")
    s = await graph(http_client, intent).ainvoke({"question": "Population of Germany in 1950?"})
    assert s["status"] == "clarify"
    assert "1950" in s["answer"] and "snapshot" in s["answer"]


@respx.mock
async def test_too_many_countries_are_named_not_called_unavailable(http_client):
    names = ["A1", "A2", "A3", "A4", "A5", "Estonia", "Latvia"]
    for n in names[:5]:
        respx.get(f"{BASE}/name/{n.lower()}").respond(200, json=[{**GERMANY_RAW, "name": n}])
    intent = Intent(is_country_question=True, countries=names, fields=["capital"])
    s = await graph(http_client, intent).ainvoke({"question": "x"})
    assert s["status"] == "partial"
    assert any("at most 5" in n and "Estonia, Latvia" in n for n in s["notes"])
    assert "Estonia" not in s["facts"]


async def test_only_unsupported_fact_gets_specific_clarify(http_client):
    intent = Intent(is_country_question=True, countries=["France"], unsupported=["president"])
    s = await graph(http_client, intent).ainvoke({"question": "Who is the president of France?"})
    assert s["status"] == "clarify"
    assert "president" in s["answer"] and "population" in s["answer"]
    assert s["fields"] == []


@respx.mock
async def test_mixed_supported_and_unsupported_adds_note(http_client):
    respx.get(f"{BASE}/name/germany").respond(200, json=[GERMANY_RAW])
    intent = Intent(is_country_question=True, countries=["Germany"], fields=["capital"],
                    unsupported=["gdp"])
    s = await graph(http_client, intent).ainvoke({"question": "capital and GDP of Germany"})
    assert s["status"] == "partial"
    assert any("gdp" in n for n in s["notes"])


@respx.mock
async def test_near_miss_alternative_is_mentioned(http_client):
    congo = {"name": "Congo", "alpha2Code": "CG", "alpha3Code": "COG", "capital": "Brazzaville"}
    drc = {"name": "Congo (Democratic Republic of the)", "alpha2Code": "CD", "alpha3Code": "COD"}
    respx.get(f"{BASE}/name/congo").respond(200, json=[congo, drc])
    intent = Intent(is_country_question=True, countries=["Congo"], fields=["capital"])
    s = await graph(http_client, intent).ainvoke({"question": "capital of Congo"})
    assert s["facts"] == {"Congo": {"capital": ["Brazzaville"]}}
    assert any("Democratic Republic" in n for n in s["notes"])


async def test_unsupported_fact_wins_even_if_llm_says_off_topic(http_client):
    intent = Intent(is_country_question=False, countries=["France"], unsupported=["president"])
    s = await graph(http_client, intent).ainvoke({"question": "Who is the president of France?"})
    assert s["status"] == "clarify" and "president" in s["answer"]


@respx.mock
async def test_notes_are_appended_verbatim(http_client):
    respx.get(f"{BASE}/name/germany").respond(200, json=[GERMANY_RAW])
    respx.get(f"{BASE}/name/wakanda").respond(404)
    intent = Intent(is_country_question=True, countries=["Germany", "Wakanda"], fields=["capital"])
    s = await graph(http_client, intent).ainvoke({"question": "x"})
    assert s["answer"].endswith("No country named 'Wakanda' was found.")


@respx.mock
async def test_skip_list_reaches_synthesizer(http_client):
    respx.get(f"{BASE}/name/germany").respond(200, json=[GERMANY_RAW])
    respx.get(f"{BASE}/name/wakanda").respond(404)
    seen = {}

    class Spy(FakeLLM):
        async def synthesize(self, question, facts):
            seen.update(facts)
            return "ok"

    intent = Intent(is_country_question=True, countries=["Germany", "Wakanda"], fields=["capital"],
                    unsupported=["gdp"])
    client = CountriesClient(base_url=BASE, http=http_client, max_retries=1)
    await build_graph(Spy(intent), client).ainvoke({"question": "x"})
    assert seen["skip"] == ["gdp", "Wakanda"]


@respx.mock
async def test_synthesizer_sees_border_names_not_codes(http_client):
    respx.get(f"{BASE}/name/germany").respond(200, json=[GERMANY_RAW])
    respx.get(f"{BASE}/countries").respond(
        200, json=[{"name": "Austria", "alpha3Code": "AUT"}, {"name": "Belgium", "alpha3Code": "BEL"}])
    seen = {}

    class Spy(FakeLLM):
        async def synthesize(self, question, facts):
            seen.update(facts)
            return "ok"

    intent = Intent(is_country_question=True, countries=["Germany"], fields=["borders"])
    client = CountriesClient(base_url=BASE, http=http_client, max_retries=1)
    await build_graph(Spy(intent), client).ainvoke({"question": "Which countries border Germany?"})
    assert seen["data"]["Germany"]["borders"] == ["Austria", "Belgium"]



@respx.mock
async def test_named_place_with_fact_goes_to_api_even_if_llm_says_not_a_country(http_client):
    respx.get(f"{BASE}/name/atlantis").respond(404)
    intent = Intent(is_country_question=False, countries=["Atlantis"], fields=["population"])
    s = await graph(http_client, intent).ainvoke({"question": "Population of Atlantis"})
    assert s["status"] == "not_found"


async def test_country_with_unknown_fact_and_no_unsupported_list(http_client):
    # "National anthem of Japan": the LLM gave no field and no unsupported entry.
    intent = Intent(is_country_question=False, countries=["Japan"])
    s = await graph(http_client, intent).ainvoke({"question": "National anthem of Japan"})
    assert s["status"] == "clarify" and s["answer"].startswith("I don't have data on that.")


async def test_unsupported_wins_when_llm_drops_the_country(http_client):
    intent = Intent(is_country_question=False, countries=[], unsupported=["national anthem"])
    s = await graph(http_client, intent).ainvoke({"question": "National anthem of Japan"})
    assert s["answer"].startswith("I don't have data on national anthem.")


async def test_supported_fact_about_a_non_country_is_off_topic(http_client):
    intent = Intent(is_country_question=False, countries=[], unsupported=["population of mars"])
    s = await graph(http_client, intent).ainvoke({"question": "Population of Mars"})
    assert s["answer"] == OFF_TOPIC_MSG


# ---- Follow-ups (context from the previous answer) -----------------------

@respx.mock
async def test_followup_uses_context_countries_when_llm_names_none(http_client):
    from app.schemas import AskContext

    respx.get(f"{BASE}/name/germany").respond(200, json=[GERMANY_RAW])
    respx.get(f"{BASE}/countries").respond(200, json=[])
    llm = FakeLLM(Intent(is_country_question=True, countries=[], fields=["population"]))
    client = CountriesClient(base_url=BASE, http=http_client, max_retries=1)
    ctx = AskContext(countries=["Germany"], fields=["capital"])
    s = await build_graph(llm, client).ainvoke({"question": "And its population?", "context": ctx})
    assert llm.last_context == ctx
    assert s["facts"] == {"Germany": {"population": 83240525}}


async def test_context_does_not_rescue_off_topic(http_client):
    from app.schemas import AskContext

    ctx = AskContext(countries=["Germany"])
    s = await graph(http_client, Intent(is_country_question=False)).ainvoke(
        {"question": "asdfgh", "context": ctx})
    assert s["status"] == "clarify"


@respx.mock
async def test_followup_flag_reuses_context_fields(http_client):
    from app.schemas import AskContext

    respx.get(f"{BASE}/name/germany").respond(200, json=[GERMANY_RAW])
    respx.get(f"{BASE}/countries").respond(200, json=[])
    intent = Intent(is_country_question=True, countries=["Germany"], is_followup=True)
    ctx = AskContext(countries=["Japan"], fields=["currencies"])
    s = await graph(http_client, intent).ainvoke({"question": "What about Germany?", "context": ctx})
    assert s["fields"] == ["currencies"]


@respx.mock
async def test_not_a_followup_gets_default_overview(http_client):
    from app.schemas import AskContext

    respx.get(f"{BASE}/name/germany").respond(200, json=[GERMANY_RAW])
    respx.get(f"{BASE}/countries").respond(200, json=[])
    intent = Intent(is_country_question=True, countries=["Germany"], is_followup=False)
    ctx = AskContext(countries=["Japan"], fields=["currencies"])
    s = await graph(http_client, intent).ainvoke({"question": "Tell me about Germany", "context": ctx})
    assert "capital" in s["fields"] and "population" in s["fields"]


# ---- Follow-ups must not guess a country ----------------------------------
# Live gpt-4o-mini answers "And its capital?" with no context as United States + is_followup.

def _guess(field):
    return Intent(is_country_question=True, countries=["United States"], fields=[field], is_followup=True)


async def test_followup_without_context_asks_instead_of_guessing(http_client):
    from app.graph.nodes import FOLLOWUP_NO_CONTEXT_MSG

    for q, field in [("And its capital?", "capital"), ("And its population?", "population"),
                     ("And the language?", "languages"), ("And its currency?", "currencies")]:
        s = await graph(http_client, _guess(field)).ainvoke({"question": q})
        assert s["status"] == "clarify", q
        assert s["answer"] == FOLLOWUP_NO_CONTEXT_MSG, q
        assert not s.get("facts"), q  # no API call, no data


@respx.mock
async def test_followup_with_context_answers_for_context_not_guess(http_client):
    from app.schemas import AskContext

    respx.get(f"{BASE}/name/japan").respond(200, json=[JAPAN_RAW])
    respx.get(f"{BASE}/countries").respond(200, json=[])
    ctx = AskContext(countries=["Japan"], fields=["currencies"])
    s = await graph(http_client, _guess("capital")).ainvoke({"question": "And its capital?", "context": ctx})
    assert s["status"] == "ok"
    assert list(s["facts"]) == ["Japan"]


@respx.mock
async def test_followup_that_names_a_country_keeps_it(http_client):
    respx.get(f"{BASE}/name/germany").respond(200, json=[GERMANY_RAW])
    respx.get(f"{BASE}/countries").respond(200, json=[])
    intent = Intent(is_country_question=True, countries=["Germany"], fields=["capital"], is_followup=True)
    s = await graph(http_client, intent).ainvoke({"question": "What about Germany?"})
    assert list(s["facts"]) == ["Germany"]


def test_named_in_matches_names_and_aliases_only():
    from app.graph.nodes import _named_in

    assert _named_in("Spain", "What about Spain?")
    assert _named_in("United States", "and the USA?")
    assert _named_in("United Kingdom", "What about the UK?")
    assert not _named_in("United States", "And its capital?")
    assert not _named_in("United States", "tell us about its currency")  # 'us' is a word, not a hint
    assert _named_in("United States", "And the US?")
    assert not _named_in("Oman", "And the Romans?")  # whole words only
