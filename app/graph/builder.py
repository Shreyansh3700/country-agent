"""Wires the LangGraph state graph.

extract_intent -> (clarify | fetch_country) ; fetch_country -> (synthesize | no_data)
"""
from langgraph.graph import END, StateGraph

from app.graph.nodes import AgentNodes
from app.graph.state import AgentState
from app.llm import LLMService
from app.tools.countries_client import CountriesClient


def build_graph(llm: LLMService, countries: CountriesClient, data_as_of: str = "2020-2021"):
    nodes = AgentNodes(llm, countries, data_as_of)
    g = StateGraph(AgentState)
    g.add_node("extract_intent", nodes.extract_intent)
    g.add_node("fetch_country", nodes.fetch_country)
    g.add_node("synthesize", nodes.synthesize)
    g.add_node("clarify", nodes.clarify)
    g.add_node("no_data", nodes.no_data)

    g.set_entry_point("extract_intent")
    g.add_conditional_edges(
        "extract_intent",
        nodes.route_after_intent,
        {"clarify": "clarify", "fetch_country": "fetch_country", "end": END},
    )
    g.add_conditional_edges(
        "fetch_country",
        nodes.route_after_fetch,
        {"synthesize": "synthesize", "no_data": "no_data"},
    )
    for terminal in ("synthesize", "clarify", "no_data"):
        g.add_edge(terminal, END)
    return g.compile()
