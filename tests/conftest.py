import httpx
import pytest

from app.schemas import Intent
from app.tools.countries_client import normalize

BASE = "https://countries.dev"

# Raw records in the provider's shape (what the HTTP API returns).
GERMANY_RAW = {
    "name": "Germany", "alpha2Code": "DE", "alpha3Code": "DEU", "cioc": "GER",
    "population": 83240525, "area": 357114, "capital": "Berlin", "region": "Europe",
    "subregion": "Central Europe", "borders": ["AUT", "BEL"], "timezones": ["UTC+01:00"],
    "currencies": [{"code": "EUR", "name": "Euro", "symbol": "€"}],
    "languages": [{"name": "German", "iso639_2": "deu"}], "callingCodes": ["49"],
    "flag": "🇩🇪", "flags": {"svg": "https://flagcdn.com/de.svg"},
}
# An island nation with no borders and no language data: used for partial-data tests.
JAPAN_RAW = {
    "name": "Japan", "alpha2Code": "JP", "alpha3Code": "JPN",
    "population": 125836021, "capital": "Tokyo", "region": "Asia",
    "currencies": [{"code": "JPY", "name": "Japanese yen", "symbol": "¥"}],
}
# Same data in the internal (normalized) shape, for field tests.
GERMANY = normalize(GERMANY_RAW)
JAPAN = normalize(JAPAN_RAW)

class FakeLLM:
    """Stands in for OpenAI. Returns a preset Intent and a simple synthesized answer."""

    def __init__(self, intent: Intent, fail_synthesis: bool = False):
        self.intent = intent
        self.fail_synthesis = fail_synthesis

    async def extract_intent(self, question: str, context=None) -> Intent:
        self.last_context = context
        return self.intent

    async def synthesize(self, question, facts):
        if self.fail_synthesis:
            raise RuntimeError("llm down")
        return f"ANSWER {facts['data']}"


@pytest.fixture
def http_client():
    return httpx.AsyncClient(timeout=2)

