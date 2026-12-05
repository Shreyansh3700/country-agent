import httpx
import pytest
import respx

from app.tools.countries_client import (
    CURRENT_NAMES,
    AmbiguousCountry,
    CountriesClient,
    CountryNotFound,
    UpstreamError,
)
from tests.conftest import BASE, GERMANY_RAW


def make(http_client, **kw):
    return CountriesClient(base_url=BASE, http=http_client, max_retries=3, **kw)


@respx.mock
async def test_found_and_normalized(http_client):
    respx.get(f"{BASE}/name/germany").respond(200, json=[GERMANY_RAW])
    rec = await make(http_client).get_country("Germany")
    assert rec["capital"] == ["Berlin"]
    assert rec["currencies"]["EUR"]["name"] == "Euro"


@respx.mock
async def test_not_found(http_client):
    respx.get(f"{BASE}/name/atlantis").respond(404, text="Country not found")
    with pytest.raises(CountryNotFound):
        await make(http_client).get_country("Atlantis")


@respx.mock
async def test_alias_uses_alpha_endpoint(http_client):
    usa = {**GERMANY_RAW, "name": "United States of America", "alpha3Code": "USA"}
    route = respx.get(f"{BASE}/alpha/usa").respond(200, json=usa)  # single object, not a list
    rec = await make(http_client).get_country("United States")
    assert rec["name"]["common"] == "United States of America"
    assert route.called


@respx.mock
async def test_retries_then_succeeds(http_client):
    route = respx.get(f"{BASE}/name/germany").mock(
        side_effect=[httpx.Response(503), httpx.Response(200, json=[GERMANY_RAW])]
    )
    rec = await make(http_client).get_country("Germany")
    assert rec["name"]["common"] == "Germany"
    assert route.call_count == 2


@respx.mock
async def test_upstream_error_after_retries(http_client):
    respx.get(f"{BASE}/name/germany").respond(500)
    with pytest.raises(UpstreamError):
        await make(http_client).get_country("Germany")


@respx.mock
async def test_timeout_is_upstream_error(http_client):
    respx.get(f"{BASE}/name/germany").mock(side_effect=httpx.ConnectTimeout("slow"))
    with pytest.raises(UpstreamError):
        await make(http_client).get_country("Germany")


@respx.mock
async def test_bad_json_is_upstream_error(http_client):
    respx.get(f"{BASE}/name/germany").respond(200, text="<html>oops</html>")
    with pytest.raises(UpstreamError):
        await make(http_client).get_country("Germany")


@respx.mock
async def test_exact_match_wins_among_partial_results(http_client):
    other = {"name": "British Indian Ocean Territory", "alpha2Code": "IO", "alpha3Code": "IOT"}
    india = {"name": "India", "alpha2Code": "IN", "alpha3Code": "IND", "population": 1}
    respx.get(f"{BASE}/name/india").respond(200, json=[other, india])
    rec = await make(http_client).get_country("India")
    assert rec["name"]["common"] == "India"


@respx.mock
async def test_ambiguous_partial_match(http_client):
    a = {"name": "Guinea-Bissau", "alpha2Code": "GW", "alpha3Code": "GNB"}
    b = {"name": "Equatorial Guinea", "alpha2Code": "GQ", "alpha3Code": "GNQ"}
    respx.get(f"{BASE}/name/guinea").respond(200, json=[a, b])
    with pytest.raises(AmbiguousCountry) as e:
        await make(http_client).get_country("Guinea")
    assert "Equatorial Guinea" in e.value.candidates


@respx.mock
async def test_cache_avoids_second_call(http_client):
    route = respx.get(f"{BASE}/name/germany").respond(200, json=[GERMANY_RAW])
    c = make(http_client)
    await c.get_country("Germany")
    await c.get_country("germany")
    assert route.call_count == 1


@respx.mock
async def test_error_body_is_not_a_country(http_client):
    # What the retired restcountries v3.1 endpoint returns with HTTP 200.
    body = {"success": False, "data": None, "errors": [{"code": "countries.version_deprecated"}]}
    respx.get(f"{BASE}/name/germany").respond(200, json=body)
    with pytest.raises(UpstreamError):
        await make(http_client).get_country("Germany")


@respx.mock
async def test_long_congo_name_uses_alias(http_client):
    drc = {"name": "Congo (Democratic Republic of the)", "alpha2Code": "CD", "alpha3Code": "COD"}
    respx.get(f"{BASE}/alpha/cod").respond(200, json=drc)
    rec = await make(http_client).get_country("Democratic Republic of the Congo")
    assert rec["name"]["common"].startswith("Congo (Democratic")


ALL = [
    {"name": "Austria", "alpha3Code": "AUT"},
    {"name": "Belgium", "alpha3Code": "BEL"},
    {"name": "Germany", "alpha3Code": "DEU"},
]


@respx.mock
async def test_border_codes_become_provider_names(http_client):
    respx.get(f"{BASE}/name/germany").respond(200, json=[GERMANY_RAW])
    respx.get(f"{BASE}/countries").respond(200, json=ALL)
    rec = await make(http_client).get_country("Germany")
    assert rec["borders"] == ["Austria", "Belgium"]


@respx.mock
async def test_border_codes_kept_when_name_map_fails(http_client):
    respx.get(f"{BASE}/name/germany").respond(200, json=[GERMANY_RAW])
    respx.get(f"{BASE}/countries").respond(500)
    rec = await make(http_client).get_country("Germany")
    assert rec["borders"] == ["AUT", "BEL"]


@respx.mock
async def test_name_map_loaded_once_for_parallel_fetches(http_client):
    import asyncio

    respx.get(f"{BASE}/name/germany").respond(200, json=[GERMANY_RAW])
    respx.get(f"{BASE}/name/belgium").respond(
        200, json=[{**GERMANY_RAW, "name": "Belgium", "alpha3Code": "BEL", "borders": ["DEU"]}])
    route = respx.get(f"{BASE}/countries").respond(200, json=ALL)
    c = make(http_client)
    a, b = await asyncio.gather(c.get_country("Germany"), c.get_country("Belgium"))
    assert b["borders"] == ["Germany"]
    assert route.call_count == 1


# ---- Resilience ----------------------------------------------------------

@respx.mock
async def test_single_flight_one_upstream_call_for_concurrent_requests(http_client):
    import asyncio

    route = respx.get(f"{BASE}/name/germany").respond(200, json=[GERMANY_RAW])
    respx.get(f"{BASE}/countries").respond(200, json=[])
    c = make(http_client)
    results = await asyncio.gather(*(c.get_country("Germany") for _ in range(100)))
    assert route.call_count == 1
    assert all(r["name"]["common"] == "Germany" for r in results)


@respx.mock
async def test_not_found_is_cached_briefly(http_client):
    route = respx.get(f"{BASE}/name/atlantis").respond(404)
    c = make(http_client)
    for _ in range(50):
        with pytest.raises(CountryNotFound):
            await c.get_country("Atlantis")
    assert route.call_count == 1


@respx.mock
async def test_circuit_opens_after_consecutive_failures(http_client):
    route = respx.get(url__regex=rf"{BASE}/name/.*").respond(500)
    c = CountriesClient(base_url=BASE, http=http_client, max_retries=1,
                        breaker_threshold=3, breaker_reset=30)
    for i in range(10):
        with pytest.raises(UpstreamError):
            await c.get_country(f"country{i}")
    assert route.call_count == 3  # the other 7 failed fast without a call


@respx.mock
async def test_circuit_half_opens_after_reset(http_client):
    import asyncio

    route = respx.get(url__regex=rf"{BASE}/name/.*").respond(500)
    c = CountriesClient(base_url=BASE, http=http_client, max_retries=1,
                        breaker_threshold=1, breaker_reset=0.05)
    with pytest.raises(UpstreamError):
        await c.get_country("a")
    await asyncio.sleep(0.06)
    route.respond(200, json=[GERMANY_RAW])
    respx.get(f"{BASE}/countries").respond(200, json=[])
    assert (await c.get_country("b"))["name"]["common"] == "Germany"


# ---- Names ---------------------------------------------------------------

@respx.mock
@pytest.mark.parametrize("asked, code", [
    ("Eswatini", "swz"), ("Cape Verde", "cpv"), ("Timor-Leste", "tls"),
    ("Côte d'Ivoire", "civ"), ("Türkiye", "tur"), ("North Macedonia", "mkd"),
])
async def test_renamed_countries_use_alpha_alias(http_client, asked, code):
    rec = {"name": f"X-{code}", "alpha3Code": code.upper()}
    respx.get(f"{BASE}/alpha/{code}").respond(200, json=rec)
    expected = CURRENT_NAMES.get(code.upper(), f"X-{code}")  # SWZ is shown as "Eswatini"
    assert (await make(http_client).get_country(asked))["name"]["common"] == expected


@respx.mock
@pytest.mark.parametrize("asked, others", [
    ("niger", ["Nigeria"]),
    ("dominica", ["Dominican Republic"]),
    ("guinea", ["Guinea-Bissau", "Equatorial Guinea", "Papua New Guinea"]),
])
async def test_longer_names_are_not_alternatives(http_client, asked, others):
    exact = {"name": asked.title(), "alpha3Code": "AAA"}
    rows = [exact] + [{"name": o, "alpha3Code": f"B{i}B"} for i, o in enumerate(others)]
    respx.get(f"{BASE}/name/{asked}").respond(200, json=rows)
    rec = await make(http_client).get_country(asked)
    assert "_alternatives" not in rec


@respx.mock
async def test_unsafe_name_is_not_found_without_call(http_client):
    with pytest.raises(CountryNotFound):
        await make(http_client).get_country("../../etc/passwd")


@respx.mock
async def test_outdated_provider_name_is_shown_current_and_old_name_still_matches(http_client):
    swz = {"name": "Swaziland", "alpha2Code": "SZ", "alpha3Code": "SWZ", "capital": "Mbabane"}
    respx.get(f"{BASE}/alpha/swz").respond(200, json=swz)
    c = make(http_client)
    assert (await c.get_country("Eswatini"))["name"]["common"] == "Eswatini"
    assert (await c.get_country("Swaziland"))["name"]["common"] == "Eswatini"
