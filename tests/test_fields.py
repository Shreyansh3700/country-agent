from app.tools.fields import extract_fields
from tests.conftest import GERMANY, JAPAN


def test_extracts_requested_fields():
    found, missing = extract_fields(GERMANY, ["population", "capital", "currencies"])
    assert found["population"] == 83240525
    assert found["capital"] == ["Berlin"]
    assert found["currencies"] == ["Euro (EUR, €)"]
    assert missing == []


def test_missing_field_is_reported_not_invented():
    found, missing = extract_fields(JAPAN, ["capital", "borders", "languages"])
    assert missing == ["languages"]
    # No "borders" key from the provider means an island: real data, not a gap.
    assert found == {"capital": ["Tokyo"], "borders": "no land borders"}


def test_unknown_field_name_is_missing():
    _, missing = extract_fields(GERMANY, ["gdp"])
    assert missing == ["gdp"]
