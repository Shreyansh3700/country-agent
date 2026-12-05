"""Field registry: maps a field name to a function that reads it from a REST Countries record.

Every value the agent says comes from here. The LLM never supplies a fact.
A extractor returns None when the API record has no usable value.
"""
from collections.abc import Callable
from typing import Any

Record = dict[str, Any]


def _population(r: Record) -> int | None:
    return r.get("population")


def _capital(r: Record) -> list[str] | None:
    return r.get("capital") or None


def _currencies(r: Record) -> list[str] | None:
    cur = r.get("currencies") or {}
    out = []
    for code, info in cur.items():
        name = (info or {}).get("name", code)
        symbol = (info or {}).get("symbol")
        out.append(f"{name} ({code}{', ' + symbol if symbol else ''})")
    return out or None


def _languages(r: Record) -> list[str] | None:
    return list((r.get("languages") or {}).values()) or None


def _region(r: Record) -> str | None:
    return r.get("region") or None


def _subregion(r: Record) -> str | None:
    return r.get("subregion") or None


def _area(r: Record) -> float | None:
    return r.get("area")


NO_LAND_BORDERS = "no land borders"


def _borders(r: Record) -> list[str] | str | None:
    # The provider omits the key for countries without land borders (Japan, Iceland,
    # Australia) and never sends an empty list, so a missing key is real data, not a gap.
    return r.get("borders") or NO_LAND_BORDERS


def _timezones(r: Record) -> list[str] | None:
    return r.get("timezones") or None


def _flag(r: Record) -> str | None:
    # The emoji first: a URL makes the LLM write a markdown link the UI shows raw.
    return r.get("flag") or (r.get("flags") or {}).get("svg") or None


def _calling_code(r: Record) -> str | None:
    idd = r.get("idd") or {}
    root, suffixes = idd.get("root"), idd.get("suffixes") or []
    if not root:
        return None
    return root + (suffixes[0] if len(suffixes) == 1 else "")


FIELD_EXTRACTORS: dict[str, Callable[[Record], Any]] = {
    "population": _population,
    "capital": _capital,
    "currencies": _currencies,
    "languages": _languages,
    "region": _region,
    "subregion": _subregion,
    "area": _area,
    "borders": _borders,
    "timezones": _timezones,
    "flag": _flag,
    "calling_code": _calling_code,
}

FIELD_NAMES = tuple(FIELD_EXTRACTORS)

# Used when the user names a country but no specific field.
DEFAULT_FIELDS = ("capital", "population", "region", "currencies", "languages")


def extract_fields(record: Record, fields: list[str]) -> tuple[dict[str, Any], list[str]]:
    """Return (found values, names of fields with no data)."""
    found: dict[str, Any] = {}
    missing: list[str] = []
    for name in fields:
        extractor = FIELD_EXTRACTORS.get(name)
        value = extractor(record) if extractor else None
        if value is None:
            missing.append(name)
        else:
            found[name] = value
    return found, missing

