"""Shared strict DAWProject.xsd XMLSchema validator for DAWproject unit tests."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from lxml import etree

_XSD_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "DAWProject.xsd"


@lru_cache(maxsize=1)
def _dawproject_schema() -> etree.XMLSchema:
    return etree.XMLSchema(etree.parse(str(_XSD_PATH)))


def assert_valid_dawproject_xml(xml_bytes: bytes | str) -> None:
    """Assert that *xml_bytes* validates strictly against the official DAWProject 1.0 XSD."""
    raw = xml_bytes.encode("utf-8") if isinstance(xml_bytes, str) else xml_bytes
    doc = etree.fromstring(raw)
    schema = _dawproject_schema()
    if not schema.validate(doc):
        errors = "\n".join(f"  line {e.line}: {e.message}" for e in schema.error_log)
        raise AssertionError(f"DAWproject project.xml failed DAWProject.xsd validation:\n{errors}")
