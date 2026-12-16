"""The assumption register identifies the challenges in the sensitivity catalog."""

import re
from collections import defaultdict
from pathlib import Path

import pytest

from catmodel.setup.sensitivity_catalog import (
    FIXED_ANCHOR_UNAVAILABLE_CHALLENGES,
    PUBLIC_STUDY_UNAVAILABLE_CHALLENGES,
    REGISTER_CHECKS_WITHOUT_STUDY_ALTERNATIVE,
    SENSITIVITY_FAMILIES,
    UNAVAILABLE_ASSUMPTION_SENSITIVITIES,
)

REGISTER = Path(__file__).resolve().parents[1] / "assumptions.md"
_REGISTER_ID = r"[A-Z]+(?:-[A-Z0-9]+)+"


@pytest.fixture(scope="module")
def entries():
    """Read the labeled fields of ID sections, independent of order and wrapping."""
    entries = {}
    for section in re.split(r"^#{2,3} +", REGISTER.read_text(), flags=re.MULTILINE):
        heading, _, body = section.partition("\n")
        if re.fullmatch(_REGISTER_ID, heading):
            assert heading not in entries, f"duplicate register ID {heading}"
            entries[heading] = dict(
                re.findall(r"^\*\*([^*]+)\.\*\*\s*(.*?)(?=^\*\*|\Z)", body, re.M | re.S)
            )
    return entries


def test_register_covers_the_catalog_and_identifies_unavailable_challenges(entries):
    families = defaultdict(set)
    for family in SENSITIVITY_FAMILIES:
        for entry in family.assumption_ids:
            families[entry].add(family.family_id)

    unavailable = UNAVAILABLE_ASSUMPTION_SENSITIVITIES.keys()
    checks = REGISTER_CHECKS_WITHOUT_STUDY_ALTERNATIVE.keys()
    assert checks.isdisjoint(families.keys() | unavailable)
    assert entries.keys() == families.keys() | unavailable | checks
    for entry, fields in entries.items():
        challenge = fields["Challenge mechanisms"]
        if entry in checks:
            prefix = "Not a study alternative:"
            assert challenge.startswith(prefix), entry
            assert challenge.removeprefix(prefix).strip(), entry
            continue
        listed, marker, reason = challenge.partition("Unavailable:")
        assert set(re.findall(r"`([a-z_]+)`", listed)) == families[entry], entry
        assert bool(marker) == (entry in unavailable), entry
        if marker:
            assert reason.strip(), entry


def test_register_cross_references_name_existing_rows(entries):
    referenced = set(re.findall(rf"`({_REGISTER_ID})`", REGISTER.read_text()))
    assert referenced <= entries.keys()


def test_judgmental_ranges_disclose_their_status(entries):
    for family in SENSITIVITY_FAMILIES:
        if family.range_basis == "judgment":
            for entry in family.assumption_ids:
                required = entries[entry]["Required sensitivity"]
                assert re.search(r"`(INITIAL_ESTIMATE|PLACEHOLDER)`", required), entry


def test_route_challenges_are_unavailable_register_rows():
    # Each frozen route challenge carries the register's unavailable reason and
    # is not also a catalog family.
    for route in (
        PUBLIC_STUDY_UNAVAILABLE_CHALLENGES,
        FIXED_ANCHOR_UNAVAILABLE_CHALLENGES,
    ):
        assert len(set(route)) == len(route)
        assert set(route) <= set(UNAVAILABLE_ASSUMPTION_SENSITIVITIES)
        assert not set(route) & {family.family_id for family in SENSITIVITY_FAMILIES}
