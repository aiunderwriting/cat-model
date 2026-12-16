"""Replay authored boundary cases against the taxonomy and admission threshold."""

from collections import Counter
from pathlib import Path

import pytest
import yaml

from catmodel.resources import scenarios_path
from catmodel.scenarios.hierarchy_contract import (
    load_hierarchy_contract,
    nodes_by_id,
)
from catmodel.scenarios.loader import load_scenarios
from test_support.hierarchy import scenario_owner_for_history, terminal_for_history

EXAMPLES = yaml.safe_load(
    (Path(__file__).parent / "fixtures/taxonomy_boundary_cases.yaml").read_text()
)
CASES = EXAMPLES["cases"]


@pytest.fixture(scope="module")
def contract():
    return load_hierarchy_contract()


@pytest.fixture(scope="module")
def scenarios():
    return {scenario.id: scenario for scenario in load_scenarios(scenarios_path())}


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_incidents_resolve_to_one_leaf_and_are_admitted_whole(
    case, contract, scenarios
):
    expected = case["expected"]
    owners = {}
    gross = Counter()
    for answer in expected["classifications"]:
        facts = answer["facts"]
        terminal = terminal_for_history(facts, contract=contract)
        owner = scenario_owner_for_history(
            facts, contract=contract, scenarios=list(scenarios.values())
        )
        assert (terminal, owner) == (answer["terminal_id"], answer["scenario_id"])
        if owner is None:
            disposition = nodes_by_id(contract)[terminal].unestimated_disposition
            assert disposition is not None
            assert disposition.disposition == (
                "unsupported" if facts["origin_regime"] == "other" else "unestimated"
            )

        incident = answer["incident_id"]
        first = owners.setdefault(incident, (terminal, owner))
        assert (terminal, owner) == first, incident
        gross[incident] += answer["gross_amount_usd"]

    admitted = {
        incident: total >= contract.admission.threshold
        for incident, total in gross.items()
    }
    assert admitted == expected["admitted"]
    counts = Counter(
        owner
        for incident, (_, owner) in owners.items()
        if owner is not None and admitted[incident]
    )
    assert counts == expected["accounting"]["admitted_scenario_incident_counts"]


def test_examples_cover_each_origin_regime(contract):
    assert {
        answer["facts"]["origin_regime"]
        for case in CASES
        for answer in case["expected"]["classifications"]
    } == set(contract.axes["origin_regime"].values)


def test_exclusivity_lost_with_stolen_weights_is_an_appropriated_transfer(scenarios):
    (case,) = [case for case in CASES if case["id"] == "stolen_weights_then_bio_uplift"]
    (exclusivity,) = [
        answer
        for answer in case["expected"]["classifications"]
        if answer["loss_id"] == "exclusivity"
    ]
    # The theft scenario's composition holds stolen exclusivity in this cell.
    cell = next(
        cell
        for cell in scenarios["model_asset_compromise"].estimand_composition.cells
        if cell.cell_id == "provider_distinct_transfer_appropriated"
    )
    assert exclusivity["economic_nature"] == cell.nature == "appropriated_transfer"


@pytest.mark.parametrize(
    "unresolved",
    [
        pytest.param(unresolved, id=f"{case['id']}-{i + 1}")
        for case in CASES
        for i, unresolved in enumerate(case["expected"].get("unresolved", []))
    ],
)
def test_unresolved_classification_does_not_become_other(unresolved, contract):
    with pytest.raises(ValueError, match=unresolved["missing_fact"]):
        terminal_for_history(unresolved["facts"], contract=contract)
