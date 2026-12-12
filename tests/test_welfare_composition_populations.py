"""How authored loss components contribute to each accounting view."""

import pytest

from catmodel.contracts.components import ComponentIdentity
from catmodel.resources import scenarios_path
from catmodel.scenarios.loader import load_scenarios
from catmodel.simulation.components import component_view_weight


@pytest.fixture(scope="module")
def compositions():
    return {
        s.id: {c.cell_id: c for c in s.estimand_composition.cells}
        for s in load_scenarios(scenarios_path())
    }


@pytest.mark.parametrize(
    "scenario", ["model_asset_compromise", "developer_control_loss"]
)
def test_non_rival_weights_separate_resource_loss_and_appropriation(
    compositions, scenario
):
    cells = compositions[scenario]
    assert cells["provider_resource_cost"].nature == "resource_cost"
    assert (
        cells["provider_distinct_transfer_appropriated"].nature
        == "appropriated_transfer"
    )


@pytest.mark.parametrize(
    "scenario_id,amounts,expected",
    [
        (
            "government_designation",
            {"provider_resource_cost": 1_000_000, "provider_transfer": 10_000_000},
            (11_000_000, 1_000_000, 1_000_000),
        ),
        (
            "fraud_organizations",
            {
                "external_resource_loss": 4_000_000,
                "external_financial_loss_appropriated": 8_000_000,
                "external_financial_loss": 3_000_000,
                "provider_civil_fine": 750_000,
            },
            (15_750_000, 12_000_000, 4_000_000),
        ),
    ],
)
def test_business_losses_project_to_gross_welfare_and_resource_cost(
    compositions, scenario_id, amounts, expected
):
    # The welfare view counts appropriated funds but cancels ordinary
    # transfers and fines. Only the resource loss survives in all three.
    cells = compositions[scenario_id]
    if scenario_id == "government_designation":
        assert {cells[key].subject for key in amounts} == {"provider"}
    components = [
        (ComponentIdentity(component_id=key, nature=cells[key].nature), amount)
        for key, amount in amounts.items()
    ]
    totals = tuple(
        sum(
            component_view_weight(component, view) * amount
            for component, amount in components
        )
        for view in ("gross", "welfare", "net_resource_cost")
    )
    assert totals == expected
