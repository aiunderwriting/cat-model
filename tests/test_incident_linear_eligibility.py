"""Linear projections require identified components and allocations."""

from copy import deepcopy

import numpy as np
import pytest

from catmodel.contracts.incident import ExecutionPlan, MarkKernel
from catmodel.simulation import incident_runtime as runtime
from catmodel.simulation.incident import compile_incident_state
from catmodel.simulation.incident_linear import (
    linear_projection,
    single_member_law,
)
from test_support.run_setup import setup_from_payload
from test_support.study import study_payload

VIEWS = ("welfare", "lab_loss::lab")


def _projection(payload, views, **kwargs):
    law = single_member_law(MarkKernel.model_validate(payload))
    return linear_projection(law, views, **kwargs)


def _payload(*, with_lab=True):
    # The harm component allocates nothing to any lab.
    return {
        "lab_losses": [{"lab_id": "lab", "amount": 3}] if with_lab else [],
        "outcome": {
            "components": [
                {
                    "component_id": "harm",
                    "nature": "resource_cost",
                    "amount": 10,
                    "lab_loss_weights": {},
                }
            ],
        },
    }


@pytest.mark.parametrize(
    "views",
    [
        ("welfare",),
        ("lab_loss::lab",),
        ("welfare", "lab_loss::lab"),
        (
            "source_status::public::welfare",
            "source_status::not_yet_public::lab_loss::lab",
        ),
    ],
)
def test_identified_linear_views_are_admitted(views):
    for status in ("public", "not_yet_public"):
        assert (
            _projection(
                _payload(with_lab=views != ("welfare",)),
                views,
                source_public_status=status,
            )
            is not None
        )


@pytest.mark.parametrize(
    "view",
    [
        "financial",
        "oep_financial",
        "risk_unit::origin::occurrence_net_financial",
        "source_status::unknown::welfare",
        "lab_loss::missing",
        "source_status::public::lab_loss::missing",
    ],
)
def test_nonlinear_views_and_unknown_lab_allocations_decline(view):
    payload = _payload()
    payload["outcome"]["components"][0].pop("lab_loss_weights")
    assert _projection(payload, (view,), source_public_status="public") is None


def test_other_status_views_never_read_another_status_allocations():
    payload = _payload(with_lab=False)
    payload["outcome"]["components"][0].pop("lab_loss_weights")
    view = "source_status::not_yet_public::lab_loss::lab"
    assert _projection(payload, (view,), source_public_status="public") is not None
    assert _projection(payload, (view,), source_public_status="not_yet_public") is None


@pytest.mark.parametrize("amount", [0, 10])
def test_unknown_identified_nature_is_not_zero_welfare_weight(amount):
    payload = _payload()
    payload["outcome"]["components"][0].update(nature=None, amount=amount)
    assert _projection(payload, VIEWS) is None


def test_extra_independent_lab_totals_do_not_prevent_linear_evaluation():
    assert _projection(_payload(), ("welfare",)) is not None
    payload = _payload()
    payload["lab_losses"].append({"lab_id": "other", "amount": 0})
    assert _projection(payload, VIEWS) is not None


def test_unrequested_component_allocation_keys_do_not_change_identified_views():
    payload = _payload()
    component = payload["outcome"]["components"][0]
    component["lab_loss_weights"] = {"lab": 0.5, "other": 0.5}
    assert _projection(payload, VIEWS) is not None
    component["lab_loss_weights"] = {"lab": 0.5}
    assert _projection(payload, VIEWS) is not None


def _plan(views):
    return ExecutionPlan(
        plan_id="paired-evaluation",
        required_arms=("reference",),
        simulations=1,
        seed=42,
        requested_views=views,
    )


def _simulate_identified_gross(monkeypatch, amount, *, complete=False):
    payload = study_payload()
    outcome = payload["joint_states"][0]["laws"][0]["kernel"]["outcome"]
    outcome.update(identified_gross_total=500, composition_complete=complete)
    if amount is None:
        outcome["components"] = []
    else:
        outcome["components"][0]["amount"] = amount
    compiled = compile_incident_state(setup_from_payload(payload), "state")
    monkeypatch.setattr(runtime, "_origin_counts", lambda *_: {"origin": np.array([2])})
    return runtime.simulate_incident_state(
        _plan(("gross", "oep_gross")), compiled, response_sha256="a" * 64
    )


@pytest.mark.parametrize("amount", [None, 100])
def test_identified_gross_counts_each_incident_even_with_missing_components(
    monkeypatch, amount
):
    draw, _, _ = _simulate_identified_gross(monkeypatch, amount)
    assert draw.annual_losses["gross"].tolist() == [1000]
    assert draw.annual_losses["oep_gross"].tolist() == [500]


@pytest.mark.parametrize(
    "amount, complete, error",
    [
        (501, False, "known components exceed the identified gross total"),
        (499, True, "complete components disagree with identified gross"),
    ],
)
def test_components_must_agree_with_identified_gross(
    monkeypatch, amount, complete, error
):
    with pytest.raises(ValueError, match=error):
        _simulate_identified_gross(monkeypatch, amount, complete=complete)


def _paired_state(*, reverse=False):
    payload = study_payload()
    payload["entities"].append(
        {
            "entity_id": "lab",
            "kind": "lab",
            "definition": "Synthetic lab",
            "display_name": "Lab",
            "status": "hypothetical",
        }
    )
    state = payload["joint_states"][0]
    first = state["laws"][0]
    kernel = _payload()
    component = kernel["outcome"]["components"][0]
    component.update(
        nature="transfer",
        amount=0 if reverse else 1e15,
        bearer_id="victim",
        contributor_ids=["model"],
        attribution_weights={"model": 1},
    )
    first.update(
        kernel=kernel,
        source_public_status="not_yet_public" if reverse else "public",
        source_model_id="model",
        source_model_revision="r1",
    )
    second = deepcopy(first)
    second["origin_id"] = "rich-origin"
    rich = second["kernel"]
    rich["outcome"]["components"][0]["amount"] = 1e15 if reverse else 0
    second["source_public_status"] = "public" if reverse else "not_yet_public"
    state["laws"].append(second)
    return compile_incident_state(setup_from_payload(payload), "state")


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("scope", [False, True])
def test_paired_hidden_gross_uses_full_cohort_and_source_status_availability(
    monkeypatch, reverse, scope
):
    compiled = _paired_state(reverse=reverse)
    counts = {
        "origin": np.array([1 if reverse else 2]),
        "rich-origin": np.array([2 if reverse else 1]),
    }
    monkeypatch.setattr(runtime, "_origin_counts", lambda *_: counts)
    views = (
        ("lab_loss::lab", "source_status::public::lab_loss::lab")
        if scope
        else ("lab_loss::lab",)
    )
    plan = _plan(views)
    expected = runtime.simulate_incident_state(plan, compiled, response_sha256="a" * 64)
    assert expected[0].views["lab_loss::lab"].array.tolist() == [9]
    assert expected.audit.vectorized_initiators == expected.audit.total_initiators
    if scope:
        assert expected[0].views[
            "source_status::public::lab_loss::lab"
        ].array.tolist() == [6]
