"""Each authored local split sends every declared answer to exactly one child."""

from itertools import combinations

import pytest

from catmodel.scenarios.hierarchy_contract import (
    AxisDef,
    children_by_id,
    load_hierarchy_contract,
    nodes_by_id,
)
from test_support.hierarchy import terminal_for_history

CONTRACT = load_hierarchy_contract()


def _answers(axis: AxisDef) -> tuple[object, ...]:
    if axis.set_valued:
        return tuple(
            frozenset(subset)
            for size in range(len(axis.values) + 1)
            for subset in combinations(axis.values, size)
        )
    return axis.values


@pytest.mark.parametrize(
    "parent_id",
    [
        node.node_id
        for node in CONTRACT.nodes
        if node.classification_question is not None
    ],
)
def test_every_local_split_partitions_all_declared_answers(parent_id: str) -> None:
    nodes = nodes_by_id(CONTRACT)
    children = children_by_id(CONTRACT)[parent_id]
    question = nodes[parent_id].classification_question
    assert question is not None
    # Stop the existing evaluator after one split. Ancestor and descendant facts
    # are intentionally absent; immediate children must use only this dimension.
    local = CONTRACT.model_copy(
        update={"nodes": tuple(nodes[node_id] for node_id in (parent_id, *children))}
    )
    fact_name = question.dimension.split(":", 1)[1]
    reached = set()
    for answer in _answers(CONTRACT.axes[fact_name]):
        try:
            reached.add(
                terminal_for_history(
                    {fact_name: answer}, start_node_id=parent_id, contract=local
                )
            )
        except AssertionError as exc:
            raise AssertionError(f"{fact_name}={answer!r}: {exc}") from exc
    assert reached == set(children), f"unreachable children: {set(children) - reached}"
