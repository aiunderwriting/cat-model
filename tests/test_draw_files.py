"""Draws spilled to a temporary file read the same numbers from disk.

A run and a loaded capture keep their draws' arrays in files, not in memory
(``catmodel.results.draw_files``): the spilled draws must be the draws they
were made from, immutable, and must leave no file behind.
"""

import mmap
import pickle
from dataclasses import replace

import numpy as np
import pytest

from catmodel.results import execution
from catmodel.results.draw_files import (
    draw_bytes,
    existing_directory,
    spill_draws,
    spilled,
)
from catmodel.results.execution import load_run_capture, run_setup
from catmodel.simulation.capability_mixture import (
    ConditionalCapabilityDraws,
    ConditionalView,
    NativeMean,
)
from catmodel.simulation.tail_gate import year_prefix
from tests.test_parallel_simulation import (
    _BOTH_GATE,
    _GATE,
    _capture_files,
    _without_execution_context,
)
from tests.test_tail_gate import _arms_package


def _draw(state: str, scale: float = 1.0, years: int = 64):
    shared = np.arange(years, dtype=float) * scale
    return ConditionalCapabilityDraws(
        state_sha256=state * 64,
        response_sha256="d" * 64,
        seed=7,
        views={
            "gross": ConditionalView(shared),
            "welfare": ConditionalView(shared),
            "lab_loss": ConditionalView(
                np.full(years, 3.0 * scale),
                variance_exists=False,
                native_mean=NativeMean(3.0 * scale, "native_analytic_mean"),
            ),
        },
    )


def _mapped(array: np.ndarray) -> bool:
    """Whether ``array`` reads a memory-mapped file."""
    base = array
    while isinstance(base, np.ndarray) and base.base is not None:
        base = base.base
    return isinstance(base, memoryview) and isinstance(base.obj, mmap.mmap)


def _same_draw(left, right) -> bool:
    return (
        (left.state_sha256, left.response_sha256, left.seed)
        == (right.state_sha256, right.response_sha256, right.seed)
        and left.joint_law_semantics == right.joint_law_semantics
        and left.evaluator_provenance_by_risk_unit
        == right.evaluator_provenance_by_risk_unit
        and list(left.views) == list(right.views)
        and all(
            np.array_equal(view.array, right.views[name].array)
            and view.array.dtype == right.views[name].array.dtype
            and (view.mean_exists, view.variance_exists, view.native_mean)
            == (
                right.views[name].mean_exists,
                right.views[name].variance_exists,
                right.views[name].native_mean,
            )
            for name, view in left.views.items()
        )
    )


def test_spilled_draws_are_the_same_draws_read_from_a_file(tmp_path):
    draws = [_draw("a"), _draw("b", scale=2.5, years=32)]
    kept = spill_draws(draws, tmp_path)
    for original, draw in zip(draws, kept, strict=True):
        assert _same_draw(original, draw)
        assert all(_mapped(view.array) for view in draw.views.values())
        assert not any(view.array.flags.writeable for view in draw.views.values())
        # An array two views share is written once and stays shared.
        assert draw.views["gross"].array is draw.views["welfare"].array
        assert draw_bytes(draw) == draw_bytes(original) == 2 * 8 * draw.n_simulations
    # The originals still hold their own memory, and the file has no name.
    assert not any(_mapped(view.array) for view in draws[0].views.values())
    assert list(tmp_path.iterdir()) == []
    assert spill_draws([], tmp_path) == []


def test_a_spilled_draw_stays_on_disk_through_every_copy_a_reduction_makes(tmp_path):
    (draw,) = spill_draws([_draw("a")], tmp_path)
    # One view's draws, as a reduction task takes them, and a year prefix.
    one = replace(draw, views={"gross": draw.views["gross"]})
    assert one.views["gross"].array is draw.views["gross"].array
    prefix = year_prefix(draw, 16)
    assert _mapped(prefix.views["gross"].array)
    assert np.array_equal(prefix.views["gross"].array, np.arange(16.0))
    # A worker process receives the numbers themselves, in its own memory.
    sent = pickle.loads(pickle.dumps(draw))
    assert _same_draw(draw, sent)
    assert not any(_mapped(view.array) for view in sent.views.values())


@pytest.mark.parametrize(
    "view", [memoryview, lambda mapped: memoryview(mapped).toreadonly()]
)
def test_a_writable_map_is_copied_like_any_array_that_could_change(tmp_path, view):
    """Only a map that cannot be written is kept: an array over a writable
    one is copied, through a read-only view of the map as well."""
    path = tmp_path / "values"
    path.write_bytes(np.arange(8.0).tobytes())
    with path.open("r+b") as handle:
        mapped = mmap.mmap(handle.fileno(), 0)
    values = np.frombuffer(view(mapped), dtype=float)
    draw = replace(_draw("a", years=8), views={"gross": ConditionalView(values)})
    mapped[:8] = np.array([99.0]).tobytes()
    assert draw.views["gross"].array[0] == 0.0
    assert not _mapped(draw.views["gross"].array)


def test_the_file_is_made_in_the_nearest_directory_that_exists(tmp_path):
    missing = tmp_path / "not" / "made" / "yet"
    assert existing_directory(missing) == tmp_path
    assert existing_directory(tmp_path) == tmp_path
    (draw,) = spill_draws([_draw("a")], missing)
    assert _mapped(draw.views["gross"].array)
    # The directories the caller has not made are not made for it.
    assert list(tmp_path.iterdir()) == []


def test_keyed_draws_are_spilled_a_batch_at_a_time_in_order(tmp_path, monkeypatch):
    batches = []

    def recorded(draws, scratch):
        batches.append(len(draws))
        return spill_draws(draws, scratch)

    monkeypatch.setattr("catmodel.results.draw_files.spill_draws", recorded)
    taken = []

    def source():
        for index, state in enumerate("abcde"):
            taken.append(state)
            yield index, _draw(state, years=8)

    one = draw_bytes(_draw("a", years=8))
    kept = spilled(source(), tmp_path, 2 * one)
    first = next(kept)
    # Two draws fit a batch; the third is taken to find that it does not.
    assert (first[0], taken, batches) == (0, ["a", "b", "c"], [2])
    assert [key for key, _ in kept] == [1, 2, 3, 4] and batches == [2, 2, 1]
    # A draw larger than the limit is a batch of its own.
    batches.clear()
    assert len(list(spilled(source(), tmp_path, 1))) == 5 and batches == [1] * 5


def test_a_run_keeps_one_batch_of_a_round_in_memory_and_the_rest_in_files(
    tmp_path, monkeypatch
):
    """Rounds spilled a state at a time give the capture and results of
    rounds held whole, and every draw a run returns is read from a file."""
    package = _arms_package(tmp_path, _GATE, both_gate=_BOTH_GATE)
    whole = run_setup(
        setup_path=package.root, output=tmp_path / "whole", code_commit="fixture"
    )
    monkeypatch.setattr(execution, "SPILL_BATCH_BYTES", 1)
    batches = []
    spill = execution.spill_draws

    def recorded(draws, scratch):
        batches.append(len(draws))
        assert scratch == tmp_path
        kept = spill(draws, scratch)
        assert all(_mapped(v.array) for draw in kept for v in draw.views.values())
        return kept

    monkeypatch.setattr(execution, "spill_draws", recorded)
    simulated = []
    rounds = execution._simulate_rounds

    def recorded_rounds(*args, **kwargs):
        result = rounds(*args, **kwargs)
        simulated.append(result[0])
        return result

    monkeypatch.setattr(execution, "_simulate_rounds", recorded_rounds)
    for workers in (1, 2):
        batches.clear()
        output = tmp_path / f"batched-{workers}"
        report = run_setup(
            setup_path=package.root,
            output=output,
            code_commit="fixture",
            workers=workers,
        )
        # Several rounds of three states and fewer, one state to a batch.
        assert len(batches) > 3 and set(batches) == {1}
        assert _capture_files(output) == _capture_files(tmp_path / "whole")
        assert _without_execution_context(report) == _without_execution_context(whole)
    assert all(
        _mapped(view.array)
        for draws in simulated
        for states in draws.values()
        for draw in states.values()
        for view in draw.views.values()
    )
    assert [path.name for path in tmp_path.iterdir() if path.name.startswith(".")] == []


def test_a_capture_loads_into_files_as_it_loads_into_memory(tmp_path, monkeypatch):
    package = _arms_package(tmp_path, _GATE, both_gate=_BOTH_GATE)
    run_setup(setup_path=package.root, output=tmp_path / "run", code_commit="fixture")
    capture = tmp_path / "run" / "capture"
    held, record = load_run_capture(capture)
    monkeypatch.setattr(execution, "SPILL_BATCH_BYTES", 1)
    kept, kept_record = load_run_capture(capture, tmp_path / "scratch")
    assert kept_record == record and not (tmp_path / "scratch").exists()
    assert {arm: list(states) for arm, states in kept.items()} == {
        arm: list(states) for arm, states in held.items()
    }
    for arm, states in held.items():
        for state, draw in states.items():
            assert _same_draw(draw, kept[arm][state])
            assert not any(_mapped(view.array) for view in draw.views.values())
            assert all(_mapped(v.array) for v in kept[arm][state].views.values())
    # Arms that share a state's draw hold one draw, in memory or in a file.
    shared = [
        (arm, other, state)
        for arm, states in held.items()
        for other, others in held.items()
        for state in states
        if arm < other and states[state] is others.get(state)
    ]
    assert shared and all(
        kept[arm][state] is kept[other][state] for arm, other, state in shared
    )
