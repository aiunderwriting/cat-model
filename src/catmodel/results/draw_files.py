"""Annual draws read from temporary files instead of held in memory.

A setup's draws are a float for every simulated year of every view, state and
arm: gigabytes for a study with many comparison arms, and more than a machine
may have. ``spill_draws`` writes draws' arrays to a temporary file and returns
the same draws reading them through a read-only memory map, so the system
keeps in memory only the years being read and takes the rest from the file. A
run spills each batch of states as it is simulated and a loaded capture as it
is decoded, so no command holds every arm's years at once.

A spilled array holds the bytes of the array it was made from, so nothing
derived from the draws depends on where they are kept.
"""

from __future__ import annotations

import mmap
import tempfile
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np

from catmodel.simulation.capability_mixture import ConditionalCapabilityDraws

# The arrays a command holds in memory before it spills them: a batch of
# simulated or decoded states, written as one file.
SPILL_BATCH_BYTES = 256_000_000


def existing_directory(path: Path) -> Path | None:
    """``path``, or the nearest directory above it that exists; None where
    none does. A command that has not made its output's directory yet keeps
    its temporary files there without making it."""
    while not path.is_dir():
        if path.parent == path:
            return None
        path = path.parent
    return path


def draw_bytes(draw: ConditionalCapabilityDraws) -> int:
    """The bytes of a draw's distinct arrays."""
    return sum(
        array.nbytes
        for array in {
            id(view.array): view.array for view in draw.views.values()
        }.values()
    )


def spill_draws(
    draws: Sequence[ConditionalCapabilityDraws], scratch: Path | None
) -> list[ConditionalCapabilityDraws]:
    """``draws`` with their arrays read from one temporary file.

    The file is made in ``scratch``, or in the nearest directory above it that
    exists (``existing_directory``); with no ``scratch``, in the system's
    temporary directory, which on some systems is itself memory. It has no
    name, so it is gone when the last of its arrays is released, and a killed
    command leaves nothing behind. An array several views share is written
    once and stays shared.
    """
    if not draws:
        return []
    directory = None if scratch is None else existing_directory(scratch)
    offsets: dict[int, tuple[int, int]] = {}
    with tempfile.TemporaryFile(dir=directory) as handle:
        for draw in draws:
            for view in draw.views.values():
                if id(view.array) not in offsets:
                    values = np.ascontiguousarray(view.array, dtype=float)
                    offsets[id(view.array)] = (handle.tell(), len(values))
                    handle.write(values.data)
        handle.flush()
        # The map keeps the file open; every array of it keeps the map.
        mapped = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
    arrays = {
        key: np.frombuffer(mapped, dtype=float, count=count, offset=offset)
        for key, (offset, count) in offsets.items()
    }
    return [
        replace(
            draw,
            views={
                name: replace(view, array=arrays[id(view.array)])
                for name, view in draw.views.items()
            },
        )
        for draw in draws
    ]


def spilled[K](
    draws: Iterable[tuple[K, ConditionalCapabilityDraws]],
    scratch: Path | None,
    limit: int,
) -> Iterator[tuple[K, ConditionalCapabilityDraws]]:
    """Each keyed draw of ``draws``, spilled (``spill_draws``) in batches of at
    most ``limit`` bytes of arrays and at least one draw, in the same order;
    at most a batch is taken from ``draws`` before it is spilled."""
    batch: list[tuple[K, ConditionalCapabilityDraws]] = []
    size = 0

    def flush() -> Iterator[tuple[K, ConditionalCapabilityDraws]]:
        kept = spill_draws([draw for _, draw in batch], scratch)
        keys = [key for key, _ in batch]
        batch.clear()
        return zip(keys, kept, strict=True)

    for key, draw in draws:
        held = draw_bytes(draw)
        if batch and size + held > limit:
            yield from flush()
            size = 0
        batch.append((key, draw))
        size += held
    if batch:
        yield from flush()
