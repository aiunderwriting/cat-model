"""Backtest alternative forecast laws of the public frontier and its labs.

A maintainer check of how the public-frontier forecast moves around its trend
(methodology.md, "Observable capability conditioning"). At each month-start
origin every candidate law is fitted to the releases available then, over a
trend window of the forecast's length, and its sampled public frontier at 3,
6 and 12 months is scored against the frontier the releases later reached.
A joint candidate places every lab, so it is also scored on each lab's own
frontier, on each lab's distance below the public frontier, on the labs'
average and on which lab leads. The script writes every candidate's scores,
each scored case and the candidates' forecasts from the forecast's own as-of
date to a new file, and prints each candidate's mean CRPS and the share of
outcomes inside its central 90% interval, for the public frontier and for
the labs.

The joint candidates, whose public frontier is their highest lab:

- ``current``: the forecast's law. Every lab's path is a line from its
  observed frontier at the pooled trend rate times its own log-logistic pace,
  and the public frontier is the highest lab. ``current_pace_shape_3`` and
  ``current_pace_shape_8`` are the same law at the comparison pace shapes,
  ``trend_only`` holds every pace at one and ``no_progress`` is persistence.
- ``current_shared_pace``: the forecast's law with every lab's rate times one
  shared lognormal factor of median one (log-scale SD 0.3).
- ``lab_records``: the record process of ``frontier_records`` below for each
  lab, with ``n``, ``G`` and ``W`` summed over the labs (``W`` in lab-years)
  and the window's own cadence. Labs are independent given θ.
  ``lab_records_trend_pace`` takes its cadence from the pooled trend rate,
  and ``lab_records_jump_shape_2`` has ``k = 2``.
- ``lab_releases``: one frontier and labs that move when they release. The
  public frontier follows ``frontier_records`` and one lab holds it. Every
  other lab stays at its level until it sets a record. Records come to each
  lab at random at one rate λ, pooled over the labs' ``N`` window records
  in ``W`` lab-years with the prior 1/λ, so λ is gamma of shape ``N`` and
  rate ``W``. A record lands above the lab's level, at the public frontier
  of its date less a shortfall. The shortfalls it can draw are those of the
  lab's own window records below the frontier of their dates, zero where
  they took the lead, which share the chance ``n/(n+1)`` on its ``n``
  window records, and those of all labs' window records, which share the
  rest: one pooled prior observation. The draw is among the shortfalls that
  land the record above the lab's level, and with none the lab stays. The
  lab that holds the frontier is drawn with chances in proportion to
  ``n/(n+1)`` times its share of window time in the lead plus ``1/(n+1)``
  times an equal share. ``lab_releases_own_history`` leaves the pooled
  observation out, ``lab_releases_own_cadence`` gives each lab the rate of
  its own records with one pooled prior record, and
  ``lab_releases_best_so_far`` draws among all the shortfalls, so a release
  can land below the lab's level and leave it there.
- ``lab_distances``: the same frontier and leading lab without releases.
  Every other lab is the higher of its level and the frontier less one
  distance, drawn from the distances it stood below the frontier while it
  trailed in the window, weighted by their time, with the same pooled
  observation. ``lab_distances_own_history`` leaves it out.

The candidates of the public frontier alone:

- ``frontier_pace``: the forecast's law without its highest-lab step. The
  public frontier itself follows one line from its observed level, at the
  pooled trend rate times one log-logistic pace.
- ``frontier_records``: a record process on the public frontier's own
  records. The window's records are ``n`` jumps with total gain ``G``. Jumps
  are independent gamma variables of shape ``k`` and rate θ, exponential at
  the default ``k = 1``, and θ has the scale-invariant prior 1/θ, so its
  posterior is gamma of shape ``k·n`` and rate ``G``. Records keep a steady
  cadence ``c``, so given θ the gain over ``h`` years is gamma of shape
  ``k·c·h`` and rate θ: a gamma process, nondecreasing with independent
  increments. Integrated over θ the gain is ``G·BetaPrime(k·c·h, k·n)``. The
  cadence is the one at which the pace equals the pooled trend rate ``B``,
  ``c = B·n/G``. ``frontier_records_own_pace`` uses the window's own cadence
  ``n/W`` over its ``W`` years, and ``frontier_records_jump_shape_2`` has
  ``k = 2``.
- ``frontier_line``: a straight line through the frontier's window records
  (reference prior, Student-t predictive), floored at the observed frontier.
- ``frontier_random_walk``: a Gaussian random walk with drift on the
  frontier's monthly gains in the window, floored at no gain.

The forecast states its releases, as the ``forecast.json`` inside a planned
study directory does (``catmodel capability-forecast public-study``).
``--first-origin`` starts before the first origin with a full trend window
of release history; scores are also given apart for the earlier origins.
``--frontier-start`` is the date of the first release that belongs to the
public frontier's record series, for a table whose earlier rows do not cover
the frontier of their time.

    uv run --frozen python scripts/backtest_public_frontier_alternatives.py ../public-study/forecast.json ../alternatives.json --first-origin 2024-06-01 --frontier-start 2023-03-14
"""

from __future__ import annotations

import argparse
import calendar
import itertools
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from catmodel.linear_algebra_threads import use_one_linear_algebra_thread

# Before NumPy loads: the backtest refits the forecast at every origin, so
# this process takes the one linear-algebra thread every catmodel command
# runs with.
use_one_linear_algebra_thread()

import numpy as np  # noqa: E402

from catmodel.contracts.public_frontier import (  # noqa: E402
    YEAR_SECONDS,
    PublicFrontierForecast,
    PublicFrontierRelease,
    PublicTrendPosterior,
)
from catmodel.forecast.public_frontier import (  # noqa: E402
    PACE_SHAPE_ALTERNATIVES,
    fit_public_trend,
    pace_quantile,
    sample_positive_rate,
)
from catmodel.forecast.public_frontier_backtest import (  # noqa: E402
    ECI_QUANTILE_LEVELS,
    origin_forecast,
    pinball_losses,
)

HORIZONS_MONTHS = (3, 6, 12)
QUANTILE_LEVELS = (0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)
# Central intervals by nominal coverage: positions in QUANTILE_LEVELS.
CENTRAL_INTERVALS = {"50": (3, 5), "80": (2, 6), "90": (1, 7)}
SHARED_PACE_LOG_SD = 0.3
BASELINE = "current"
BOOTSTRAP_REPLICATES = 2000
# The as-of forecasts are not scored, so they take more draws than a case.
FORECAST_DRAW_FACTOR = 10
# The release law samples its draws in blocks of this size to bound its memory.
RELEASE_BLOCK_DRAWS = 20_000
# A record lands at least this far above the level it beats, in score points.
RECORD_MARGIN = 1e-9
LIMITATIONS = (
    "Scores use the authored retrospective current-scale releases; refitted scales and release-date proxies are not historical score vintages.",
    "Monthly origins and overlapping horizons make scored cases serially dependent; their count overstates independent evidence, and a score difference within about two bootstrap standard errors is no evidence.",
    "A law fitted to a smooth history scores best on it: sharper intervals lower the CRPS until outcomes leave them, so the scores cannot reward probability a law gives to a change of pace that did not happen.",
    "The window length, the rate prior and the benchmark errors are reused at every origin; values set with knowledge of later releases leak information into earlier origins.",
    "A lab without a release at an origin is absent from that forecast but counts in the realized frontier once it releases.",
    "The targets are the public frontier and each lab's frontier at each horizon, not a policy-period average or a loss.",
    "Lab-level cases share their origins and the frontier's path: the labs' cases of one origin are not separate evidence, and their count overstates it further.",
)


class NotEnoughHistory(ValueError):
    """A candidate law cannot be fitted to the releases available at an origin."""


@dataclass(frozen=True)
class RecordWindow:
    """One record series over a trend window: its level at the window's end,
    the records it set inside the window with their total gain, and its years
    of exposure, from the window's start or from its first release if later."""

    level: float
    jumps: int
    gain: float
    years: float


@dataclass(frozen=True)
class LabStanding:
    """One lab against the public frontier over its years in a trend window."""

    # Each window record's shortfall below the public frontier of its date:
    # zero where the record took the lead.
    shortfalls: np.ndarray
    # The lab's distance below the public frontier on each stretch between
    # the lab's and the frontier's records, and each stretch's years.
    distances: np.ndarray
    years: np.ndarray

    @property
    def lead_share(self) -> float:
        """The share of the lab's window time at the public frontier."""
        total = float(self.years.sum())
        return float(self.years[self.distances <= 0].sum()) / total if total else 0.0


@dataclass(frozen=True)
class Origin:
    """What every candidate law is fitted to at one origin."""

    posterior: PublicTrendPosterior
    lab_ids: tuple[str, ...]
    anchors: np.ndarray
    pace_shape: float
    pace_cap: float
    frontier: RecordWindow
    # One window and one standing for each lab, in ``lab_ids`` order.
    labs: tuple[RecordWindow, ...]
    standings: tuple[LabStanding, ...]
    # The frontier's window records as (years from the origin, score) rows.
    frontier_points: np.ndarray
    # The frontier's gain in each whole month of the window, oldest first.
    monthly_gains: np.ndarray
    # Years from the origin to each target, ascending.
    elapsed: np.ndarray


# A law samples the public frontier at the origin's targets (draws × dates).
type Law = Callable[[Origin, np.random.Generator, int], np.ndarray]
# A joint law samples every lab's frontier there (draws × labs × dates).
type JointLaw = Callable[[Origin, np.random.Generator, int], np.ndarray]


def _years(start: datetime, end: datetime) -> float:
    return (end - start).total_seconds() / YEAR_SECONDS


def _add_months(at: datetime, months: int) -> datetime:
    year, month = divmod(at.month - 1 + months, 12)
    last_day = calendar.monthrange(at.year + year, month + 1)[1]
    return at.replace(year=at.year + year, month=month + 1, day=min(at.day, last_day))


def _records(releases: Sequence[PublicFrontierRelease]) -> list[tuple[datetime, float]]:
    """The releases that strictly exceed every earlier one, in availability order."""
    records: list[tuple[datetime, float]] = []
    for row in sorted(
        releases, key=lambda row: (row.available_at, -row.value, row.release_id)
    ):
        if not records or row.value > records[-1][1]:
            records.append((row.available_at, row.value))
    return records


def _level(records: Sequence[tuple[datetime, float]], at: datetime) -> float:
    return max(value for available, value in records if available <= at)


def _window(
    records: Sequence[tuple[datetime, float]], window_start: datetime, end: datetime
) -> RecordWindow:
    start = max(window_start, records[0][0])
    return RecordWindow(
        level=records[-1][1],
        jumps=sum(available > start for available, _ in records),
        gain=records[-1][1] - _level(records, start),
        years=_years(start, end),
    )


def _standing(
    records: Sequence[tuple[datetime, float]],
    series: Sequence[tuple[datetime, float]],
    window_start: datetime,
    end: datetime,
) -> LabStanding:
    """A lab's records against the frontier's record series over the window,
    from the lab's first release or the series' first if either is later."""
    start = max(window_start, records[0][0])
    begin = max(start, series[0][0])
    edges = sorted(
        {begin, end} | {at for at, _ in (*records, *series) if begin < at < end}
    )
    return LabStanding(
        shortfalls=np.asarray(
            [
                max(0.0, _level(series, at) - value)
                for at, value in records
                if at > start and at >= series[0][0]
            ]
        ),
        distances=np.asarray(
            [
                max(0.0, _level(series, left) - _level(records, left))
                for left in edges[:-1]
            ]
        ),
        years=np.asarray(
            [_years(left, right) for left, right in itertools.pairwise(edges)]
        ),
    )


def origin_state(
    forecast: PublicFrontierForecast,
    origin: datetime,
    targets: Sequence[datetime],
    frontier_start: datetime | None = None,
) -> Origin:
    """The fitted trend, the record windows and the labs' standings of the
    releases available at ``origin``, over a trend window of the forecast's
    length."""
    historical = origin_forecast(forecast, origin)
    posterior = fit_public_trend(historical)
    lab_ids = [row.lab_id for row in historical.coordinates]
    start = historical.trend_window_start
    series = _records(
        [
            row
            for row in historical.releases
            if frontier_start is None or row.available_at >= frontier_start
        ]
    )
    observed = max(row.value for row in historical.releases)
    if not series or series[-1][1] != observed:
        raise ValueError(
            "the frontier's record series must end at the observed public "
            f"frontier at {origin.date()}; choose an earlier frontier start"
        )
    months = 0
    while _add_months(origin, -(months + 1)) >= max(start, series[0][0]):
        months += 1
    edges = [_add_months(origin, -back) for back in range(months, -1, -1)]
    lab_records = [
        _records([row for row in historical.releases if row.lab_id == lab])
        for lab in lab_ids
    ]
    return Origin(
        posterior=posterior,
        lab_ids=tuple(lab_ids),
        anchors=np.asarray([posterior.labs[lab].as_of_value for lab in lab_ids]),
        pace_shape=historical.pace_shape,
        pace_cap=historical.pace_cap,
        frontier=_window(series, start, origin),
        labs=tuple(_window(records, start, origin) for records in lab_records),
        standings=tuple(
            _standing(records, series, start, origin) for records in lab_records
        ),
        frontier_points=np.asarray(
            [
                (_years(origin, available), value)
                for available, value in series
                if available >= start
            ]
        ).reshape(-1, 2),
        monthly_gains=np.diff([_level(series, edge) for edge in edges]),
        elapsed=np.asarray([_years(origin, target) for target in targets]),
    )


def _paced_lines(
    origin: Origin,
    rng: np.random.Generator,
    draws: int,
    anchors: np.ndarray,
    shape: float | None,
    pace_one: bool,
    shared_log_sd: float,
) -> np.ndarray:
    """A line from each anchor at the trend rate times its own pace, at a
    pace shape (the forecast's own when ``shape`` is None).

    Every variant draws the trend rate first and then the paces, so variants
    scored from equal generators share them.
    """
    rates = sample_positive_rate(origin.posterior, draws, rng)[:, None]
    probability = rng.random((draws, len(anchors)))
    pace = (
        np.ones_like(probability)
        if pace_one
        else pace_quantile(
            origin.pace_shape if shape is None else shape,
            probability,
            origin.pace_cap,
        )
    )
    if shared_log_sd:
        rates = rates * np.exp(shared_log_sd * rng.standard_normal((draws, 1)))
    return anchors[:, None] + (rates * pace)[:, :, None] * origin.elapsed


def _current(
    shape: float | None, *, pace_one: bool = False, shared_log_sd: float = 0.0
) -> JointLaw:
    """The forecast's law for every lab."""

    def law(origin: Origin, rng: np.random.Generator, draws: int) -> np.ndarray:
        return _paced_lines(
            origin, rng, draws, origin.anchors, shape, pace_one, shared_log_sd
        )

    return law


def _frontier_pace(origin: Origin, rng: np.random.Generator, draws: int) -> np.ndarray:
    """The forecast's law for one line from the public frontier."""
    anchor = np.asarray([origin.frontier.level])
    return _paced_lines(origin, rng, draws, anchor, None, False, 0.0)[:, 0]


def _no_progress(origin: Origin, rng: np.random.Generator, draws: int) -> np.ndarray:
    levels = np.asarray([lab.level for lab in origin.labs])
    return np.tile(levels[None, :, None], (draws, 1, len(origin.elapsed)))


def _gamma_process(
    rng: np.random.Generator, shape_rate: np.ndarray, elapsed: np.ndarray
) -> np.ndarray:
    """A unit-scale gamma process at ``elapsed``: each draw's independent
    Gamma(shape_rate·Δt) increments over the consecutive intervals, cumulated."""
    steps = np.diff(elapsed, prepend=0.0)
    return np.cumsum(rng.standard_gamma(shape_rate[:, None] * steps), axis=1)


def _gamma_process_at(
    rng: np.random.Generator, shape_rate: np.ndarray, times: np.ndarray
) -> np.ndarray:
    """A unit-scale gamma process at each draw's own ``times`` (draws ×
    points), which need not be in order."""
    order = np.argsort(times, axis=1, kind="stable")
    steps = np.diff(np.take_along_axis(times, order, axis=1), axis=1, prepend=0.0)
    cumulated = np.cumsum(rng.standard_gamma(shape_rate[:, None] * steps), axis=1)
    values = np.empty_like(cumulated)
    np.put_along_axis(values, order, cumulated, axis=1)
    return values


def _record_process(
    series: Literal["frontier", "labs"],
    pace: Literal["trend", "own"],
    jump_shape: float = 1.0,
) -> JointLaw:
    """The record process of the module docstring on the public frontier's
    own records, as one series, or on each lab's with pooled jump scale and
    cadence."""

    def law(origin: Origin, rng: np.random.Generator, draws: int) -> np.ndarray:
        windows = (origin.frontier,) if series == "frontier" else origin.labs
        jumps = sum(window.jumps for window in windows)
        gain = sum(window.gain for window in windows)
        if jumps < 2:
            raise NotEnoughHistory("a record process needs two records in the window")
        scale = gain / rng.standard_gamma(jump_shape * jumps, size=(draws, 1))
        if pace == "own":
            cadence = np.full(draws, jumps / sum(window.years for window in windows))
        else:
            cadence = sample_positive_rate(origin.posterior, draws, rng) * jumps / gain
        return np.stack(
            [
                window.level
                + scale * _gamma_process(rng, jump_shape * cadence, origin.elapsed)
                for window in windows
            ],
            axis=1,
        )

    return law


def _shared_frontier(
    origin: Origin, rng: np.random.Generator, draws: int
) -> tuple[np.ndarray, np.ndarray]:
    """The jump scale and the cadence of ``frontier_records`` in each draw."""
    window = origin.frontier
    if window.jumps < 2:
        raise NotEnoughHistory("a record process needs two records in the window")
    scale = window.gain / rng.standard_gamma(window.jumps, size=(draws, 1))
    rate = sample_positive_rate(origin.posterior, draws, rng)
    return scale, rate * window.jumps / window.gain


def _own_weight(origin: Origin, pooled_observation: bool) -> np.ndarray:
    """The chance that each lab draws from its own window history and not
    from the labs' pooled one: n/(n+1) on its n window records with one
    pooled prior observation and one without it. A lab with no window record
    on the frontier's series has no history of its own."""
    records = np.asarray([lab.jumps for lab in origin.labs], dtype=float)
    weight = records / (records + 1) if pooled_observation else np.ones(len(records))
    own = [len(standing.shortfalls) > 0 for standing in origin.standings]
    return np.where(own, weight, 0.0)


def _leading_lab(
    origin: Origin, rng: np.random.Generator, draws: int, own: np.ndarray
) -> np.ndarray:
    """The lab that holds the public frontier in each draw: by each lab's
    share of window time in the lead, and by an equal share for the weight
    its own history does not have."""
    share = np.asarray([standing.lead_share for standing in origin.standings])
    chance = own * share + (1 - own) / len(share)
    if not chance.sum() > 0:
        chance = np.ones(len(share))
    return rng.choice(len(share), size=draws, p=chance / chance.sum())


def _landings(
    rng: np.random.Generator,
    reached: np.ndarray,
    level: float,
    shortfalls: np.ndarray,
    chance: np.ndarray,
    *,
    best_so_far: bool,
) -> np.ndarray:
    """One lab's level after each of its releases in turn (draws ×
    releases). ``reached`` is the public frontier at each release, which
    lands at it less one of ``shortfalls``. A record is drawn by ``chance``
    among the shortfalls that land it above the lab's level, and with none
    the level stays. With ``best_so_far`` the draw is among them all and the
    lab keeps the higher of the landing and its level."""
    draws, releases = reached.shape
    best = np.full(draws, level)
    after = np.empty(reached.shape)
    for release in range(releases):
        landing = reached[:, release, None] - shortfalls
        allowed = np.broadcast_to(chance, landing.shape)
        if not best_so_far:
            allowed = chance * (landing > best[:, None] + RECORD_MARGIN)
        total = allowed.sum(axis=1)
        pick = (allowed.cumsum(axis=1) > (rng.random(draws) * total)[:, None]).argmax(
            axis=1
        )
        landed = landing[np.arange(draws), pick]
        best = np.where(total > 0, np.maximum(best, landed), best)
        after[:, release] = best
    return after


def _lab_releases(
    *,
    pooled_observation: bool = True,
    own_cadence: bool = False,
    best_so_far: bool = False,
) -> JointLaw:
    """One frontier record process and labs that move when they release
    (module docstring)."""

    def block(origin: Origin, rng: np.random.Generator, draws: int) -> np.ndarray:
        labs, dates = len(origin.labs), len(origin.elapsed)
        horizon = origin.elapsed[-1]
        records = sum(lab.jumps for lab in origin.labs)
        lab_years = sum(lab.years for lab in origin.labs)
        pooled = np.concatenate([standing.shortfalls for standing in origin.standings])
        scale, cadence = _shared_frontier(origin, rng, draws)
        if not len(pooled):
            raise NotEnoughHistory("lab releases need a lab record in the window")
        own = _own_weight(origin, pooled_observation)
        leader = _leading_lab(origin, rng, draws, own)
        if own_cadence:
            rate = np.stack(
                [
                    rng.standard_gamma(lab.jumps + 1.0, size=draws)
                    / (lab.years + lab_years / records)
                    for lab in origin.labs
                ],
                axis=1,
            )
        else:
            rate = rng.standard_gamma(records, size=(draws, 1)) / lab_years
        # Each lab's release times: exponential waits until every lab's next
        # release is beyond the last target.
        waits = []
        latest = np.zeros((draws, labs))
        while True:
            latest = latest + rng.standard_exponential((draws, labs)) / rate
            if (latest > horizon).all():
                break
            waits.append(latest)
        released = np.stack(waits, axis=2) if waits else np.empty((draws, labs, 0))
        # One frontier path at the targets and at every release time.
        times = np.concatenate(
            [
                np.broadcast_to(origin.elapsed, (draws, dates)),
                np.minimum(released, horizon).reshape(draws, -1),
            ],
            axis=1,
        )
        frontier = origin.frontier.level + scale * _gamma_process_at(
            rng, cadence, times
        )
        reached = frontier[:, dates:].reshape(released.shape)
        levels = np.asarray([lab.level for lab in origin.labs])
        # Each lab draws among its own shortfalls and all labs', by the
        # weight of its own history and of the pooled observation.
        landed = np.stack(
            [
                _landings(
                    rng,
                    reached[:, index],
                    levels[index],
                    np.concatenate([standing.shortfalls, pooled]),
                    np.concatenate(
                        [
                            np.full(
                                len(standing.shortfalls),
                                own[index] / max(len(standing.shortfalls), 1),
                            ),
                            np.full(len(pooled), (1 - own[index]) / len(pooled)),
                        ]
                    ),
                    best_so_far=best_so_far,
                )
                for index, standing in enumerate(origin.standings)
            ],
            axis=1,
        )
        paths = np.stack(
            [
                np.maximum(
                    levels,
                    np.max(
                        np.where(released <= elapsed, landed, -np.inf),
                        axis=2,
                        initial=-np.inf,
                    ),
                )
                for elapsed in origin.elapsed
            ],
            axis=2,
        )
        paths[np.arange(draws), leader] = frontier[:, :dates]
        return paths

    def law(origin: Origin, rng: np.random.Generator, draws: int) -> np.ndarray:
        sizes = [RELEASE_BLOCK_DRAWS] * (draws // RELEASE_BLOCK_DRAWS)
        if draws % RELEASE_BLOCK_DRAWS:
            sizes.append(draws % RELEASE_BLOCK_DRAWS)
        return np.concatenate([block(origin, rng, size) for size in sizes])

    return law


def _lab_distances(*, pooled_observation: bool = True) -> JointLaw:
    """One frontier record process and labs a drawn distance below it
    (module docstring)."""

    def law(origin: Origin, rng: np.random.Generator, draws: int) -> np.ndarray:
        scale, cadence = _shared_frontier(origin, rng, draws)
        own = _own_weight(origin, pooled_observation)
        leader = _leading_lab(origin, rng, draws, own)
        frontier = origin.frontier.level + scale * _gamma_process(
            rng, cadence, origin.elapsed
        )
        # Each lab's distances while it trailed, by their share of that time.
        trailing = [
            (
                standing.distances[standing.distances > 0],
                standing.years[standing.distances > 0],
            )
            for standing in origin.standings
        ]
        pooled = np.concatenate([values for values, _ in trailing])
        chance = np.concatenate(
            [years / years.sum() if len(years) else years for _, years in trailing]
        )
        distance = np.zeros((draws, len(trailing)))
        for index, (values, years) in enumerate(trailing):
            if not len(pooled):
                break
            drawn = rng.choice(pooled, size=draws, p=chance / chance.sum())
            if len(values):
                mine = rng.choice(values, size=draws, p=years / years.sum())
                drawn = np.where(rng.random(draws) < own[index], mine, drawn)
            distance[:, index] = drawn
        distance[np.arange(draws), leader] = 0.0
        levels = np.asarray([lab.level for lab in origin.labs])
        return np.maximum(
            levels[None, :, None], frontier[:, None, :] - distance[:, :, None]
        )

    return law


def _highest_lab(law: JointLaw) -> Law:
    """A joint law's public frontier: its highest lab at each date."""
    return lambda origin, rng, draws: law(origin, rng, draws).max(axis=1)


def _frontier_line(origin: Origin, rng: np.random.Generator, draws: int) -> np.ndarray:
    years, scores = origin.frontier_points.T
    count = len(years)
    if count < 4:
        raise NotEnoughHistory("a line needs four frontier records in the window")
    centre = years.mean()
    spread = float(((years - centre) ** 2).sum())
    slope = float(((years - centre) * (scores - scores.mean())).sum()) / spread
    residual = scores - scores.mean() - slope * (years - centre)
    variance = float((residual**2).sum()) / rng.chisquare(count - 2, size=(draws, 1))
    noise = rng.standard_normal((draws, 2 + len(origin.elapsed)))
    line = (
        scores.mean()
        + noise[:, :1] * np.sqrt(variance / count)
        + (slope + noise[:, 1:2] * np.sqrt(variance / spread))
        * (origin.elapsed - centre)
    )
    return np.maximum(origin.frontier.level, line + noise[:, 2:] * np.sqrt(variance))


def _frontier_random_walk(
    origin: Origin, rng: np.random.Generator, draws: int
) -> np.ndarray:
    gains = origin.monthly_gains
    count = len(gains)
    if count < 6:
        raise NotEnoughHistory("a random walk needs six months of frontier history")
    months = origin.elapsed * 12
    # Farmer and Lafond's forecast error of a random walk with estimated
    # drift: noise over the horizon plus the drift's estimation error.
    scale = np.sqrt(gains.var(ddof=1) * (months + months**2 / count))
    walk = gains.mean() * months + scale * rng.standard_t(count - 1, size=(draws, 1))
    return origin.frontier.level + np.maximum(walk, 0.0)


def joint_laws() -> dict[str, JointLaw]:
    """The candidates that place every lab."""
    return {
        BASELINE: _current(None),
        **{
            f"current_pace_shape_{shape:g}": _current(shape)
            for shape in sorted(PACE_SHAPE_ALTERNATIVES.values())
        },
        "current_shared_pace": _current(None, shared_log_sd=SHARED_PACE_LOG_SD),
        "trend_only": _current(None, pace_one=True),
        "no_progress": _no_progress,
        "lab_records": _record_process("labs", "own"),
        "lab_records_trend_pace": _record_process("labs", "trend"),
        "lab_records_jump_shape_2": _record_process("labs", "own", 2.0),
        "lab_releases": _lab_releases(),
        "lab_releases_own_history": _lab_releases(pooled_observation=False),
        "lab_releases_own_cadence": _lab_releases(own_cadence=True),
        "lab_releases_best_so_far": _lab_releases(best_so_far=True),
        "lab_distances": _lab_distances(),
        "lab_distances_own_history": _lab_distances(pooled_observation=False),
    }


def frontier_laws() -> dict[str, Law]:
    """The candidates of the public frontier alone."""
    return {
        "frontier_pace": _frontier_pace,
        "frontier_records": _highest_lab(_record_process("frontier", "trend")),
        "frontier_records_own_pace": _highest_lab(_record_process("frontier", "own")),
        "frontier_records_jump_shape_2": _highest_lab(
            _record_process("frontier", "trend", 2.0)
        ),
        "frontier_line": _frontier_line,
        "frontier_random_walk": _frontier_random_walk,
    }


def candidate_laws() -> dict[str, Law]:
    """Every candidate's law of the public frontier."""
    return {
        **{name: _highest_lab(law) for name, law in joint_laws().items()},
        **frontier_laws(),
    }


def crps(draws: np.ndarray, realized: float) -> float:
    """Continuous ranked probability score of a sample: E|X − y| − ½·E|X − X′|."""
    ordered = np.sort(draws)
    count = len(ordered)
    weights = 2 * np.arange(1, count + 1) - count - 1
    return float(
        np.abs(ordered - realized).mean() - (weights * ordered).sum() / count**2
    )


def _score(draws: np.ndarray, realized: float) -> dict[str, Any]:
    quantiles = np.quantile(draws, QUANTILE_LEVELS, method="inverted_cdf")
    scored = [quantiles[QUANTILE_LEVELS.index(level)] for level in ECI_QUANTILE_LEVELS]
    return {
        "quantiles": [float(value) for value in quantiles],
        "lowest": float(draws.min()),
        "highest": float(draws.max()),
        # Probability integral transform: the share of draws at or below the
        # outcome.
        "pit": float(np.mean(draws <= realized)),
        "crps": crps(draws, realized),
        "pinball_loss": float(
            np.mean(pinball_losses(realized, np.asarray(scored), ECI_QUANTILE_LEVELS))
        ),
        "mean": float(draws.mean()),
        "sd": float(draws.std()),
    }


def _difference_se(
    differences: np.ndarray, case_origins: np.ndarray, block: int, seed: int
) -> float | None:
    """Standard error of a mean paired score difference, by a circular
    moving-block bootstrap over origins: a block keeps the overlapping cases
    of consecutive origins together. None when the origins hold fewer than
    two blocks, which cannot show how much blocks differ."""
    origins = np.unique(case_origins)
    count = len(origins)
    if count < 2 * block:
        return None
    position = np.searchsorted(origins, case_origins)
    totals = np.bincount(position, weights=differences, minlength=count)
    cases = np.bincount(position, minlength=count)
    rng = np.random.default_rng([seed, 1])
    starts = rng.integers(count, size=(BOOTSTRAP_REPLICATES, -(-count // block)))
    chosen = (starts[:, :, None] + np.arange(block)) % count
    chosen = chosen.reshape(BOOTSTRAP_REPLICATES, -1)[:, :count]
    means = totals[chosen].sum(axis=1) / cases[chosen].sum(axis=1)
    return float(np.std(means, ddof=1))


def _joint_score(levels: np.ndarray, realized: np.ndarray) -> dict[str, float]:
    """A joint sample of the labs at one date (draws × labs) against where
    they stood."""
    leading = levels >= levels.max(axis=1, keepdims=True) - 1e-9
    chance = (leading / leading.sum(axis=1, keepdims=True)).mean(axis=0)
    # The energy score, the CRPS of a vector: E‖X − y‖ − ½·E‖X − X′‖, the
    # second mean over consecutive draws.
    apart = np.linalg.norm(levels - np.roll(levels, 1, axis=0), axis=1).mean()
    return {
        "energy_score": float(
            np.linalg.norm(levels - realized, axis=1).mean() - apart / 2
        ),
        "leader_probability": float(chance[int(np.argmax(realized))]),
    }


def summarize_joint(
    cases: Sequence[dict[str, Any]], names: Sequence[str]
) -> dict[str, dict[str, Any]]:
    """Each joint candidate's scores of the labs together over ``cases``."""
    horizon = np.asarray([case["horizon_months"] for case in cases])
    summary = {}
    for name in names:
        energy = np.asarray([case["scores"][name]["energy_score"] for case in cases])
        chance = np.asarray(
            [case["scores"][name]["leader_probability"] for case in cases]
        )
        summary[name] = {
            "cases": len(cases),
            "mean_energy_score": float(energy.mean()),
            "mean_energy_score_by_horizon": {
                str(months): float(energy[horizon == months].mean())
                for months in sorted(set(horizon.tolist()))
            },
            "mean_leader_probability": float(chance.mean()),
            # The lab that came to lead was in the lead in no draw.
            "share_leader_without_a_draw": float(np.mean(chance == 0)),
        }
    return summary


def summarize(
    cases: Sequence[dict[str, Any]], names: Sequence[str], seed: int
) -> dict[str, dict[str, Any]]:
    """Each candidate's scores over ``cases``; errors are forecast less outcome."""
    realized = np.asarray([case["realized"] for case in cases])
    horizon = np.asarray([case["horizon_months"] for case in cases])
    case_origins = np.asarray([case["origin_index"] for case in cases])
    baseline = np.asarray([case["scores"][BASELINE]["crps"] for case in cases])
    summary = {}
    for name in names:
        scores = [case["scores"][name] for case in cases]
        quantiles = np.asarray([row["quantiles"] for row in scores])
        losses = np.asarray([row["crps"] for row in scores])
        mean_error = np.asarray([row["mean"] for row in scores]) - realized
        variance = np.asarray([row["sd"] for row in scores]) ** 2
        by_horizon = {
            str(months): horizon == months for months in sorted(set(horizon.tolist()))
        }
        summary[name] = {
            "cases": len(cases),
            "mean_crps": float(losses.mean()),
            "mean_crps_by_horizon": {
                key: float(losses[mask].mean()) for key, mask in by_horizon.items()
            },
            "crps_difference_vs_current": float((losses - baseline).mean()),
            "crps_difference_se": 0.0
            if name == BASELINE
            else _difference_se(
                losses - baseline, case_origins, max(HORIZONS_MONTHS), seed
            ),
            "mean_pinball_loss": float(
                np.mean([row["pinball_loss"] for row in scores])
            ),
            "central_coverage": {
                nominal: float(
                    np.mean(
                        (quantiles[:, low] - 1e-9 <= realized)
                        & (realized <= quantiles[:, high] + 1e-9)
                    )
                )
                for nominal, (low, high) in CENTRAL_INTERVALS.items()
            },
            "share_below_p5": float(np.mean(realized < quantiles[:, 1] - 1e-9)),
            "share_above_p95": float(np.mean(realized > quantiles[:, 7] + 1e-9)),
            # Outcomes below or above every draw: where a law's sample ends,
            # it gave the outcome no chance.
            "share_below_every_draw": float(
                np.mean(realized < [row["lowest"] - 1e-9 for row in scores])
            ),
            "share_above_every_draw": float(
                np.mean(realized > [row["highest"] + 1e-9 for row in scores])
            ),
            "median_error_by_horizon": {
                key: float((quantiles[mask, 4] - realized[mask]).mean())
                for key, mask in by_horizon.items()
            },
            "central_90_width_by_horizon": {
                key: float((quantiles[mask, 7] - quantiles[mask, 1]).mean())
                for key, mask in by_horizon.items()
            },
            # Root mean predictive variance over the root mean squared error
            # of the predictive mean: above one, the law is wider than its
            # errors on these cases.
            "spread_to_error_by_horizon": {
                key: float(
                    np.sqrt(variance[mask].mean() / np.mean(mean_error[mask] ** 2))
                )
                if np.any(mean_error[mask] != 0)
                else None
                for key, mask in by_horizon.items()
            },
        }
        if "unchanged" in scores[0]:
            # A lab that set no record by the target: the law's chance of it
            # and how often it happened.
            chance = np.asarray([row["unchanged"] for row in scores])
            stayed = np.asarray([case["unchanged"] for case in cases])
            summary[name]["unchanged_probability_by_horizon"] = {
                key: float(chance[mask].mean()) for key, mask in by_horizon.items()
            }
            summary[name]["unchanged_share_by_horizon"] = {
                key: float(stayed[mask].mean()) for key, mask in by_horizon.items()
            }
    return summary


def backtest(
    forecast: PublicFrontierForecast,
    *,
    first_origin: datetime | None = None,
    frontier_start: datetime | None = None,
    forecast_dates: Sequence[datetime] = (),
    n_draws: int = 20000,
    seed: int = 0,
) -> dict[str, Any]:
    """Score every candidate law at every origin and forecast from as-of."""
    if n_draws < 100:
        raise ValueError("the backtest requires at least 100 draws per origin")
    window = forecast.as_of - forecast.trend_window_start
    first_release = min(row.available_at for row in forecast.releases)
    full_window = (first_release + window).replace(
        day=1, hour=0, minute=0, second=0, microsecond=0
    )
    if full_window < first_release + window:
        full_window = _add_months(full_window, 1)
    origin = full_window if first_origin is None else first_origin
    if origin.day != 1:
        raise ValueError("the first origin must be a month start")
    joint = joint_laws()
    alone = frontier_laws()
    names = [*joint, *alone]
    lab_records = {
        row.lab_id: _records(
            [release for release in forecast.releases if release.lab_id == row.lab_id]
        )
        for row in forecast.coordinates
    }
    cases: list[dict[str, Any]] = []
    # Each lab's own frontier, its distance below the public frontier, and
    # the labs' average.
    lab_cases: dict[str, list[dict[str, Any]]] = {
        "level": [],
        "behind": [],
        "average": [],
    }
    joint_cases: list[dict[str, Any]] = []
    origins: list[datetime] = []
    while _add_months(origin, HORIZONS_MONTHS[0]) <= forecast.as_of:
        horizons = [
            months
            for months in HORIZONS_MONTHS
            if _add_months(origin, months) <= forecast.as_of
        ]
        targets = [_add_months(origin, months) for months in horizons]
        state = origin_state(forecast, origin, targets, frontier_start)
        paths, sampled = {}, {}
        for name in names:
            # Every candidate reads the same generator state at an origin.
            rng = np.random.default_rng([seed, len(origins)])
            try:
                if name in joint:
                    paths[name] = joint[name](state, rng, n_draws)
                    sampled[name] = paths[name].max(axis=1)
                else:
                    sampled[name] = alone[name](state, rng, n_draws)
            except NotEnoughHistory as exc:
                raise ValueError(
                    f"{name} cannot be fitted at {origin.date()}: {exc}; "
                    "choose a later first origin"
                ) from exc
        levels = [lab.level for lab in state.labs]
        for column, (months, target) in enumerate(zip(horizons, targets)):
            realized = max(
                row.value for row in forecast.releases if row.available_at <= target
            )
            case = {
                "origin": origin.date().isoformat(),
                "origin_index": len(origins),
                "horizon_months": months,
            }
            cases.append(
                {
                    **case,
                    "frontier_at_origin": state.frontier.level,
                    "realized": realized,
                    "scores": {
                        name: _score(draws[:, column], realized)
                        for name, draws in sampled.items()
                    },
                }
            )
            reached = np.asarray(
                [_level(lab_records[lab], target) for lab in state.lab_ids]
            )
            labs_at = {name: rows[:, :, column] for name, rows in paths.items()}
            for index, lab in enumerate(state.lab_ids):
                lab_case = {**case, "lab_id": lab, "level_at_origin": levels[index]}
                lab_cases["level"].append(
                    {
                        **lab_case,
                        "realized": float(reached[index]),
                        "unchanged": bool(reached[index] <= levels[index]),
                        "scores": {
                            name: {
                                **_score(rows[:, index], reached[index]),
                                "unchanged": float(
                                    np.mean(rows[:, index] <= levels[index] + 1e-9)
                                ),
                            }
                            for name, rows in labs_at.items()
                        },
                    }
                )
                lab_cases["behind"].append(
                    {
                        **lab_case,
                        "realized": float(realized - reached[index]),
                        "scores": {
                            name: _score(
                                rows.max(axis=1) - rows[:, index],
                                realized - reached[index],
                            )
                            for name, rows in labs_at.items()
                        },
                    }
                )
            lab_cases["average"].append(
                {
                    **case,
                    "realized": float(reached.mean()),
                    "scores": {
                        name: _score(rows.mean(axis=1), reached.mean())
                        for name, rows in labs_at.items()
                    },
                }
            )
            joint_cases.append(
                {
                    **case,
                    "leader": state.lab_ids[int(np.argmax(reached))],
                    "scores": {
                        name: _joint_score(rows, reached)
                        for name, rows in labs_at.items()
                    },
                }
            )
        origins.append(origin)
        origin = _add_months(origin, 1)
    if not cases:
        raise ValueError(
            "the backtest needs an origin with a horizon resolved by as-of"
        )
    split = sum(at < full_window for at in origins)

    def periods(rows: Sequence[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
        parts = {
            "all": list(rows),
            "short_history": [row for row in rows if row["origin_index"] < split],
            "full_window": [row for row in rows if row["origin_index"] >= split],
        }
        return {period: part for period, part in parts.items() if part}

    dates = sorted(forecast_dates) or [
        _add_months(forecast.as_of, months) for months in HORIZONS_MONTHS
    ]
    if dates[0] <= forecast.as_of:
        raise ValueError("forecast dates must follow the forecast's as-of date")
    state = origin_state(forecast, forecast.as_of, dates, frontier_start)
    gains, lab_forecasts = {}, {}
    levels = np.asarray([lab.level for lab in state.labs])
    for name in names:
        rng = np.random.default_rng([seed, 2])
        if name not in joint:
            gains[name] = (
                alone[name](state, rng, n_draws * FORECAST_DRAW_FACTOR)
                - state.frontier.level
            )
            continue
        rows = joint[name](state, rng, n_draws * FORECAST_DRAW_FACTOR)
        highest = rows.max(axis=1, keepdims=True)
        gains[name] = highest[:, 0] - state.frontier.level
        leading = rows >= highest - 1e-9
        quantiles = np.quantile(rows, QUANTILE_LEVELS, axis=0, method="inverted_cdf")
        chances = {
            "unchanged_probability": np.mean(rows <= levels[:, None] + 1e-9, axis=0),
            "leader_probability": np.mean(
                leading / leading.sum(axis=1, keepdims=True), axis=0
            ),
            "level_mean": rows.mean(axis=0),
        }
        lab_forecasts[name] = {
            lab: {
                "level_quantiles": [
                    [float(value) for value in row] for row in quantiles[:, index].T
                ],
                **{
                    key: [float(value) for value in values[index]]
                    for key, values in chances.items()
                },
            }
            for index, lab in enumerate(state.lab_ids)
        }
    return {
        "forecast_sha256": forecast.digest(),
        "as_of": forecast.as_of.isoformat(),
        "trend_window_days": window.days,
        "horizons_months": list(HORIZONS_MONTHS),
        "quantile_levels": list(QUANTILE_LEVELS),
        "pinball_levels": list(ECI_QUANTILE_LEVELS),
        "n_draws": n_draws,
        "seed": seed,
        "frontier_start": frontier_start.date().isoformat() if frontier_start else None,
        "origins": [at.date().isoformat() for at in origins],
        "first_full_window_origin": full_window.date().isoformat(),
        "bootstrap_block_origins": max(HORIZONS_MONTHS),
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "candidates": {
            period: summarize(rows, names, seed)
            for period, rows in periods(cases).items()
        },
        "cases": cases,
        "labs": {
            "candidates": {
                target: {
                    period: summarize(part, list(joint), seed)
                    for period, part in periods(rows).items()
                }
                for target, rows in lab_cases.items()
            },
            "joint": {
                period: summarize_joint(part, list(joint))
                for period, part in periods(joint_cases).items()
            },
            "cases": {**lab_cases, "joint": joint_cases},
        },
        "as_of_forecast": {
            "frontier": state.frontier.level,
            "trend_rate": state.posterior.rate_location,
            "frontier_window": {
                "records": state.frontier.jumps,
                "gain": state.frontier.gain,
                "years": state.frontier.years,
            },
            "lab_windows": {
                "records": sum(lab.jumps for lab in state.labs),
                "gain": sum(lab.gain for lab in state.labs),
                "lab_years": sum(lab.years for lab in state.labs),
            },
            "labs": {
                lab: {
                    "level": window.level,
                    "records": window.jumps,
                    "years": window.years,
                    "shortfalls": [float(value) for value in standing.shortfalls],
                    "lead_share": standing.lead_share,
                    "mean_distance": float(
                        np.average(standing.distances, weights=standing.years)
                    )
                    if standing.years.sum()
                    else None,
                }
                for lab, window, standing in zip(
                    state.lab_ids, state.labs, state.standings
                )
            },
            "dates": [at.date().isoformat() for at in dates],
            "elapsed_years": [float(value) for value in state.elapsed],
            "n_draws": n_draws * FORECAST_DRAW_FACTOR,
            "gain_quantiles": {
                name: [
                    [float(value) for value in row]
                    for row in np.quantile(
                        draws, QUANTILE_LEVELS, axis=0, method="inverted_cdf"
                    ).T
                ]
                for name, draws in gains.items()
            },
            "gain_mean": {
                name: [float(value) for value in draws.mean(axis=0)]
                for name, draws in gains.items()
            },
            "lab_forecasts": lab_forecasts,
        },
        "limitations": list(LIMITATIONS),
    }


def _date(text: str) -> datetime:
    return datetime.fromisoformat(text).replace(tzinfo=UTC)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "forecast", type=Path, help="public-frontier forecast JSON with its releases"
    )
    parser.add_argument(
        "output", type=Path, help="new file for the backtest JSON; it must not exist"
    )
    parser.add_argument(
        "--first-origin",
        type=_date,
        help="first month-start origin (default: the first with a full trend window)",
    )
    parser.add_argument(
        "--frontier-start",
        type=_date,
        help="date of the first release in the public frontier's record series",
    )
    parser.add_argument(
        "--forecast-date",
        type=_date,
        action="append",
        default=[],
        help="date to forecast from as-of; repeat it (default: the scored horizons)",
    )
    parser.add_argument("--draws", type=int, default=20000, help="draws per origin")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    try:
        if args.output.exists():
            raise ValueError(f"{args.output} exists; the backtest needs a new file")
        result = backtest(
            PublicFrontierForecast.model_validate_json(args.forecast.read_bytes()),
            first_origin=args.first_origin,
            frontier_start=args.frontier_start,
            forecast_dates=args.forecast_date,
            n_draws=args.draws,
            seed=args.seed,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    except (ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    overall = result["candidates"]["all"]
    labs = result["labs"]["candidates"]["level"]["all"]
    print(
        json.dumps(
            {
                "output": str(args.output),
                "scored_cases": len(result["cases"]),
                "mean_crps": {name: row["mean_crps"] for name, row in overall.items()},
                "central_90_coverage": {
                    name: row["central_coverage"]["90"] for name, row in overall.items()
                },
                "scored_lab_cases": len(result["labs"]["cases"]["level"]),
                "lab_mean_crps": {name: row["mean_crps"] for name, row in labs.items()},
                "lab_central_90_coverage": {
                    name: row["central_coverage"]["90"] for name, row in labs.items()
                },
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
