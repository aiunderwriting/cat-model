"""Backtest alternative forecast laws of the public frontier.

A maintainer check of how the public-frontier forecast moves around its trend
(methodology.md, "Observable capability conditioning"). At each month-start
origin every candidate law is fitted to the releases available then, over a
trend window of the forecast's length, and its sampled public frontier at 3,
6 and 12 months is scored against the frontier the releases later reached.
It writes every candidate's scores, each scored case and the candidates'
forecasts from the forecast's own as-of date to a new file, and prints each
candidate's mean CRPS and the share of outcomes inside its central 90%
interval.

The candidates:

- ``current``: the forecast's law. Every lab's path is a line from its
  observed frontier at the pooled trend rate times its own log-logistic pace,
  and the public frontier is the highest lab. ``current_pace_shape_3`` and
  ``current_pace_shape_8`` are the same law at the comparison pace shapes,
  ``trend_only`` holds every pace at one and ``no_progress`` is persistence.
- ``current_shared_pace``: the forecast's law with every lab's rate times one
  shared lognormal factor of median one (log-scale SD 0.3).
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
- ``lab_records``: the same record process for each lab, with ``n``, ``G``
  and ``W`` summed over the labs (``W`` in lab-years) and the window's own
  cadence. Labs are independent given θ and the public frontier is the
  highest lab. ``lab_records_trend_pace`` takes its cadence from the pooled
  trend rate, and ``lab_records_jump_shape_2`` has ``k = 2``.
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
LIMITATIONS = (
    "Scores use the authored retrospective current-scale releases; refitted scales and release-date proxies are not historical score vintages.",
    "Monthly origins and overlapping horizons make scored cases serially dependent; their count overstates independent evidence, and a score difference within about two bootstrap standard errors is no evidence.",
    "A law fitted to a smooth history scores best on it: sharper intervals lower the CRPS until outcomes leave them, so the scores cannot reward probability a law gives to a change of pace that did not happen.",
    "The window length, the rate prior and the benchmark errors are reused at every origin; values set with knowledge of later releases leak information into earlier origins.",
    "A lab without a release at an origin is absent from that forecast but counts in the realized frontier once it releases.",
    "The target is the public frontier at each horizon, not a policy-period average or a loss.",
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
class Origin:
    """What every candidate law is fitted to at one origin."""

    posterior: PublicTrendPosterior
    anchors: np.ndarray
    pace_shape: float
    pace_cap: float
    frontier: RecordWindow
    labs: tuple[RecordWindow, ...]
    # The frontier's window records as (years from the origin, score) rows.
    frontier_points: np.ndarray
    # The frontier's gain in each whole month of the window, oldest first.
    monthly_gains: np.ndarray
    # Years from the origin to each target, ascending.
    elapsed: np.ndarray


type Law = Callable[[Origin, np.random.Generator, int], np.ndarray]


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


def origin_state(
    forecast: PublicFrontierForecast,
    origin: datetime,
    targets: Sequence[datetime],
    frontier_start: datetime | None = None,
) -> Origin:
    """The fitted trend and the record windows of the releases available at
    ``origin``, over a trend window of the forecast's length."""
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
    return Origin(
        posterior=posterior,
        anchors=np.asarray([posterior.labs[lab].as_of_value for lab in lab_ids]),
        pace_shape=historical.pace_shape,
        pace_cap=historical.pace_cap,
        frontier=_window(series, start, origin),
        labs=tuple(
            _window(
                _records([row for row in historical.releases if row.lab_id == lab]),
                start,
                origin,
            )
            for lab in lab_ids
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


def _current(
    shape: float | None,
    *,
    pace_one: bool = False,
    shared_log_sd: float = 0.0,
    frontier_only: bool = False,
) -> Law:
    """The forecast's law at a pace shape (its own when ``shape`` is None),
    for every lab or, with ``frontier_only``, for one line from the frontier.

    Every variant draws the trend rate first and then the paces, so variants
    scored from equal generators share them.
    """

    def law(origin: Origin, rng: np.random.Generator, draws: int) -> np.ndarray:
        anchors = (
            np.asarray([origin.frontier.level]) if frontier_only else origin.anchors
        )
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
        paths = anchors[:, None] + (rates * pace)[:, :, None] * origin.elapsed
        return paths.max(axis=1)

    return law


def _no_progress(origin: Origin, rng: np.random.Generator, draws: int) -> np.ndarray:
    return np.full((draws, len(origin.elapsed)), origin.frontier.level)


def _gamma_process(
    rng: np.random.Generator, shape_rate: np.ndarray, elapsed: np.ndarray
) -> np.ndarray:
    """A unit-scale gamma process at ``elapsed``: each draw's independent
    Gamma(shape_rate·Δt) increments over the consecutive intervals, cumulated."""
    steps = np.diff(elapsed, prepend=0.0)
    return np.cumsum(rng.standard_gamma(shape_rate[:, None] * steps), axis=1)


def _record_process(
    series: Literal["frontier", "labs"],
    pace: Literal["trend", "own"],
    jump_shape: float = 1.0,
) -> Law:
    """The record process of the module docstring on the public frontier's
    own records, or on each lab's with pooled jump scale and cadence."""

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
        levels = [
            window.level
            + scale * _gamma_process(rng, jump_shape * cadence, origin.elapsed)
            for window in windows
        ]
        return np.max(levels, axis=0)

    return law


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


def candidate_laws() -> dict[str, Law]:
    return {
        BASELINE: _current(None),
        **{
            f"current_pace_shape_{shape:g}": _current(shape)
            for shape in sorted(PACE_SHAPE_ALTERNATIVES.values())
        },
        "current_shared_pace": _current(None, shared_log_sd=SHARED_PACE_LOG_SD),
        "trend_only": _current(None, pace_one=True),
        "no_progress": _no_progress,
        "frontier_pace": _current(None, frontier_only=True),
        "frontier_records": _record_process("frontier", "trend"),
        "frontier_records_own_pace": _record_process("frontier", "own"),
        "frontier_records_jump_shape_2": _record_process("frontier", "trend", 2.0),
        "lab_records": _record_process("labs", "own"),
        "lab_records_trend_pace": _record_process("labs", "trend"),
        "lab_records_jump_shape_2": _record_process("labs", "own", 2.0),
        "frontier_line": _frontier_line,
        "frontier_random_walk": _frontier_random_walk,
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
    laws = candidate_laws()
    cases: list[dict[str, Any]] = []
    origins: list[datetime] = []
    while _add_months(origin, HORIZONS_MONTHS[0]) <= forecast.as_of:
        horizons = [
            months
            for months in HORIZONS_MONTHS
            if _add_months(origin, months) <= forecast.as_of
        ]
        targets = [_add_months(origin, months) for months in horizons]
        state = origin_state(forecast, origin, targets, frontier_start)
        sampled = {}
        for name, law in laws.items():
            # Every candidate reads the same generator state at an origin.
            rng = np.random.default_rng([seed, len(origins)])
            try:
                sampled[name] = law(state, rng, n_draws)
            except NotEnoughHistory as exc:
                raise ValueError(
                    f"{name} cannot be fitted at {origin.date()}: {exc}; "
                    "choose a later first origin"
                ) from exc
        for column, (months, target) in enumerate(zip(horizons, targets)):
            realized = max(
                row.value for row in forecast.releases if row.available_at <= target
            )
            cases.append(
                {
                    "origin": origin.date().isoformat(),
                    "origin_index": len(origins),
                    "horizon_months": months,
                    "frontier_at_origin": state.frontier.level,
                    "realized": realized,
                    "scores": {
                        name: _score(draws[:, column], realized)
                        for name, draws in sampled.items()
                    },
                }
            )
        origins.append(origin)
        origin = _add_months(origin, 1)
    if not cases:
        raise ValueError(
            "the backtest needs an origin with a horizon resolved by as-of"
        )
    names = list(laws)
    split = sum(at < full_window for at in origins)
    periods = {
        "all": cases,
        "short_history": [case for case in cases if case["origin_index"] < split],
        "full_window": [case for case in cases if case["origin_index"] >= split],
    }
    dates = sorted(forecast_dates) or [
        _add_months(forecast.as_of, months) for months in HORIZONS_MONTHS
    ]
    if dates[0] <= forecast.as_of:
        raise ValueError("forecast dates must follow the forecast's as-of date")
    state = origin_state(forecast, forecast.as_of, dates, frontier_start)
    gains = {
        name: law(
            state, np.random.default_rng([seed, 2]), n_draws * FORECAST_DRAW_FACTOR
        )
        - state.frontier.level
        for name, law in laws.items()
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
            for period, rows in periods.items()
            if rows
        },
        "cases": cases,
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
    print(
        json.dumps(
            {
                "output": str(args.output),
                "scored_cases": len(result["cases"]),
                "mean_crps": {name: row["mean_crps"] for name, row in overall.items()},
                "central_90_coverage": {
                    name: row["central_coverage"]["90"] for name, row in overall.items()
                },
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
