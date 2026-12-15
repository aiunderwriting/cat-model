"""Size the chain decomposition experiment and map where a chain count helps.

docs/chain-decomposition-experiment.md designs an experiment that scores a
respondent's direct count, its event-chain count and their pool
(``FREQ-CHAIN-POOL``) against known outcomes. This script holds the
experiment's estimators and the offline calculations behind that design. It
calls no provider and reads no collected answer, so its numbers describe the
design, not any respondent.

- ``benchmark`` reads the committed calibration seeds and resolutions: how far
  two mechanical forecasters miss each resolved count, the seeds' count
  dispersion, and the nested seed pairs whose one-stage chain already
  resolves.
- ``regimes`` passes synthetic respondents with stated error sizes through the
  production chain law (``chain_count_law``) and pool (``pooled_count``) and
  reports each route's error against the true expected count.
- ``power`` simulates the experiment at several sizes and reports how
  precisely it estimates the chain weight.

Each command prints a Markdown report, or writes it to the new file
``--output``.

    uv run --frozen python scripts/chain_decomposition_design.py benchmark
    uv run --frozen python scripts/chain_decomposition_design.py regimes
    uv run --frozen python scripts/chain_decomposition_design.py power
"""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from catmodel.linear_algebra_threads import use_one_linear_algebra_thread

# Before NumPy loads: this process takes the one linear-algebra thread every
# catmodel command runs with.
use_one_linear_algebra_thread()

import numpy as np  # noqa: E402
from scipy.special import expit, logit, ndtri  # noqa: E402

from catmodel.calibration.respondent_spread import seed_dispersions  # noqa: E402
from catmodel.contracts.elicitation import QUANTILES, Quantiles  # noqa: E402
from catmodel.contracts.respondent_calibration import (  # noqa: E402
    CalibrationSeed,
    load_calibration_seeds,
    load_seed_resolutions,
)
from catmodel.elicitation.chain_law import (  # noqa: E402
    CHAIN_POOL_WEIGHT,
    chain_count_law,
    pooled_count,
)
from catmodel.resources import data_path  # noqa: E402

QUANTILE_SCORES = ndtri(np.asarray([0.05, 0.25, 0.5, 0.75, 0.95]))
"""Normal scores of the five elicited quantiles, in ``QUANTILES`` order."""

INTERVAL = (0.05, 0.95)
"""Percentiles of every reported bootstrap interval, as in the respondent
spread fit."""

POOL_BEATS_DIRECT = 0.25
POOL_BEATS_CHAIN = 0.75
"""The equal-weight pool has a lower mean squared log error than the direct
count alone when the least-squares chain weight is above 0.25, and lower than
the chain count alone when it is below 0.75 (``ChainCredence``)."""


def log_error(median: np.ndarray | float, outcome: np.ndarray | float) -> np.ndarray:
    """The log of a count law's median over the resolved count, each plus one
    half so that a zero is finite."""
    return np.log(np.asarray(median, dtype=float) + 0.5) - np.log(
        np.asarray(outcome, dtype=float) + 0.5
    )


@dataclass(frozen=True)
class ChainCredence:
    """How much of the gap between a chain and a direct median the outcome
    follows, from the two medians' log errors against the same outcomes.

    With ``gap = chain - direct``, the pool of weight ``w`` on the chain has
    the log error ``direct + w * gap``. ``weight`` minimizes its mean square:
    ``-mean(direct * gap) / mean(gap**2)``, the slope through the origin of
    ``ln(outcome / direct median)`` on ``ln(chain median / direct median)``.
    Zero means the chain's disagreement carries no information about the
    outcome, one that the chain is right, and ``CHAIN_POOL_WEIGHT`` is what
    the model assumes. The outcome's own noise enters both errors alike and
    cancels from ``gap``, so it adds variance to the estimate and no bias.

    The mean squared errors obey ``direct_mse - pool_mse(w) = disagreement *
    (2 * w * weight - w**2)``: the pool at one half beats the direct count
    when ``weight`` is above one quarter and beats the chain count when it is
    below three quarters.
    """

    weight: float
    disagreement: float
    direct_mse: float
    chain_mse: float
    pool_mse: float
    correlation: float


def chain_credence(
    direct: np.ndarray, chain: np.ndarray, pool_weight: float = CHAIN_POOL_WEIGHT
) -> ChainCredence:
    """The chain credence of paired log errors, one pair per question.

    ``weight`` is NaN where the two medians never differ: no pool weight
    changes the pooled count, so none is identified.
    """
    direct = np.asarray(direct, dtype=float)
    chain = np.asarray(chain, dtype=float)
    if direct.shape != chain.shape or direct.ndim != 1 or direct.size == 0:
        raise ValueError("chain credence needs one direct and one chain error each")
    gap = chain - direct
    disagreement = float(np.mean(gap**2))
    weight = (
        math.nan if disagreement == 0 else float(-np.mean(direct * gap) / disagreement)
    )
    direct_mse = float(np.mean(direct**2))
    chain_mse = float(np.mean(chain**2))
    spread = math.sqrt(direct_mse * chain_mse)
    return ChainCredence(
        weight=weight,
        disagreement=disagreement,
        direct_mse=direct_mse,
        chain_mse=chain_mse,
        pool_mse=float(np.mean((direct + pool_weight * gap) ** 2)),
        correlation=(
            math.nan if spread == 0 else float(np.mean(direct * chain) / spread)
        ),
    )


def bootstrap_weights(
    direct: np.ndarray,
    chain: np.ndarray,
    blocks: Sequence[str],
    rng: np.random.Generator,
    replicates: int,
) -> np.ndarray:
    """The chain weight of ``replicates`` resamples of whole blocks, drawn with
    replacement: questions that share a source move together, as in the
    respondent spread fit. A resample whose medians never differ gives NaN.

    The weight is a ratio of sums over questions, so each resample adds its
    blocks' sums.
    """
    direct = np.asarray(direct, dtype=float)
    gap = np.asarray(chain, dtype=float) - direct
    if not direct.shape == gap.shape == (len(blocks),):
        raise ValueError("every question has one direct error, chain error and block")
    labels = sorted(set(blocks))
    row = np.asarray([labels.index(block) for block in blocks], dtype=np.intp)
    cross = np.bincount(row, weights=direct * gap, minlength=len(labels))
    square = np.bincount(row, weights=gap**2, minlength=len(labels))
    drawn = rng.integers(0, len(labels), size=(replicates, len(labels)))
    squares = square[drawn].sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(squares > 0, -cross[drawn].sum(axis=1) / squares, math.nan)


def interval(values: np.ndarray) -> tuple[float, float]:
    """The ``INTERVAL`` percentiles of the finite ``values``."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return math.nan, math.nan
    low, high = np.quantile(finite, INTERVAL)
    return float(low), float(high)


# Synthetic respondents through the production chain law and pool.


def lognormal_law(median: float, sd: float) -> Quantiles:
    """Five quantiles of a count whose log is normal about ``ln(median)``."""
    values = median * np.exp(sd * QUANTILE_SCORES)
    return Quantiles(
        **dict(zip(QUANTILES, (float(row) for row in values), strict=True))
    )


def logit_normal_law(median: float, sd: float) -> Quantiles:
    """Five quantiles of a probability whose logit is normal about
    ``logit(median)``."""
    values = expit(logit(median) + sd * QUANTILE_SCORES)
    return Quantiles(
        **dict(zip(QUANTILES, (float(row) for row in values), strict=True))
    )


@dataclass(frozen=True)
class Regime:
    """One kind of synthetic respondent.

    ``stages`` counts the chain's probabilities, the terminal one included.
    ``direct_sd`` is the standard deviation of the direct median's log error.
    ``component_sd`` is that of each chain judgment's error: the opportunity
    rate's on the log scale and each stage probability's on the logit scale.
    ``shared`` is the correlation of the direct error with the rate error, and
    ``coupled`` that between any two stage errors. ``shading`` is added to
    every stage's logit median: a negative value shades each stage down.
    ``overconfidence`` divides each error's standard deviation to give the
    standard deviation the respondent states, so 1 is a calibrated respondent
    and 2 one whose stated intervals are half as wide as its errors.
    """

    label: str
    stages: int
    direct_sd: float
    component_sd: float
    shared: float = 0.0
    coupled: float = 0.0
    shading: float = 0.0
    overconfidence: float = 1.0


ROUTES = ("direct", "chain", "pool")

REGIMES = (
    Regime("Informed direct", 1, 0.4, 0.4),
    Regime("Informed direct", 2, 0.4, 0.4),
    Regime("Informed direct", 3, 0.4, 0.4),
    Regime("Uninformed direct", 1, 1.2, 0.6),
    Regime("Uninformed direct", 2, 1.2, 0.6),
    Regime("Uninformed direct", 3, 1.2, 0.6),
    Regime("Uninformed direct", 4, 1.2, 0.6),
    Regime("Uninformed direct, shared level", 2, 1.2, 0.6, shared=0.8),
    Regime("Uninformed direct, coupled stages", 3, 1.2, 0.6, coupled=0.6),
    Regime("Uninformed direct, shaded stages", 3, 1.2, 0.6, shading=-0.4),
    Regime("Uninformed direct, overconfident", 2, 1.2, 0.6, overconfidence=2.0),
)
"""The regimes ``regimes`` reports. A direct error of 0.4 is about what a
mechanical forecaster makes with the target's own history (``benchmark``);
1.2 is a miss by a factor of 3.3, a stipulated stand-in for a target with no
history. None is a measurement of any respondent."""

BASE_COUNT = 13.0
"""The synthetic chain's stipulated base count: the weeks of one quarter."""


@dataclass(frozen=True)
class RegimeResult:
    """One regime's errors against the true expected count, by route.

    ``rmse`` is the root mean squared log error of the route's median,
    ``bias`` its mean log error and ``coverage`` the share of draws whose p5
    to p95 holds the truth.
    """

    regime: Regime
    draws: int
    rmse: dict[str, float]
    bias: dict[str, float]
    coverage: dict[str, float]
    credence: ChainCredence


def regime_errors(
    regime: Regime, draws: int, rng: np.random.Generator
) -> dict[str, np.ndarray]:
    """Each route's median log error and interval hit against the true
    expected count, over ``draws`` synthetic questions."""
    if regime.stages < 1:
        raise ValueError("a chain has at least its terminal stage")
    errors = {route: np.empty(draws) for route in ROUTES}
    hits = {route: np.empty(draws) for route in ROUTES}
    stated_direct = regime.direct_sd / regime.overconfidence
    stated_component = regime.component_sd / regime.overconfidence
    for draw in range(draws):
        rate = float(np.exp(rng.normal(math.log(20.0), 1.0)))
        probabilities = expit(rng.normal(logit(0.15), 0.8, size=regime.stages))
        truth = BASE_COUNT * rate * float(np.prod(probabilities))
        level, own, stage_factor = rng.normal(size=3)
        direct_score = level
        rate_score = regime.shared * level + math.sqrt(1 - regime.shared**2) * own
        stage_scores = math.sqrt(regime.coupled) * stage_factor + math.sqrt(
            1 - regime.coupled
        ) * rng.normal(size=regime.stages)
        direct = lognormal_law(
            truth * math.exp(regime.direct_sd * direct_score), stated_direct
        )
        chain = chain_count_law(
            BASE_COUNT,
            lognormal_law(
                rate * math.exp(regime.component_sd * rate_score), stated_component
            ),
            [
                logit_normal_law(
                    float(
                        expit(
                            logit(probability)
                            + regime.shading
                            + regime.component_sd * score
                        )
                    ),
                    stated_component,
                )
                for probability, score in zip(probabilities, stage_scores, strict=True)
            ],
        )
        laws = {"direct": direct, "chain": chain, "pool": pooled_count(direct, chain)}
        for route, law in laws.items():
            errors[route][draw] = math.log(law.p50 / truth)
            hits[route][draw] = law.p5 <= truth <= law.p95
    return {
        **{f"error:{route}": errors[route] for route in ROUTES},
        **{f"hit:{route}": hits[route] for route in ROUTES},
    }


def simulate_regime(
    regime: Regime, draws: int, rng: np.random.Generator
) -> RegimeResult:
    values = regime_errors(regime, draws, rng)
    return RegimeResult(
        regime=regime,
        draws=draws,
        rmse={
            route: float(np.sqrt(np.mean(values[f"error:{route}"] ** 2)))
            for route in ROUTES
        },
        bias={route: float(np.mean(values[f"error:{route}"])) for route in ROUTES},
        coverage={route: float(np.mean(values[f"hit:{route}"])) for route in ROUTES},
        credence=chain_credence(values["error:direct"], values["error:chain"]),
    )


# The experiment's precision at a given size.


@dataclass(frozen=True)
class Truth:
    """The joint law of one question's direct and chain log errors: their
    standard deviations, correlation and means."""

    label: str
    direct_sd: float
    chain_sd: float
    correlation: float
    direct_bias: float = 0.0
    chain_bias: float = 0.0

    @property
    def weight(self) -> float:
        """The least-squares chain weight this law implies."""
        cross = (
            self.correlation * self.direct_sd * self.chain_sd
            + self.direct_bias * self.chain_bias
        )
        direct = self.direct_sd**2 + self.direct_bias**2
        chain = self.chain_sd**2 + self.chain_bias**2
        return (direct - cross) / (direct + chain - 2 * cross)


TRUTHS = (
    Truth("Chain as good as direct", 1.0, 1.0, 0.3),
    Truth("Chain better", 1.2, 0.85, 0.3),
    Truth("Chain noisier", 0.4, 0.8, 0.3),
    Truth("Routes nearly redundant", 1.0, 1.0, 0.8),
    Truth("Chain shaded down", 1.2, 1.0, 0.3, chain_bias=-0.8),
)

SIZES = ((5, 5), (43, 18), (60, 20), (90, 30), (120, 40))
"""Questions and blocks: the pilot's five nested pairs, the committed
vintage's 43 primary seeds in 18 blocks, and three sizes of a new vintage at
three questions per block."""

BLOCK_SHARE = 0.3
"""Stipulated share of each error's variance that a block's questions hold in
common."""

OUTCOME_NOISE_SD = 0.25
"""Stipulated standard deviation of ``ln(outcome / expected count)``: about
``sqrt(1 / 30 + 0.04)``, a count of 30 at the committed seeds' median
dispersion (``benchmark``)."""


@dataclass(frozen=True)
class PowerResult:
    """How well one size estimates one truth's chain weight.

    ``sd`` is the estimate's standard deviation over replicates and
    ``half_width`` its bootstrap interval's mean half-width. ``covers`` is
    the share of intervals that hold the true weight. ``above_direct`` is the
    share lying wholly above ``POOL_BEATS_DIRECT``, ``below_chain`` wholly
    below ``POOL_BEATS_CHAIN`` and ``excludes_pool`` the share that exclude
    ``CHAIN_POOL_WEIGHT``.
    """

    truth: Truth
    questions: int
    blocks: int
    sd: float
    half_width: float
    covers: float
    above_direct: float
    below_chain: float
    excludes_pool: float


def simulate_power(
    truth: Truth,
    questions: int,
    blocks: int,
    rng: np.random.Generator,
    *,
    replicates: int = 1000,
    bootstrap: int = 400,
    block_share: float = BLOCK_SHARE,
    outcome_noise_sd: float = OUTCOME_NOISE_SD,
) -> PowerResult:
    """Simulate ``replicates`` experiments of ``questions`` in ``blocks``.

    Each question's errors are the truth's bivariate normal, with
    ``block_share`` of their variance drawn once per block, less one outcome
    noise that both routes share. Every experiment estimates the chain weight
    and its block-bootstrap interval as the analysis would.
    """
    if not 1 <= blocks <= questions:
        raise ValueError("an experiment has between one block and one per question")
    covariance = truth.correlation * truth.direct_sd * truth.chain_sd
    factor = np.linalg.cholesky(
        np.asarray([[truth.direct_sd**2, covariance], [covariance, truth.chain_sd**2]])
    )
    labels = [str(index % blocks) for index in range(questions)]
    block_of = np.asarray([index % blocks for index in range(questions)], dtype=np.intp)
    bias = np.asarray([truth.direct_bias, truth.chain_bias])
    estimates = np.empty(replicates)
    bounds = np.empty((replicates, 2))
    for replicate in range(replicates):
        shared = rng.normal(size=(blocks, 2)) @ factor.T
        own = rng.normal(size=(questions, 2)) @ factor.T
        errors = (
            bias
            + math.sqrt(block_share) * shared[block_of]
            + math.sqrt(1 - block_share) * own
            - outcome_noise_sd * rng.normal(size=(questions, 1))
        )
        direct, chain = errors[:, 0], errors[:, 1]
        estimates[replicate] = chain_credence(direct, chain).weight
        bounds[replicate] = interval(
            bootstrap_weights(direct, chain, labels, rng, bootstrap)
        )
    low, high = bounds[:, 0], bounds[:, 1]
    return PowerResult(
        truth=truth,
        questions=questions,
        blocks=blocks,
        sd=float(np.std(estimates, ddof=1)),
        half_width=float(np.mean((high - low) / 2)),
        covers=float(np.mean((low <= truth.weight) & (truth.weight <= high))),
        above_direct=float(np.mean(low > POOL_BEATS_DIRECT)),
        below_chain=float(np.mean(high < POOL_BEATS_CHAIN)),
        excludes_pool=float(
            np.mean((low > CHAIN_POOL_WEIGHT) | (high < CHAIN_POOL_WEIGHT))
        ),
    )


# The committed calibration seeds as a benchmark and a pilot.


@dataclass(frozen=True)
class NestedPair:
    """A committed seed whose count is a share of other committed seeds'
    counts: a chain of one stage whose opportunity count and stage frequency
    both resolve."""

    target: str
    opportunities: tuple[str, ...]
    stage: str


NESTED_PAIRS = (
    NestedPair(
        "kev-microsoft-additions-2026q3",
        ("kev-additions-2026q3",),
        "the added vulnerability's vendor is Microsoft",
    ),
    NestedPair(
        "nvd-prompt-injection-cves-2026q3",
        ("nvd-cves-published-2026q3",),
        'the published record\'s description contains "prompt injection"',
    ),
    NestedPair(
        "cisa-ics-medical-advisories-2026q3",
        ("cisa-ics-advisories-2026q3", "cisa-ics-medical-advisories-2026q3"),
        "the advisory is a medical advisory",
    ),
    NestedPair(
        "nhtsa-software-recalls-2026q3",
        ("nhtsa-vehicle-recalls-2026q3",),
        "a component description of the campaign contains SOFTWARE",
    ),
    NestedPair(
        "fda-device-software-recall-events-2026q3",
        ("fda-device-recall-events-2026q3",),
        "the recall's stated reason mentions software",
    ),
)
"""The committed vintage's nested pairs, all on 2026-Q3 windows. CISA's two
advisory series are disjoint, so its opportunity count is their sum."""


def window_history(seed: CalibrationSeed) -> list[float] | None:
    """A seed's history summed into periods of its window's length, oldest
    first; None where its rows cannot be aligned to the window."""
    months = (
        (seed.window_end.year - seed.window_start.year) * 12
        + seed.window_end.month
        - seed.window_start.month
        + 1
    )
    values = [float(row.value) for row in seed.evidence.history]
    if not values:
        return None
    if all("-Q" in row.period for row in seed.evidence.history):
        return values if months == 3 else None
    aligned = values[len(values) % months :]
    return [
        math.fsum(aligned[start : start + months])
        for start in range(0, len(aligned), months)
    ]


def trend_forecast(history: Sequence[float]) -> float:
    """The next period of a log-linear trend through ``history``."""
    logs = np.log(np.asarray(history, dtype=float) + 0.5)
    slope, intercept = np.polyfit(np.arange(len(history), dtype=float), logs, 1)
    return max(float(np.exp(intercept + slope * len(history)) - 0.5), 0.0)


@dataclass(frozen=True)
class Benchmark:
    """The committed primary seeds as mechanical forecasters see them.

    ``errors`` holds each forecaster's log error by seed, and ``phi`` each
    seed's count dispersion (``seed_dispersions``). ``pairs`` gives, for each
    nested pair, the resolved opportunity count, the resolved target count
    and the stage frequency over the seeds' common history.
    """

    seed_ids: tuple[str, ...]
    blocks: tuple[str, ...]
    errors: dict[str, np.ndarray]
    phi: np.ndarray
    pairs: tuple[tuple[NestedPair, float, float, float], ...]


FORECASTERS: dict[str, Callable[[Sequence[float]], float]] = {
    "last period": lambda history: history[-1],
    "log-linear trend": trend_forecast,
}


def benchmark(seeds_path: Path, resolutions_path: Path) -> Benchmark:
    seed_set = load_calibration_seeds(seeds_path)
    outcomes = {
        row.seed_id: float(row.value)
        for row in load_seed_resolutions(resolutions_path).resolutions
    }
    seeds = {seed.seed_id: seed for seed in seed_set.seeds}
    dispersion, _, _ = seed_dispersions(seed_set.seeds)
    histories = {
        seed.seed_id: history
        for seed in seed_set.seeds
        if seed.role == "primary" and (history := window_history(seed)) is not None
    }
    scored = [seed_id for seed_id, history in histories.items() if len(history) >= 3]
    pairs = []
    for pair in NESTED_PAIRS:
        opportunity = math.fsum(outcomes[seed_id] for seed_id in pair.opportunities)
        past_target = math.fsum(
            row.value for row in seeds[pair.target].evidence.history
        )
        past_opportunity = math.fsum(
            row.value
            for seed_id in pair.opportunities
            for row in seeds[seed_id].evidence.history
        )
        pairs.append(
            (pair, opportunity, outcomes[pair.target], past_target / past_opportunity)
        )
    return Benchmark(
        seed_ids=tuple(scored),
        blocks=tuple(seeds[seed_id].block_id for seed_id in scored),
        errors={
            name: np.asarray(
                [
                    float(log_error(forecast(histories[seed_id]), outcomes[seed_id]))
                    for seed_id in scored
                ]
            )
            for name, forecast in FORECASTERS.items()
        },
        phi=np.asarray([dispersion[seed_id][0] for seed_id in scored]),
        pairs=tuple(pairs),
    )


# Reports.


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def benchmark_report(result: Benchmark) -> str:
    errors = [
        [
            name,
            f"{np.sqrt(np.mean(values**2)):.2f}",
            f"{np.mean(values):+.2f}",
            f"{np.median(np.abs(values)):.2f}",
            f"{np.max(np.abs(values)):.2f}",
        ]
        for name, values in result.errors.items()
    ]
    low, middle, high = np.quantile(result.phi, [0.25, 0.5, 0.75])
    pairs = [
        [
            f"`{pair.target}`",
            pair.stage,
            f"{opportunity:,.0f}",
            f"{target:,.0f}",
            f"{target / opportunity:.4f}",
            f"{past:.4f}",
        ]
        for pair, opportunity, target, past in result.pairs
    ]
    return "\n\n".join(
        (
            "## Mechanical forecasters on the committed seeds",
            f"{len(result.seed_ids)} primary seeds in "
            f"{len(set(result.blocks))} blocks. Log error is "
            "ln((forecast + 0.5) / (resolved count + 0.5)).",
            _table(
                ("Forecaster", "RMSE", "Mean", "Median absolute", "Largest absolute"),
                errors,
            ),
            f"Count dispersion (NB2 phi): quartiles {low:.3f}, {middle:.3f} and "
            f"{high:.3f}.",
            "## Nested pairs whose one-stage chain resolves",
            _table(
                (
                    "Target seed",
                    "Stage",
                    "Opportunities resolved",
                    "Target resolved",
                    "Stage frequency",
                    "Stage frequency in the seeds' history",
                ),
                pairs,
            ),
        )
    )


def regimes_report(results: Sequence[RegimeResult]) -> str:
    rows = [
        [
            row.regime.label,
            str(row.regime.stages),
            *(f"{row.rmse[route]:.2f}" for route in ROUTES),
            f"{row.bias['chain']:+.2f}",
            f"{row.credence.correlation:.2f}",
            f"{row.credence.weight:.2f}",
            *(f"{row.coverage[route]:.0%}" for route in ROUTES),
        ]
        for row in results
    ]
    return "\n\n".join(
        (
            "## Synthetic respondents through the production chain law and pool",
            f"{results[0].draws} synthetic questions per row. RMSE and bias are of "
            "the median's log error against the true expected count; coverage is "
            "of p5 to p95. The chain weight is the least-squares weight on the "
            f"chain; the model pools at {CHAIN_POOL_WEIGHT:g}.",
            _table(
                (
                    "Regime",
                    "Stages",
                    "RMSE direct",
                    "RMSE chain",
                    "RMSE pool",
                    "Chain bias",
                    "Error correlation",
                    "Chain weight",
                    "Coverage direct",
                    "Coverage chain",
                    "Coverage pool",
                ),
                rows,
            ),
        )
    )


def power_report(results: Sequence[PowerResult]) -> str:
    rows = [
        [
            row.truth.label,
            f"{row.truth.weight:.2f}",
            str(row.questions),
            str(row.blocks),
            f"{row.sd:.2f}",
            f"{row.half_width:.2f}",
            f"{row.covers:.0%}",
            f"{row.above_direct:.0%}",
            f"{row.below_chain:.0%}",
            f"{row.excludes_pool:.0%}",
        ]
        for row in results
    ]
    return "\n\n".join(
        (
            "## Precision of the chain weight by experiment size",
            f"Block share {BLOCK_SHARE:g}, outcome noise {OUTCOME_NOISE_SD:g}. "
            f"Intervals are {INTERVAL[0]:.0%} to {INTERVAL[1]:.0%} block-bootstrap "
            "percentiles.",
            _table(
                (
                    "Truth",
                    "True weight",
                    "Questions",
                    "Blocks",
                    "SD of estimate",
                    "Interval half-width",
                    "Interval holds truth",
                    f"Wholly above {POOL_BEATS_DIRECT:g}",
                    f"Wholly below {POOL_BEATS_CHAIN:g}",
                    f"Excludes {CHAIN_POOL_WEIGHT:g}",
                ),
                rows,
            ),
        )
    )


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("a positive whole number is needed")
    return number


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument(
        "--output",
        type=Path,
        help="new file for the Markdown report (default: print it); it must not exist",
    )
    simulated = argparse.ArgumentParser(add_help=False)
    simulated.add_argument(
        "--seed", type=int, default=42, help="random seed (default: 42)"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    benchmark_command = commands.add_parser(
        "benchmark",
        parents=[shared],
        help="score mechanical forecasters on the committed seeds",
    )
    root = data_path("calibration", "respondent_spread")
    benchmark_command.add_argument(
        "--seeds",
        type=Path,
        default=root / "seeds.yaml",
        help="calibration seed definitions (default: the committed seeds)",
    )
    benchmark_command.add_argument(
        "--resolutions",
        type=Path,
        default=root / "resolutions.yaml",
        help="seed outcome resolutions (default: the committed resolutions)",
    )
    regimes_command = commands.add_parser(
        "regimes",
        parents=[shared, simulated],
        help="pass synthetic respondents through the chain law and pool",
    )
    regimes_command.add_argument(
        "--draws",
        type=_positive,
        default=2000,
        help="synthetic questions per regime (default: 2000)",
    )
    power_command = commands.add_parser(
        "power",
        parents=[shared, simulated],
        help="simulate the experiment's precision at several sizes",
    )
    power_command.add_argument(
        "--replicates",
        type=_positive,
        default=1000,
        help="simulated experiments per size and truth (default: 1000)",
    )
    power_command.add_argument(
        "--bootstrap",
        type=_positive,
        default=400,
        help="bootstrap resamples per simulated experiment (default: 400)",
    )
    return parser


def report(args: argparse.Namespace) -> str:
    if args.command == "benchmark":
        return benchmark_report(benchmark(args.seeds, args.resolutions))
    rng = np.random.default_rng(args.seed)
    if args.command == "regimes":
        return regimes_report(
            [simulate_regime(regime, args.draws, rng) for regime in REGIMES]
        )
    return power_report(
        [
            simulate_power(
                truth,
                questions,
                blocks,
                rng,
                replicates=args.replicates,
                bootstrap=args.bootstrap,
            )
            for truth in TRUTHS
            for questions, blocks in SIZES
        ]
    )


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.output is not None and (
            args.output.exists() or args.output.is_symlink()
        ):
            raise ValueError(
                f"{args.output} already exists; outputs are never overwritten, so "
                "name a new path."
            )
        text = report(args)
        if args.output is None:
            print(text)
        else:
            args.output.write_text(text + "\n", encoding="utf-8")
    except (ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
