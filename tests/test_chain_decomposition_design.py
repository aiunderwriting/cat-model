"""The chain decomposition design script (scripts/chain_decomposition_design.py):
its chain weight, its synthetic respondents and its benchmark of the committed
seeds, each against a separate calculation."""

import math
from datetime import date

import numpy as np
import pytest

from catmodel.contracts.respondent_calibration import (
    CalibrationSeed,
    CalibrationSeedEvidence,
    CalibrationSeedHistory,
    CalibrationSeedSource,
)
from catmodel.resources import data_path
from scripts.chain_decomposition_design import (
    Regime,
    Truth,
    benchmark,
    bootstrap_weights,
    chain_credence,
    main,
    regime_errors,
    simulate_power,
    trend_forecast,
    window_history,
)


def test_chain_weight_and_pool_gain_match_a_hand_calculation():
    """Direct errors 0.6 and -0.2, chain errors -0.2 and 0.2: the gaps are
    -0.8 and 0.4, so mean(direct * gap) = -0.28 and mean(gap**2) = 0.4, and
    the weight is 0.7. The equal pool's errors are 0.2 and 0, a mean square of
    0.02 against the direct count's 0.2: a gain of 0.18, which is
    0.4 * (2 * 0.5 * 0.7 - 0.25)."""
    credence = chain_credence(np.asarray([0.6, -0.2]), np.asarray([-0.2, 0.2]))

    assert credence.weight == pytest.approx(0.7)
    assert credence.disagreement == pytest.approx(0.4)
    assert credence.direct_mse - credence.pool_mse == pytest.approx(0.18)


@pytest.mark.parametrize(
    ("chain", "weight"),
    [
        # The chain is exactly right, so all of its gap is the direct error.
        ([0.0, 0.0], 1.0),
        # The chain adds the same miss to both questions: its gap says
        # nothing about which way the direct count is wrong.
        ([2.0, 0.0], 0.0),
    ],
)
def test_chain_weight_is_the_share_of_the_gap_the_outcome_follows(chain, weight):
    credence = chain_credence(np.asarray([1.0, -1.0]), np.asarray(chain))

    assert credence.weight == pytest.approx(weight)


def test_chain_weight_is_unidentified_when_the_medians_never_differ():
    errors = np.asarray([0.3, -0.1])

    assert math.isnan(chain_credence(errors, errors).weight)


def test_bootstrap_resamples_whole_blocks():
    """Block a's two questions each have direct * gap = -1 and gap**2 = 1, so
    a alone has weight 1; block b's one question has 0 and 1, so b alone has
    weight 0. Two draws of whole blocks give a twice, b twice or one of each,
    whose weight is 2 / (2 + 1). Drawing questions singly would also give
    1 / 3, from one of a's questions with b twice."""
    direct = np.asarray([1.0, 1.0, 0.0])
    chain = np.asarray([0.0, 0.0, 1.0])

    weights = bootstrap_weights(
        direct, chain, ["a", "a", "b"], np.random.default_rng(0), 200
    )

    assert {round(float(weight), 9) for weight in weights} == {
        0.0,
        round(2 / 3, 9),
        1.0,
    }


def test_a_chain_of_exact_judgments_is_exact_and_halves_the_pooled_error():
    """With no component error the chain count is the base count times the
    true rate and stage probabilities, the truth, to the four significant
    figures a chain law stores. The pooled median is then the geometric mean
    of the direct median and the truth, so its log error is half the direct
    one on every question."""
    regime = Regime("exact chain", stages=2, direct_sd=0.8, component_sd=0.0)

    errors = regime_errors(regime, 40, np.random.default_rng(1))

    np.testing.assert_allclose(errors["error:chain"], 0.0, atol=1e-3)
    np.testing.assert_allclose(
        errors["error:pool"], errors["error:direct"] / 2, atol=1e-3
    )
    assert np.std(errors["error:direct"]) > 0.4


def test_shading_lowers_the_chain_count_by_less_than_the_shade():
    """A stage probability whose logit is lowered by 0.4 falls by a factor
    between exp(-0.4) and 1, whatever the probability."""
    regime = Regime("shaded", stages=1, direct_sd=0.8, component_sd=0.0, shading=-0.4)

    chain = regime_errors(regime, 40, np.random.default_rng(2))["error:chain"]

    assert np.all((chain > -0.4) & (chain < 0))


def test_true_weight_includes_the_routes_biases():
    """Direct errors of variance 1.44 and chain errors of variance 1 and mean
    -0.8, with covariance 0.36: the second moments are 1.44, 1.64 and 0.36,
    so the weight is (1.44 - 0.36) / (1.44 + 1.64 - 0.72) = 1.08 / 2.36."""
    truth = Truth("shaded", 1.2, 1.0, 0.3, chain_bias=-0.8)

    assert truth.weight == pytest.approx(1.08 / 2.36)


@pytest.mark.stochastic
def test_simulated_precision_matches_the_least_squares_standard_error():
    """With independent questions the weight is a slope through the origin of
    the direct error on the gap. Its residual is the optimally pooled error,
    of variance 1 - 1.4 * 0.5**2 = 0.65 for two unit-variance routes
    correlated 0.3, plus the outcome noise 0.25**2; the gap's mean square is
    2 - 0.6 = 1.4. At 200 questions the standard error is
    sqrt(0.7125 / (200 * 1.4)) = 0.050. Over 400 replicates a standard
    deviation's relative standard error is 1 / sqrt(800) = 3.5%, so five of
    them allow 18%."""
    truth = Truth("equal routes", 1.0, 1.0, 0.3)

    result = simulate_power(
        truth,
        200,
        200,
        np.random.default_rng(3),
        replicates=400,
        bootstrap=50,
        block_share=0.0,
        outcome_noise_sd=0.25,
    )

    assert result.sd == pytest.approx(math.sqrt(0.7125 / (200 * 1.4)), rel=0.18)


def _monthly_seed(values: list[float]) -> CalibrationSeed:
    """A seed with a three-month window and a monthly history ending the month
    before it."""
    months = [(2025, month) for month in range(1, 13)][-len(values) :]
    return CalibrationSeed(
        seed_id="seed",
        role="primary",
        block_id="block",
        quantity="records matching the source's rule",
        unit="count",
        window_start=date(2026, 1, 1),
        window_end=date(2026, 3, 31),
        information_date=date(2025, 12, 31),
        source=CalibrationSeedSource(name="Registry", url="https://example.test"),
        evidence=CalibrationSeedEvidence(
            text="Monthly counts.",
            history=tuple(
                CalibrationSeedHistory(
                    period=f"{year}-{month:02d}",
                    period_end=date(year, month, 28),
                    value=value,
                )
                for (year, month), value in zip(months, values, strict=True)
            ),
        ),
        resolution_script="scripts/resolve.py",
        can_resolve_to_zero=True,
    )


def test_monthly_history_is_summed_into_whole_windows_ending_at_the_latest_month():
    """Seven months before a three-month window: the earliest month is left
    over, and the other six form two quarters."""
    seed = _monthly_seed([100, 1, 2, 3, 10, 20, 30])

    assert window_history(seed) == [6, 60]


def test_trend_forecast_continues_a_constant_growth_rate():
    """Counts whose value plus one half doubles each period continue to
    10 * 2**4 - 0.5."""
    history = [10 * 2**period - 0.5 for period in range(4)]

    assert trend_forecast(history) == pytest.approx(159.5)


def test_committed_nested_pairs_resolve_as_a_share_of_their_opportunities():
    """Every nested pair names committed seeds, and its target is a subset of
    its opportunities in the window and in the history."""
    result = benchmark(
        data_path("calibration", "respondent_spread", "seeds.yaml"),
        data_path("calibration", "respondent_spread", "resolutions.yaml"),
    )

    assert result.pairs
    for _, opportunities, target, past_share in result.pairs:
        assert 0 < target <= opportunities
        assert 0 < past_share < 1
    assert all(len(errors) == len(result.seed_ids) for errors in result.errors.values())


def test_a_report_is_never_written_over_an_existing_file(tmp_path, capsys):
    output = tmp_path / "report.md"
    output.write_text("kept", encoding="utf-8")

    assert main(["benchmark", "--output", str(output)]) == 2

    assert output.read_text(encoding="utf-8") == "kept"
    assert "already exists" in capsys.readouterr().err
