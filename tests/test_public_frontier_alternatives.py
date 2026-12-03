"""Rolling-origin backtest of alternative public-frontier forecast laws."""

import json
from datetime import UTC, datetime

import numpy as np
import pytest
from scipy.stats import betaprime

from catmodel.contracts.public_frontier import PublicFrontierForecast
from scripts.backtest_public_frontier_alternatives import (
    BASELINE,
    QUANTILE_LEVELS,
    backtest,
    candidate_laws,
    crps,
    main,
    origin_state,
)
from test_support.public_frontier import synthetic_forecast, synthetic_release

AS_OF = datetime(2026, 10, 1, tzinfo=UTC)


def _month_starts(first, last):
    at = first
    while at <= last:
        yield at
        at = at.replace(year=at.year + at.month // 12, month=at.month % 12 + 1)


def _forecast(*, fixed_rate=False):
    """Two labs releasing monthly around rising lines, with lower scores
    between their records, and a one-year trend window."""
    payload = synthetic_forecast(uncertain=not fixed_rate).model_dump(mode="json")
    payload["trend_window_start"] = "2025-10-01T00:00:00Z"
    releases = []
    months = list(_month_starts(datetime(2024, 1, 1, tzinfo=UTC), AS_OF))
    for index, at in enumerate(months):
        releases.append(
            synthetic_release(
                "lab_a",
                f"a-{at:%Y-%m}",
                at.isoformat(),
                100 + index + (0, 1.5, -1, 0.5)[index % 4],
            )
        )
        if at < AS_OF:
            releases.append(
                synthetic_release(
                    "lab_b",
                    f"b-{at:%Y-%m}",
                    at.replace(day=15).isoformat(),
                    98 + index + (0, 2, -1.5)[index % 3],
                )
            )
    payload["releases"] = releases
    return PublicFrontierForecast.model_validate(payload)


def _few_releases(*rows):
    payload = synthetic_forecast().model_dump(mode="json")
    payload["releases"] = [
        synthetic_release(lab, f"{lab}-{index}", f"{date}T00:00:00Z", value)
        for index, (lab, date, value) in enumerate(rows)
    ]
    return PublicFrontierForecast.model_validate(payload)


def test_a_record_window_holds_its_jumps_their_gain_and_its_exposure():
    # The window runs from 2026-01-01 to the as-of date, 2026-10-01.
    forecast = _few_releases(
        ("lab_a", "2025-06-01", 80),
        ("lab_a", "2025-11-01", 88),
        ("lab_a", "2026-02-01", 93),
        ("lab_a", "2026-05-01", 91),
        ("lab_a", "2026-08-15", 100),
        ("lab_b", "2026-04-02", 95),
        ("lab_b", "2026-09-01", 97),
    )
    state = origin_state(forecast, AS_OF, [datetime(2027, 4, 1, tzinfo=UTC)])
    # The frontier stood at 88 when the window opened and was raised three
    # times: 93, 95 and 100. A lower score is not a record.
    assert state.frontier.level == 100
    assert state.frontier.jumps == 3
    assert state.frontier.gain == pytest.approx(12)
    assert state.frontier.years == pytest.approx(273 / 365.25)
    lab_a, lab_b = state.labs
    assert (lab_a.jumps, lab_a.gain) == (2, pytest.approx(12))
    # A lab's first release inside the window is a level, not a jump, and
    # its exposure starts there.
    assert (lab_b.level, lab_b.jumps, lab_b.gain) == (97, 1, pytest.approx(2))
    assert lab_b.years == pytest.approx(182 / 365.25)
    assert state.frontier_points.tolist() == [
        [pytest.approx(-242 / 365.25), 93],
        [pytest.approx(-182 / 365.25), 95],
        [pytest.approx(-47 / 365.25), 100],
    ]
    assert state.elapsed.tolist() == [pytest.approx(182 / 365.25)]

    # A frontier series that starts later treats its first release as a level.
    later = origin_state(
        forecast,
        AS_OF,
        [datetime(2027, 4, 1, tzinfo=UTC)],
        frontier_start=datetime(2026, 4, 1, tzinfo=UTC),
    )
    assert (later.frontier.jumps, later.frontier.gain) == (1, pytest.approx(5))
    assert later.frontier.years == pytest.approx(182 / 365.25)
    with pytest.raises(ValueError, match="earlier frontier start"):
        origin_state(
            forecast,
            AS_OF,
            [datetime(2027, 4, 1, tzinfo=UTC)],
            frontier_start=datetime(2026, 9, 1, tzinfo=UTC),
        )


@pytest.mark.stochastic
@pytest.mark.parametrize("name", ["frontier_records_own_pace", "frontier_records"])
def test_the_frontier_record_law_is_its_beta_prime_closed_form(name):
    forecast = _forecast(fixed_rate=True)
    targets = [datetime(2027, 1, 1, tzinfo=UTC), datetime(2027, 10, 1, tzinfo=UTC)]
    state = origin_state(forecast, AS_OF, targets)
    window = state.frontier
    assert window.jumps >= 5
    # Records per year: the window's own, or those at which the pace is the
    # fixed trend rate.
    cadence = (
        window.jumps / window.years
        if name == "frontier_records_own_pace"
        else state.posterior.rate_location * window.jumps / window.gain
    )
    draws = candidate_laws()[name](state, np.random.default_rng(4), 400_000)
    gains = draws - window.level
    levels = QUANTILE_LEVELS[1:-1]
    for column, elapsed in enumerate(state.elapsed):
        expected = window.gain * betaprime.ppf(levels, cadence * elapsed, window.jumps)
        assert np.quantile(gains[:, column], levels) == pytest.approx(
            expected, rel=0.02
        )
    # The gain over the first interval and the gain over the second are both
    # nonnegative: the process never falls.
    assert (np.diff(draws, axis=1) >= 0).all() and (gains >= 0).all()


@pytest.mark.stochastic
def test_every_law_starts_at_the_observed_frontier():
    forecast = _forecast()
    targets = [datetime(2027, 1, 1, tzinfo=UTC), datetime(2027, 10, 1, tzinfo=UTC)]
    state = origin_state(forecast, AS_OF, targets)
    laws = candidate_laws()
    for name, law in laws.items():
        draws = law(state, np.random.default_rng(5), 2000)
        assert draws.shape == (2000, 2)
        assert (draws >= state.frontier.level - 1e-9).all(), name
        # Only the line draws each date's noise apart, so only its paths
        # can fall between dates.
        if name != "frontier_line":
            assert (np.diff(draws, axis=1) >= -1e-9).all(), name
    # The pace-shape variants share the trend-rate draws and each lab's pace
    # probability, so a narrower shape moves every draw toward the trend.
    wide, narrow = (
        laws[key](state, np.random.default_rng(6), 2000)
        for key in ("current_pace_shape_3", "current_pace_shape_8")
    )
    assert np.quantile(wide, 0.99) > np.quantile(narrow, 0.99)
    assert np.corrcoef(wide[:, 1], narrow[:, 1])[0, 1] > 0.9


@pytest.mark.stochastic
def test_the_highest_lab_step_lifts_the_forecast_above_one_line():
    state = origin_state(
        _forecast(fixed_rate=True), AS_OF, [datetime(2027, 10, 1, tzinfo=UTC)]
    )
    laws = candidate_laws()
    one_line, highest_lab = (
        laws[key](state, np.random.default_rng(8), 200_000)[:, 0]
        for key in ("frontier_pace", BASELINE)
    )
    # One line at the fixed trend rate times a median-one pace has the trend
    # as its median; the highest of two labs' lines lies above it.
    trend = state.frontier.level + state.posterior.rate_location * state.elapsed[0]
    assert np.median(one_line) == pytest.approx(trend, rel=0.002)
    assert np.median(highest_lab) > np.median(one_line) + 0.5


def test_the_sample_crps_matches_its_definition():
    rng = np.random.default_rng(7)
    draws = rng.normal(size=400)
    expected = (
        np.abs(draws - 0.3).mean() - np.abs(draws[:, None] - draws[None, :]).mean() / 2
    )
    assert crps(draws, 0.3) == pytest.approx(expected)
    assert crps(np.full(50, 2.0), 5.0) == pytest.approx(3.0)


def test_the_backtest_scores_every_candidate_at_every_origin():
    forecast = _forecast()
    result = backtest(forecast, n_draws=500, seed=1)
    # The first origin has a full 365-day window of releases behind it; the
    # last has its shortest horizon resolved by as-of.
    assert result["origins"][0] == result["first_full_window_origin"] == "2025-01-01"
    assert result["origins"][-1] == "2026-07-01"
    assert set(result["candidates"]) == {"all", "full_window"}
    scores = result["candidates"]["all"]
    assert list(scores) == list(candidate_laws())
    cases = result["cases"]
    assert scores[BASELINE]["cases"] == len(cases) == 19 + 16 + 10
    # Persistence is a point mass at the origin's frontier, so its CRPS is
    # the frontier's realized gain and no outcome is inside its intervals.
    gains = [case["realized"] - case["frontier_at_origin"] for case in cases]
    assert min(gains) > 0
    assert scores["no_progress"]["mean_crps"] == pytest.approx(np.mean(gains))
    assert scores["no_progress"]["central_coverage"] == {"50": 0, "80": 0, "90": 0}
    assert scores["no_progress"]["share_above_p95"] == 1
    # Every outcome is above persistence, so its transform is one.
    assert {case["scores"]["no_progress"]["pit"] for case in cases} == {1.0}
    assert all(0 <= case["scores"][BASELINE]["pit"] <= 1 for case in cases)
    assert scores[BASELINE]["crps_difference_vs_current"] == 0
    assert scores[BASELINE]["crps_difference_se"] == 0
    # 19 origins hold fewer than two 12-origin blocks.
    assert scores["no_progress"]["crps_difference_se"] is None
    for row in scores.values():
        coverage = row["central_coverage"]
        assert 0 <= coverage["50"] <= coverage["80"] <= coverage["90"] <= 1
        assert set(row["mean_crps_by_horizon"]) == {"3", "6", "12"}
    # The as-of forecasts default to the scored horizons.
    ahead = result["as_of_forecast"]
    assert ahead["dates"] == ["2027-01-01", "2027-04-01", "2027-10-01"]
    assert ahead["frontier"] == max(row.value for row in forecast.releases)
    for name, rows in ahead["gain_quantiles"].items():
        assert np.all(np.diff(np.asarray(rows), axis=1) >= 0), name
        assert np.all(np.asarray(rows) >= -1e-9), name


def test_an_origin_a_candidate_cannot_be_fitted_at_is_refused():
    with pytest.raises(ValueError, match="cannot be fitted at 2024-02-01"):
        backtest(
            _forecast(), first_origin=datetime(2024, 2, 1, tzinfo=UTC), n_draws=200
        )
    with pytest.raises(ValueError, match="month start"):
        backtest(
            _forecast(), first_origin=datetime(2025, 2, 3, tzinfo=UTC), n_draws=200
        )
    with pytest.raises(ValueError, match="follow the forecast's as-of"):
        backtest(_forecast(), forecast_dates=[AS_OF], n_draws=200)


def test_the_script_writes_the_backtest_and_refuses_to_overwrite(tmp_path, capsys):
    source = tmp_path / "forecast.json"
    output = tmp_path / "alternatives.json"
    source.write_text(_forecast().model_dump_json())
    args = [
        str(source),
        str(output),
        "--draws",
        "300",
        "--first-origin",
        "2025-03-01",
        "--forecast-date",
        "2027-07-01",
        "--forecast-date",
        "2027-01-01",
    ]
    assert main(args) == 0
    saved = json.loads(output.read_text())
    assert saved["origins"][0] == "2025-03-01"
    assert saved["as_of_forecast"]["dates"] == ["2027-01-01", "2027-07-01"]
    # The script prints where it wrote and each candidate's headline scores.
    overall = saved["candidates"]["all"]
    assert json.loads(capsys.readouterr().out) == {
        "output": str(output),
        "scored_cases": len(saved["cases"]),
        "mean_crps": {name: row["mean_crps"] for name, row in overall.items()},
        "central_90_coverage": {
            name: row["central_coverage"]["90"] for name, row in overall.items()
        },
    }
    assert main(args) == 2
    assert "exists" in capsys.readouterr().err
