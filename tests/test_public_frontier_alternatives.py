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
    joint_laws,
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


def test_a_lab_standing_holds_its_shortfalls_and_its_distances_below_the_frontier():
    # The window runs from 2026-01-01 to the as-of date, 2026-10-01. The
    # frontier stood at 88 and was raised to 93, 95 and 100.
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
    assert state.lab_ids == ("lab_a", "lab_b")
    lab_a, lab_b = state.standings
    # Both of lab_a's window records took the lead. It trailed only while
    # lab_b's 95 stood above its 93, for 135 of the window's 273 days.
    assert lab_a.shortfalls.tolist() == [0, 0]
    assert lab_a.distances.tolist() == [0, 0, 2, 0]
    assert lab_a.years.tolist() == pytest.approx(
        [days / 365.25 for days in (31, 60, 135, 47)]
    )
    assert lab_a.lead_share == pytest.approx(138 / 273)
    # lab_b's first release is a level, not a record. Its one record, 97,
    # landed 3 below a frontier of 100; it led for its first 135 days.
    assert lab_b.shortfalls.tolist() == [3]
    assert lab_b.distances.tolist() == [0, 5, 3]
    assert lab_b.years.tolist() == pytest.approx(
        [days / 365.25 for days in (135, 17, 30)]
    )
    assert lab_b.lead_share == pytest.approx(135 / 182)

    # A frontier series that starts later leaves out what came before it.
    later = origin_state(
        forecast,
        AS_OF,
        [datetime(2027, 4, 1, tzinfo=UTC)],
        frontier_start=datetime(2026, 4, 1, tzinfo=UTC),
    )
    assert later.standings[0].shortfalls.tolist() == [0]
    assert later.standings[0].distances.tolist() == [2, 0]


@pytest.mark.stochastic
@pytest.mark.parametrize(
    "name",
    ["frontier_records_own_pace", "frontier_records", "lab_releases", "lab_distances"],
)
def test_the_frontier_record_law_is_its_beta_prime_closed_form(name):
    # A lab layer below the frontier's record process leaves the frontier's
    # own law as it was.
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
def test_a_joint_law_places_every_lab_between_its_level_and_the_frontier():
    targets = [datetime(2027, 1, 1, tzinfo=UTC), datetime(2027, 10, 1, tzinfo=UTC)]
    state = origin_state(_forecast(), AS_OF, targets)
    levels = np.asarray([lab.level for lab in state.labs])
    frontier_laws = candidate_laws()
    for name, law in joint_laws().items():
        paths = law(state, np.random.default_rng(5), 2000)
        assert paths.shape == (2000, 2, 2), name
        assert (paths >= levels[:, None] - 1e-9).all(), name
        assert (np.diff(paths, axis=2) >= -1e-9).all(), name
        # The candidate's public frontier is its highest lab.
        frontier = frontier_laws[name](state, np.random.default_rng(5), 2000)
        assert np.array_equal(frontier, paths.max(axis=1)), name


def _trailing_lab():
    """lab_a holds a frontier of 104; lab_b stands 7 below it at 97. In the
    window from 2026-01-01 lab_a set three records, each in the lead, and
    lab_b set one, 3 below a frontier of 100."""
    forecast = _few_releases(
        ("lab_a", "2025-06-01", 80),
        ("lab_a", "2025-11-01", 88),
        ("lab_a", "2026-02-01", 93),
        ("lab_a", "2026-08-15", 100),
        ("lab_a", "2026-09-20", 104),
        ("lab_b", "2026-04-02", 95),
        ("lab_b", "2026-09-01", 97),
    )
    targets = [datetime(2027, 1, 1, tzinfo=UTC), datetime(2027, 4, 1, tzinfo=UTC)]
    return origin_state(forecast, AS_OF, targets)


@pytest.mark.stochastic
def test_a_trailing_lab_moves_only_when_it_releases():
    state = _trailing_lab()
    # Each lab's share of its window days in the lead.
    lead_a, lead_b = 138 / 273, 135 / 182
    assert [row.lead_share for row in state.standings] == pytest.approx(
        [lead_a, lead_b]
    )
    paths = joint_laws()["lab_releases_own_history"](
        state, np.random.default_rng(11), 200_000
    )
    lab_a, lab_b = paths[:, 0], paths[:, 1]
    # One lab holds the frontier in every draw, by its share of the lead.
    trailing = lab_b[:, 0] < lab_a[:, 0]
    assert np.mean(~trailing) == pytest.approx(lead_b / (lead_a + lead_b), abs=0.005)
    # The labs' four window records in 455 lab-days give the record rate a
    # gamma posterior of shape 4, so no record comes to a lab within h years
    # with probability (W/(W + h))⁴. lab_b's only shortfall, 3, is less than
    # its 7 below the frontier, so its every record raises it: it stays at 97
    # exactly when it trails and has no record yet.
    lab_years = 455 / 365.25
    for column, elapsed in enumerate(state.elapsed):
        quiet = (lab_years / (lab_years + elapsed)) ** 4
        assert np.mean(lab_b[:, column] == 97) == pytest.approx(
            lead_a / (lead_a + lead_b) * quiet, abs=0.005
        )
    # A record lands 3 below the frontier of its date, and the frontier
    # moves on: a trailing lab_b is never nearer.
    assert (lab_a - lab_b)[trailing].min() >= 3 - 1e-9

    # With one pooled prior observation a lab's own history weighs n/(n+1)
    # on its n window records, and an equal share takes the rest.
    pooled = joint_laws()["lab_releases"](state, np.random.default_rng(11), 200_000)
    chance_a = 3 / 4 * lead_a + 1 / 4 * 1 / 2
    chance_b = 1 / 2 * lead_b + 1 / 2 * 1 / 2
    # The lab that holds the frontier is the highest at both dates; a lab
    # that has just landed on the frontier can match it at one.
    assert np.mean(np.all(pooled[:, 1] >= pooled[:, 0], axis=1)) == pytest.approx(
        chance_b / (chance_a + chance_b), abs=0.005
    )
    # lab_b can now draw one of lab_a's landings on the frontier.
    assert (pooled[:, 0] - pooled[:, 1]).min() < 3


@pytest.mark.stochastic
def test_a_record_lands_above_the_labs_own_best():
    # lab_a holds a frontier of 104; lab_b stands 2 below it at 102. In the
    # window from 2026-01-01 lab_b set two records: 3 below a frontier of 100
    # and 1 below a frontier of 103.
    forecast = _few_releases(
        ("lab_a", "2025-06-01", 80),
        ("lab_a", "2025-11-01", 88),
        ("lab_a", "2026-02-01", 93),
        ("lab_a", "2026-07-01", 100),
        ("lab_a", "2026-08-15", 103),
        ("lab_a", "2026-09-25", 104),
        ("lab_b", "2026-04-02", 95),
        ("lab_b", "2026-08-01", 97),
        ("lab_b", "2026-09-01", 102),
    )
    targets = [datetime(2027, 1, 1, tzinfo=UTC), datetime(2027, 4, 1, tzinfo=UTC)]
    state = origin_state(forecast, AS_OF, targets)
    assert [row.shortfalls.tolist() for row in state.standings] == [
        [0, 0, 0, 0],
        [3, 1],
    ]
    lead_a, lead_b = 183 / 273, 90 / 182
    assert [row.lead_share for row in state.standings] == pytest.approx(
        [lead_a, lead_b]
    )
    laws = joint_laws()
    paths = laws["lab_releases_own_history"](state, np.random.default_rng(12), 200_000)
    lab_a, lab_b = paths[:, 0], paths[:, 1]
    trailing = lab_b[:, 0] < lab_a[:, 0]
    # A landing 1 below the frontier beats lab_b's 102 at once; one 3 below
    # does only after the frontier has gained 1. A record draws among the
    # landings above the lab's level, so lab_b's every record raises it: it
    # stays at 102 exactly when it trails and has no record yet. The labs'
    # six window records in 455 lab-days give the record rate a gamma
    # posterior of shape 6.
    lab_years = 455 / 365.25
    stays = lead_a / (lead_a + lead_b) * (lab_years / (lab_years + state.elapsed)) ** 6
    assert np.mean(lab_b == 102, axis=0) == pytest.approx(stays, abs=0.005)
    # Where the frontier has gained no more than 1 by the first date, a
    # record of lab_b by then landed 1 below the frontier of its date.
    slow = trailing & (lab_a[:, 0] <= 105) & (lab_b[:, 0] > 102)
    assert slow.sum() > 1000
    assert lab_b[slow, 0].min() >= 103
    # A record lands 1 or 3 below the frontier, which then moves on.
    assert (lab_a - lab_b)[trailing].min() >= 1 - 1e-9

    # Drawn among all its landings, a release 3 below a frontier that has
    # gained less than 1 leaves lab_b where it is, so it stays more often.
    record, kept = (
        laws[name](state, np.random.default_rng(13), 200_000)[:, 1, 0]
        for name in ("lab_releases", "lab_releases_best_so_far")
    )
    assert np.mean(kept == 102) > np.mean(record == 102) + 0.03


@pytest.mark.stochastic
def test_a_lab_at_a_distance_stands_where_it_stood_below_the_frontier():
    state = _trailing_lab()
    paths = joint_laws()["lab_distances_own_history"](
        state, np.random.default_rng(12), 200_000
    )
    behind = paths[:, 0, 1] - paths[:, 1, 1]
    trailing = behind > 0
    assert np.mean(~trailing) == pytest.approx(
        (135 / 182) / (138 / 273 + 135 / 182), abs=0.005
    )
    # While it trailed in the window, lab_b stood 5 below the frontier for
    # 17 days, 3 below for 19 and 7 below for 11.
    for distance, days in ((5, 17), (3, 19), (7, 11)):
        assert np.mean(np.isclose(behind[trailing], distance)) == pytest.approx(
            days / 47, abs=0.01
        )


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


def test_the_backtest_scores_every_joint_candidate_on_the_labs():
    forecast = _forecast()
    result = backtest(forecast, n_draws=500, seed=1)
    labs = result["labs"]
    assert set(labs["candidates"]) == {"level", "behind", "average"}
    level = labs["candidates"]["level"]["all"]
    assert list(level) == list(joint_laws())
    # Both labs have a release at every origin: two lab cases for each case
    # of the public frontier.
    cases = labs["cases"]
    assert level[BASELINE]["cases"] == len(cases["level"]) == 2 * len(result["cases"])
    assert len(cases["behind"]) == len(cases["level"])
    assert len(cases["average"]) == len(cases["joint"]) == len(result["cases"])
    # Persistence leaves every lab where it is and a line never does; a lab
    # that releases stays for a while.
    unchanged = {
        name: row["unchanged_probability_by_horizon"] for name, row in level.items()
    }
    assert unchanged["no_progress"] == {"3": 1, "6": 1, "12": 1}
    assert unchanged[BASELINE] == {"3": 0, "6": 0, "12": 0}
    assert 0 < unchanged["lab_releases"]["12"] < unchanged["lab_releases"]["3"] < 1
    # Every lab of the synthetic history sets a record within three months,
    # which persistence gives no draw.
    assert level[BASELINE]["unchanged_share_by_horizon"] == {"3": 0, "6": 0, "12": 0}
    assert level["no_progress"]["share_above_every_draw"] == 1
    assert level["no_progress"]["mean_crps"] == pytest.approx(
        np.mean([case["realized"] - case["level_at_origin"] for case in cases["level"]])
    )
    # A lab's distance below the frontier is the frontier's outcome less its
    # own, and the labs' average is their mean.
    for index, case in enumerate(result["cases"]):
        pair = cases["level"][2 * index : 2 * index + 2]
        behind = cases["behind"][2 * index : 2 * index + 2]
        assert [row["lab_id"] for row in pair] == ["lab_a", "lab_b"]
        assert [row["realized"] for row in behind] == pytest.approx(
            [case["realized"] - row["realized"] for row in pair]
        )
        assert cases["average"][index]["realized"] == pytest.approx(
            np.mean([row["realized"] for row in pair])
        )
        # Persistence's energy score is the distance the labs moved, and it
        # keeps the leading lab in the lead.
        moved = [row["realized"] - row["level_at_origin"] for row in pair]
        joint = cases["joint"][index]
        assert joint["scores"]["no_progress"]["energy_score"] == pytest.approx(
            np.hypot(*moved)
        )
        assert (
            joint["leader"]
            == pair[int(np.argmax([r["realized"] for r in pair]))]["lab_id"]
        )
    together = labs["joint"]["all"]
    assert list(together) == list(joint_laws())
    for row in together.values():
        assert 0 <= row["mean_leader_probability"] <= 1
        assert set(row["mean_energy_score_by_horizon"]) == {"3", "6", "12"}
    # From as-of every joint candidate places both labs.
    ahead = result["as_of_forecast"]
    assert list(ahead["labs"]) == ["lab_a", "lab_b"]
    assert ahead["labs"]["lab_a"]["level"] == ahead["frontier"]
    for name, rows in ahead["lab_forecasts"].items():
        for lab, row in rows.items():
            quantiles = np.asarray(row["level_quantiles"])
            assert quantiles.shape == (3, len(QUANTILE_LEVELS)), name
            assert np.all(np.diff(quantiles, axis=1) >= 0), name
            assert np.all(quantiles >= ahead["labs"][lab]["level"] - 1e-9), name
        # One lab leads at each date, or several share the lead.
        leads = np.sum([row["leader_probability"] for row in rows.values()], axis=0)
        assert leads == pytest.approx(1), name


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
    # The script prints where it wrote and each candidate's headline scores,
    # for the public frontier and for the labs.
    overall = saved["candidates"]["all"]
    labs = saved["labs"]["candidates"]["level"]["all"]
    assert json.loads(capsys.readouterr().out) == {
        "output": str(output),
        "scored_cases": len(saved["cases"]),
        "mean_crps": {name: row["mean_crps"] for name, row in overall.items()},
        "central_90_coverage": {
            name: row["central_coverage"]["90"] for name, row in overall.items()
        },
        "scored_lab_cases": len(saved["labs"]["cases"]["level"]),
        "lab_mean_crps": {name: row["mean_crps"] for name, row in labs.items()},
        "lab_central_90_coverage": {
            name: row["central_coverage"]["90"] for name, row in labs.items()
        },
    }
    assert main(args) == 2
    assert "exists" in capsys.readouterr().err
