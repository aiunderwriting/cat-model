# Capability forecasting and contextual risk inputs

The [public study](../runbook.md#public-frontier-trajectory-studies) forecasts each lab's highest publicly available score on the Epoch Capabilities Index (ECI). The **public frontier** is the highest of those scores at each date. The leader can change during the year.

## Joint public-frontier forecast

List one coordinate per lab on a common general-ECI scale in [`PublicFrontierForecast`](../src/catmodel/contracts/public_frontier.py). The studied lab follows either a named lab's path or `public_frontier`, the maximum across the roster. The forecast makes no prediction about internal capability.

### Choosing releases

Use one of two inputs.

- **[Forecast template](../data/capability/public-frontier-forecast-template.json).** Omit `releases`. The planner reads `evidence/epoch_eci_scores.csv` from the source bundle. Include the [snapshot's provenance](../data/capability/README.md) with URI, retrieval time, CC BY license and scale anchors.
- **Explicit `releases`.** Include each lab's leading release before `trend_window_start` where one exists, and at least one release per lab by `as_of`. Document eligibility, dates, scores, benchmark errors, licenses and credit. Supply the scale anchors and any `scale_correspondence`.

For the Epoch table, the planner selects the roster labs' public API, hosted and open-weight models by organization and release date. Limited, unknown and unreleased access are excluded. Three details affect the fit.

| Input | Treatment |
| --- | --- |
| Availability | Epoch's release date is a proxy. In a 2026-11-25 check against developer pages, 38 of 44 trend-window records matched to the day, five differed by 1–21 days and one lacked a dated page. |
| Score | The [refit](https://epoch.ai/data-insights/gpt-4-longest-eci-lead) in the captured table can change scores for earlier releases. |
| `benchmark_error_sd` | Divide half the 90% bootstrap interval width by 1.645. Only the two anchors, Claude 3.5 Sonnet (130) and GPT-5 (150), may omit the interval. They receive zero error. |

### Checking the fit

A release sets a record only if it beats every earlier release by the same lab. Each record in the trend window contributes once. Earlier releases establish the threshold. A plateau adds no observations, and a single record in the window gives no information about the rate.

| File | What to check |
| --- | --- |
| `forecast.json` | Eligible releases, dates and scale |
| `trend-posterior.json` | Each lab's record IDs and as-of score. The rate location and variance describe the Gaussian before conditioning on a positive rate. The default prior is `N(0, 100²)`. |
| `forecast-comparison.json` | Staleness and leave-one-out record residuals. A root mean square well above one suggests the trend discrepancy is too small. |

By default, the fit estimates `trend_discrepancy_sd` (τ) by pooled restricted maximum likelihood. If the 90% profile interval reaches zero, benchmark error alone could explain the scatter. Setting τ explicitly overrides the estimate.

The [fit](../methodology.md#observable-capability-conditioning) pools labs into one trend and assumes no progress since each lab's last record. Selecting only records can bias the rate upward. The calculation ignores waiting times and serial dependence between jumps ([limitation 6](limitations.md#6-the-capability-forecast-rests-on-few-releases)).

### Pace assumptions

Each lab has an independent pace multiplier on the shared trend. The [bundled data](../data/capability/README.md) inform two defaults.

- `pace_shape = 5` sets the spread of a log-logistic distribution. The rolling backtest favored 8 overall and 5 at three months. Choosing on the same cases used for scoring limits the evidence for either value.
- `pace_cap = 4` truncates the multiplier at four times the trend. The fastest lab-year gained 29.6 ECI points, 1.8 times the fitted 16.2 per year. The fastest six months annualized reached 3.1 times the trend. At the defaults, the cap removes 0.1% of the distribution and `P(M > 2) ≈ 0.03` per lab.

To compare pace shapes, run the backtest on the fitted forecast.

```sh
uv run --frozen python scripts/backtest_public_frontier.py \
  ../study-run/public-study/forecast.json ../study-run/pace-backtest.json
```

Change the shape only when backtest scores differ by more than about two standard errors. Cite the comparison in `pace_rationale`. Choose any higher cap before planning because the collected paths cannot represent it.

### Trajectory quadrature

[Quadrature](../methodology.md#trajectory-quadrature) approximates the forecast with a few weighted paths. The base forecast and [alternatives](setup-run-results.md#contextual-comparisons) reuse the same nodes. The planner records the frontier at the period boundaries, intervening UTC month starts and crossings.

`setup import --study` recomputes `public-frontier.json` and rejects discrepancies beyond roundoff. Keep the generating environment with the evidence, since NumPy or SciPy changes can affect replay.

Each path conditions a complete loss distribution. Combine these distributions using the forecast weights. Averaging the path quantiles or applying a second capability adjustment changes the calculation. Finite moments for the node mixture do not guarantee finite moments under the continuous forecast.

## Answer format

Each question shows all labs' paths, scale anchors, as-of scores and the highest score a year earlier. If supplied, `scale_correspondence` translates the path's rise into doublings on another measure. Domain benchmarks provide context only. Changing the capability coordinate requires fresh answers.

The planner pairs public and not-yet-public instruments at every node. Status follows the source model when the incident begins, so a public model used internally stays public.

Each numerical answer includes a short [reasoning record](../src/catmodel/contracts/elicitation.py). [Validation](../runbook.md#3-collection-settings-and-validation) returns an error code and field location for retries, leaving the submitted numbers intact.
