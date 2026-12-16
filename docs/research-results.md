# Reading and presenting research results

Start with [`summary.md`](setup-run-results.md#readable-summary). Check the evidence label, study year, lab, scenarios, currency and valuation basis before reading the dollar amounts. Keep that context and the [status of each statistic](setup-run-results.md#status-and-coverage) with any figure you publish. Stipulated examples and synthetic answers only test the software.

## What the headline measures

**Expected annual loss (EAL)** is the mean across possible years, with no margin for risk. An incident's contribution depends on mean severity, so rare losses can move EAL far above what a typical year costs.

| Question | Measure |
| --- | --- |
| How much monetary harm do the incidents cause? | `welfare` counts resource costs, injury valuations and appropriated assets. It gives no credit for perpetrators' gains. |
| How much remains after cancelling all transfers? | Show `net_resource_cost` alongside `welfare` to isolate the effect of counting theft, fraud and ransom. |
| What does the lab bear? | `lab_loss::<lab_id>` includes direct costs, liabilities and lost business before recoveries. It overlaps with societal harm. |

`gross` spans all parties. Use [incident accounting](incident-accounting.md) to identify individual payers. Break down the total using scenario EALs. Scenario medians and other quantiles generally don't add up to the portfolio quantile. Leave [omitted harms](taxonomy-coverage.md) unquantified.

## Reference, sensitivities and controls

Show the [reference case](../methodology.md#pooling-and-parameter-uncertainty) and the comparisons its plan requires, including unavailable ones. Keep the original answer selection and framing regardless of the dollar amounts.

- **Sensitivity bars** show separate changes against the reference or a matched control. Don't add them or read them as confidence intervals. Show absolute changes when the baseline is zero or small.
- **Plausibility flags** identify welfare EALs large relative to world output or unusually frequent billion-dollar incidents. Show [flagged figures](../assumptions.md#num-plausibility) with the result.
- **Severity tiers** show each domain's EAL and expected annual counts at or above two [loss thresholds](taxonomy.md#severity-tiers). At USD 100 billion the reference uses the assumed tail shape. The stated count at that level enters only the [two-anchor comparison](../methodology.md#conditional-severity).

These comparisons cannot establish what a deployment change or safeguard would cause. An interactive chart should select an executed case or rerun the calculation. Rescaling a stored curve can misrepresent the change.

## Curves and uncertainty

| Quantity | What varies |
| --- | --- |
| Annual loss distribution | Simulated years, including variation in incident counts and losses |
| EAL parameter band (p5–p95) | Expected loss under different respondents and ranks of their count distributions |
| Respondent-sampling standard error | Which answers a fresh sample from the same models might give |
| Numerical interval | Simulation error and any applicable integration allowance |

The EAL band excludes uncertainty in the assumed tail shape. A view that borrows another model's answers lacks both the band and the respondent-sampling error ([why](../methodology.md#pooling-and-parameter-uncertainty)).

A 1-in-100 loss is the 99th percentile for **one predictive year**. AEP describes total annual loss. OEP describes the largest single occurrence, zero in a year without one. State how the study defines an occurrence. Exports use strict exceedance, `P(loss > threshold)`, which matters when losses can equal the threshold exactly.

Label VaR, TVaR and OEP **illustrative**. They depend heavily on [tail shapes and caps](limitations.md#3-tail-shapes-caps-and-spread-factors-are-judgments) and [dependence between scenarios](limitations.md#5-scenarios-are-conditionally-independent).

## Capability-conditioned results

[`capability_scenarios`](../assumptions.md#num-capability-scenarios) shows four paths. `current_frontier` holds capability fixed at `node-00`. `p10`, `p50` and `p90` are percentiles of forecast [frontier progress](../methodology.md#trajectory-quadrature). Each gives losses conditional on that path. None carries probability mass of its own.

For a percentile between nodes, EAL interpolates linearly with weight `t` and standard error `sqrt((1−t)² SE_a² + t² SE_b²)`. Use that EAL directly. Taking the mean of the interpolated curve can give a different answer.

Outside the collected nodes a percentile is unavailable. The `safeguard_grid` instead uses the nearest node for that safeguard level and marks it `capability_clamped`. Show `disclosures` with the chart. [Exports](setup-run-results.md#portable-results-and-conditional-distributions) include the grid in `capability_scenarios.json` only.
