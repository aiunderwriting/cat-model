# Limitations

The largest uncertainty is whether the panel's judgments describe real incidents. More simulation can narrow [numerical error](#9-numerical-precision-at-default-budgets-is-modest) without improving those judgments. The [assumption register](../assumptions.md) gives the evidence and sensitivity tests behind each choice.

## 1. The risk judgments come from LLMs and cannot be backtested in general

LLMs judge frequency, severity and lab loss. Most scenarios have no matching incident data. [Calibration on known counts](../methodology.md#respondent-spread-calibration) measures bias and spread on a different set of questions. Whether those findings transfer to risk judgments remains untested.

- **Shared bias.** The model takes answers at face value. A common multiplier on all counts scales societal expected annual loss (EAL) by the same factor. Gross and lab loss also include a business loss charged once per affected year, so they can move less than proportionally. [Widening count distributions](../methodology.md#pooling-and-parameter-uncertainty) by a factor of 1.5–2 can multiply mean counts by 1.7–3.4 for p95/p5 ratios of 20–400.
- **Shared evidence.** Respondents rely on the prompt without search or tools. No excerpt counts qualifying incidents for a single lab's models. Respondents must translate [other evidence](../registries/coverage_gaps.yaml) to that lab. Most questions share a [threat model](threat-models.md) whose evidence on safeguards comes mainly from one developer.
- **Panel composition.** Repeated answers from one model provide little diversity of expertise. A respondent may assess its own developer. If models decline a scenario, its estimate may rest on [one answering model](../assumptions.md#pool-unanswered-scenarios).
- **Cross-checks.** Direct and event-chain counts, stated and implied EAL, and category and scenario totals all compare judgments from the same respondent. Agreement can reflect shared error. The rules for combining these judgments have no empirical calibration.

<a id="2-the-study-describes-a-hypothetical-lab"></a>

## 2. Results depend on the specified lab and deployment

Results depend on the lab, deployment scale and safeguards in the study. The [hypothetical lab](../runbook.md#example-assumptions-and-limitations) describes no actual company. Stipulated examples such as [golden Poisson](../config/setups/golden-poisson/README.md) only test the software.

## 3. Tail shapes, caps and spread factors are judgments

The panel's quantiles leave much of the tail unspecified. Report VaR, TVaR and occurrence losses as **illustrative**. Even EAL depends on the extrapolation. Its [parameter band](../assumptions.md#num-eal-parameter-band) reflects count uncertainty and respondent variation only.

| Assumption | Reference | Alternatives |
| --- | --- | --- |
| [Severity tail shape](../assumptions.md#sev-gpd-shape) | Generalized Pareto shape 0.5, 0.7 or 0.8 by class | Shift by ±0.2 |
| [Large-loss anchor](../assumptions.md#sev-large-loss-anchor) | The stated count at USD 1 billion can constrain the tail above p99. | Multiply conditional odds by ⅓ or 3, ignore the anchor or add a second one. |
| [Catastrophe cap](../assumptions.md#sev-cap) | USD 100 trillion per incident | USD 10 trillion, 500 trillion or uncapped |
| [Lab cap](../assumptions.md#sev-lab-cap) | USD 1 trillion per incident and separately per scenario's annual business loss. The year's total can exceed it. | USD 300 billion, 3 trillion or uncapped |
| [Count distribution](../methodology.md#pooling-and-parameter-uncertainty) | Poisson with an uncertain rate extrapolated below p5 and above p95 | Vary tail width or rank spread by factors of 0.75 and 1.5, halve or double rates, or use negative-binomial counts with variance twice the mean. |

For example, suppose p99 lies far below USD 1 billion. Among incidents reaching that threshold, about 1 in 10,000 reaches USD 100 billion at shape 0.5. At shapes 0.7 and 0.8, about 1 in 720 and 1 in 316 reach USD 100 billion, respectively.

## 4. The main pipeline challenges only some of its assumptions

Check [comparison coverage](setup-run-results.md#contextual-comparisons) before interpreting sensitivity results. Public studies default to alternative forecasts, leaving out each respondent model where possible, shifting tail shapes and removing severity caps. Fixed-anchor setups run only the reference.

- Count, bias, lab-value and cap-endpoint alternatives are opt-in. No comparison tests the capability response itself, independence of labs' paces, severity location or dependence across scenarios.
- Exposure and safeguard effects require [separate collections](../runbook.md#variant-studies). Differences include sampling variation. Safeguard comparisons reflect respondents' judgments with fixed populations. A safeguard that moves incidents between scenarios requires a new design.
- Seven forecast paths by default approximate the distribution of capability progress. [Quadrature](../methodology.md#trajectory-quadrature) may miss sharp changes in losses between paths.

## 5. Scenarios are conditionally independent

Scenarios share a capability path and respondent. Given both, their counts and severities are independent. A shock affecting several scenarios could make extreme annual losses more likely. This assumption leaves additive EAL unchanged.

The lab's compensation share is fixed within a scenario for a given set of answers. Its annual business loss is independent of societal losses and doesn't grow with incident count beyond the first incident. The engine cannot run the [shared gamma intensity](../assumptions.md#dep-residual-factor) or [Gaussian count-copula](../assumptions.md#dep-conditional-independence) stresses required by the register.

## 6. The capability forecast rests on few releases

The [bundled forecast](capability-frontiers.md) fits one trend to 44 frontier-raising releases across five labs in 24 months. Epoch refits its index, so the snapshot can differ from scores published at release.

- The default pace distribution has log-logistic shape 5, chosen on the cases used to score it. The cap of four times the trend rate excludes faster progress. This cap is about twice the fastest lab-year in the record.
- Capability, adoption and controls can move together. Respondents judge risk conditional on a path. The questions give one [Epoch](https://epoch.ai/eci) reference point, about five ECI points per doubling of METR's time horizon. The optional [pilot](../runbook.md#conditioning-pilot) checks whether the paths change answers.

## 7. The model quantifies selected populations only

Totals cover only the selected scenarios and deployments. The [taxonomy](taxonomy.md#which-categories-have-estimates) leaves <!-- scenario-count:leaves.unestimated -->4<!-- /scenario-count --> populations unestimated and <!-- scenario-count:leaves.unsupported -->1<!-- /scenario-count --> unsupported. Report omissions as unquantified. The simulation adds no allowance for them.

- Each incident needs at least USD 100,000 in gross loss across all parties. The [gap register](../registries/coverage_gaps.yaml) records the likely importance of smaller incidents.
- Each incident counts in full under the process causing the largest share of its loss. The [material-assistance test](../methodology.md#loss-taxonomy) determines when help to an attacker qualifies. The model never subtracts losses that would have occurred without AI.
- Respondents value injury and death as compensation within each judgment. There is no stipulated value per fatality. [Coverage gaps](taxonomy-coverage.md) include nonmonetary harm, diffuse economic effects and AI's benefits.
- In <!-- scenario-count:normalisation_bases -->16<!-- /scenario-count --> scenarios an exposure base measures only lab size. A category's estimated [remainder](../assumptions.md#hier-remainder) appears separately and never enters totals.

## 8. Event definitions are authored judgments

Scenario authors choose the counted unit, year rule, event chain and exposure bases without matched incident data. Material assistance also requires a judgment about what the same attacker could have done without any AI model.

## 9. Numerical precision at default budgets is modest

Import starts each state at 1,024 simulated years. Most EALs come from the underlying distributions. Payout, occurrence-maximum and risk-unit means, VaR, TVaR and the probability of any loss rely on simulated years.

The [tail gate](../methodology.md#numerical-execution-and-outputs) increases the simulation budget up to a cap. Statistics that fail its precision checks remain `withheld`. Numerical intervals exclude uncertainty in judgments, parameters, capability forecasts, the model itself and the choice of trajectory nodes.

A 1-in-N loss is the `1 − 1/N` quantile for a single predictive year. It gives no timetable for the next large incident. The [small-event approximation](../assumptions.md#num-small-events) preserves the mean and variance of small losses and bounds the resulting TVaR difference.

## 10. Results are research estimates, not actuarial work product

The model relies on LLM judgments and lacks a claims basis for insurance pricing, reserving or capital decisions. See [intended purpose](../model-intended-purpose.md).

## 11. Captured evidence can carry third-party rights

Source bundles, collections and setups retain evidence without redaction. Nothing screens responses for hazardous detail. [Exports](setup-run-results.md#portable-results-and-conditional-distributions) omit captured prompts and answers unless you pass `--include-answers`. Before publishing, check the rights to all retained material, provider terms and hazardous content.
