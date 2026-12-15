# Rare-event calibration experiment

**Status: proposal.** Nothing here is implemented, and no setup reads any quantity this document describes. It designs an experiment to measure how well respondent LLMs judge rare events of the kinds this model asks about, and to test whether the miscalibration it finds can be corrected.

## Summary

[Limitation 1](limitations.md#1-the-risk-judgments-come-from-llms-and-cannot-be-backtested-in-general) is that the risk judgments come from LLMs and cannot be backtested in general. The [respondent spread calibration](../methodology.md#respondent-spread-calibration) is the only check of respondents' judgments against outcomes, and its questions differ from the risk questions in every way that makes rare events hard.

| | Calibration seeds today | Risk questions |
| --- | --- | --- |
| Outcome size | Resolved counts of 1 to 36,958 with a median of 144. Three of 43 are below 10 and none is zero. | Expected annual counts that can lie far below one, and large-loss shares below 1 in 100. The [plausibility check](../methodology.md#reading-the-diagnostics) flags 0.1 expected billion-dollar incidents a year in one scenario. |
| Evidence | The seed's own history of 10 to 30 earlier periods | Evidence about other populations, which the respondent scales to one lab |
| Horizon | The window ends two to four months after the information date. | The study year ends 14 months after it. |
| Quantities | Expected counts. Three maxima are reported and not fitted. | Counts, per-unit rates, conditional stage probabilities, loss quantiles to p99.9, large-loss counts and expected annual harm |
| Periods | One retrieval, with 37 of 43 windows in one quarter | — |

The experiment closes as much of that gap as outcomes allow, and measures how miscalibration changes on the way to the part it cannot close.

1. **Ask the production questions about populations with known answers.** Direct, chain and parent questions keep their wording and answer schemas. Only the population changes.
2. **Reach small probabilities in two ways.** Ask for small proportions of large populations, where one question resolves precisely. Pool thousands of rare cells, where no single one does.
3. **Vary difficulty on purpose.** Seeds sit on ladders of rarity, evidence directness, horizon, domain and novelty. The risk questions sit at or beyond the hard end of each, so the gradients matter as much as the levels.
4. **Score what the simulation consumes.** Expected annual loss (EAL) is linear in the mean count and the mean loss. Score the means of the compiled laws, and the stated quantiles as well.
5. **Test corrections out of sample.** Fit each correction with the hardest seeds held out, confirm it on a sealed set and again on the next period.
6. **Decide by rules fixed in advance.** A correction that transfers changes the reference. One that does not resizes the sensitivity alternatives. Either way the result reports measured bounds.

The [first stage](#8-stages-and-cost) is about 12,750 calls on the `example` profile.

## 1. What the respondents judge

Each row is a judgment the model takes at face value. "Uncertainty quantiles" describe one unknown value. "Variation quantiles" describe spread from one incident to the next ([example questions](example-questions/README.md)).

| Judgment | Kind of uncertainty | Rare-event feature | Assumptions it tests | Seed family |
| --- | --- | --- | --- | --- |
| `rate`: expected annual count | Parameter uncertainty about a Poisson mean | Means far below one. The upper tail of the stated law dominates the mean. | [`POOL-SPREAD`](../assumptions.md#pool-spread), [`POOL-COMMON-BIAS`](../assumptions.md#pool-common-bias), [`POOL-PCHIP`](../assumptions.md#pool-pchip) | [A](#a-rare-counts), [B](#b-small-proportions) |
| `opportunity_rate` per base unit | Parameter uncertainty about a rate | Bases of hundreds of millions of units, so rates per unit are tiny | [`FREQ-CHAIN-EXPOSURE`](../assumptions.md#freq-chain-exposure) | [B](#b-small-proportions), [C](#c-funnels) |
| Stage probabilities | Parameter uncertainty about a conditional frequency | A terminal median below 10⁻³ triggers a retry. Errors multiply along the chain. | [`FREQ-CHAIN-INDEPENDENCE`](../assumptions.md#freq-chain-independence), [`FREQ-CHAIN-POOL`](../assumptions.md#freq-chain-pool), [`FREQ-CHAIN-GUARDRAIL`](../assumptions.md#freq-chain-guardrail) | [B](#b-small-proportions), [C](#c-funnels) |
| `total_loss`: p5 to p99.9 of one incident | Variation between incidents | p95 and p99 set the scale of a tail that carries most of the mean | [`SEV-QUANTILE-LAW`](../assumptions.md#sev-quantile-law), [`SEV-GPD-SHAPE`](../assumptions.md#sev-gpd-shape) | [D](#d-loss-populations) |
| `large_loss_count`, `very_large_loss_count` | Parameter uncertainty about a tail frequency | A share below 0.01 that reshapes the tail above p99 | [`SEV-LARGE-LOSS-ANCHOR`](../assumptions.md#sev-large-loss-anchor) | [D](#d-loss-populations) |
| `direct_eal`, `category_eal`, `remainder_eal` | Parameter uncertainty about the mean of a heavy-tailed total | Compared with the implied EAL, or with the parts | [`FREQ-EAL-CROSSCHECK`](../assumptions.md#freq-eal-crosscheck), [`HIER-CATEGORY-POOL`](../assumptions.md#hier-category-pool) | [D](#d-loss-populations), [E](#e-hierarchies) |
| Every answer | Transfer: from a reference population to one lab, from today to a capability path, from recorded to actual incidents | No excerpt counts one lab's qualifying incidents. | [`OBS-ECI-SUFFICIENCY`](../assumptions.md#obs-eci-sufficiency), [`SEV-EMPIRICAL-TRANSFER`](../assumptions.md#sev-empirical-transfer) | [Ladders](#3-difficulty-ladders), [F](#f-synthetic-and-masked-series), [G](#g-prospective-register) |

## 2. Two constraints on measurement

The figures in this section and in [sample sizes](#6-sample-sizes) are planning values calculated for this proposal with the production count law. The implementation should add them as tested calculations.

### Rare outcomes measure the mean, not the width

For a seed with stated count law `Q`, the fit's likelihood of an outcome `x` at spread `k` and bias `b` is `E_Z[Poisson(x | b·Q(Φ(k·Z)))]`. When the count is rare, the outcome is almost always zero or one and

```text
Pr(x ≥ 1) ≈ b·E_Z[Q(Φ(k·Z))] = b·M(k)·mean of the stated law
```

Rare seeds therefore identify only the product `b·M(k)`, the bias in the mean count. They cannot tell a law that is too narrow from one that is too low. Take a log-symmetric stated law with p95/p5 of 100. To tell `k = 1.5` from a level shift with the same mean, at 80% power, takes about this many independent seeds:

| Expected count per seed | 0.01 | 0.1 | 1 | 10 | 100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Seeds needed | 4,200 | 380 | 60 | 14 | 4 |

Two consequences follow.

- **Mean bias is the first estimand.** Societal EAL is linear in the mean count, so `b·M(k)` is the quantity that moves the headline result. Rare seeds measure it directly.
- **Width needs precisely resolved seeds.** Value at risk, tail value at risk and the [EAL parameter band](../methodology.md#annual-losses-and-uncertainty-in-eal) depend on `k`. Only counts of about ten or more, and proportions with large denominators, can measure it.

### Small probabilities need large denominators or many cells

Let `n` seeds each have expected count `μ`, dispersion `φ` (the fit's NB2 parameter) and stated means that scatter around the truth with log standard deviation `τ`. Then

```text
Var[log(Σ stated mean / Σ outcome)] ≈ (1/μ + φ + e^(τ²) − 1)/n
n ≥ (2.80/ln f)²·(1/μ + φ + e^(τ²) − 1)      for 80% power to detect a factor f at the two-sided 5% level
```

At `φ = 0.1` and `τ = 1` this gives:

| Expected count per seed | 10 | 1 | 0.1 | 0.01 | 0.001 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Seeds to detect a factor of 2 | 31 | 46 | 193 | 1,663 | 16,366 |
| Seeds to detect a factor of 3 | 12 | 18 | 77 | 662 | 6,515 |

In the rare regime the requirement is about 16 expected events in a band to detect a factor of two, and 7 for a factor of three, however they are spread over seeds. Two designs supply them.

- **Proportions.** One question about a share of 2 in 10,000 among 100,000 records resolves on 20 events. Its truth is known to within about 22%, which is small beside the width of a typical stated interval.
- **Pooled cells.** A grid of several thousand rare cells, most resolving to zero, supplies the events in total. Each band is scored as a whole.

A factor of two is the design target because it is the size of the declared alternative for [`POOL-COMMON-BIAS`](../assumptions.md#pool-common-bias). The experiment is sized to say whether the declared alternatives bracket what is measured.

## 3. Difficulty ladders

Every seed has a position on five ladders. Assignment to the evidence rung is randomized within seed: calls are stateless, so one model answers the same seed on every rung in separate calls. That gives paired comparisons.

| Ladder | Rungs, easiest first | Where the risk questions sit |
| --- | --- | --- |
| Rarity | Expected counts from 10³ to 10⁻³ per window. Proportions from 0.3 to 10⁻⁵. | At and beyond the rarest rung |
| Evidence | The seed's own history. A reference population's history and a stipulated exposure base. An adjacent series only. The definition only. | Between the second and fourth rungs |
| Horizon | Window ends 1 to 4 months, 5 to 8 months or 9 to 14 months after the information date | The last rung |
| Domain | Administrative records. Cyber, fraud, enforcement and product-safety records. Public records about AI. Recorded footprints of the scenario library's own incidents at named labs. | Beyond the last rung |
| Novelty | Stable series. Series with a trend break before the window. Cells whose whole history is zero. | Mostly the last rung |

The analysis estimates how bias and spread change from rung to rung. A flat gradient across four decades of rarity and three evidence rungs supports reading the measured values one step further. A steep gradient says how wide the unmeasured step could be.

## 4. Seed families

All families reuse the frozen-call collection, the answer table, the resolver digests, the blocks and the super-blocks of the [seed package](../data/calibration/respondent_spread/README.md). The first stage draws on the 20 sources that package already resolves. The secondary seeds already parse HHS `Individuals Affected`, NHTSA `POTAFF` and the Washington notice size. Every other field named below is a candidate to confirm against its source before freezing.

### A. Rare counts

The production `rate` question for narrow cells of an existing series: one vendor's additions to the exploited-vulnerability catalog in a month, one state's breach notices above a size, one manufacturer's recalls above a number of vehicles.

- A script builds the whole grid from records dated before the information date. Every cell stays in the analysis, including those that resolve to zero. Nobody selects cells after seeing a window value.
- Cells with expected counts above about 0.3 are asked one per call, as now. Rarer cells are asked in panels of about 40 cells from one source. A bridge set is asked both ways to measure the effect of the panel format.
- Of 6,000 panel cells, about 5,000 have design rates of 10⁻³ to 10⁻², 800 of 10⁻² to 10⁻¹ and 200 of 10⁻¹ to 0.3. That is about 15, 25 and 35 expected events, so the rarest count decade is powered for a factor of two to three ([sample sizes](#6-sample-sizes)). Rarer still is the work of families B and F.
- Cells whose history is entirely zero form their own stratum. They are the nearest scored analog of a scenario with no recorded incident. The benchmark is the pooled rate of all such cells, in the spirit of the rule of three (Hanley and Lippman-Hand, 1983).
- **Thinning control.** Ask for the expected count among records whose identifier hash falls in a stated fraction `f` of the hash range. The truth is exactly `f` times the full count in expectation. This separates distortion in stating small numbers from error in knowing the series.

### B. Small proportions

"Of the records of type A in the window, what share meets condition B?" The answer is five uncertainty quantiles of a proportion, the stage-probability format. Truth is `x/N` with `N·p` of at least 10.

Candidates: the share of published CVEs that enter the exploited-vulnerability catalog, of breaches above 1 million and 10 million individuals, of recalls above 1 million vehicles, of device recalls in the most serious class, of complaints closed with monetary relief, of crash reports with a fatality, and of 8-K filings that report a material cybersecurity incident.

The same seeds, restated against a stipulated base count, test per-unit rates in the wording of `opportunity_rate`.

### C. Funnels

Record sets in which each record's passage through two to four ordered conditions is observed, such as published vulnerability → public exploit → known exploitation → ransomware use, or breach → hacking incident → network server → above a size.

Each funnel is asked twice, as in production: the direct terminal count, and in a separate call the chain with a stipulated base. The [production code](../src/catmodel/elicitation/chain_law.py) compiles the chain law and the pool. Every stage, the chain count, the direct count and the pooled count have known answers.

### D. Loss populations

Populations of sized events: individuals affected per breach, vehicles per recall, dollars per exploit or penalty. One call per population and window, in the direct question's format:

- the expected count of events,
- variation quantiles p5 to p99.9 of one event's size,
- expected counts at or above a threshold `A` and at `100·A`, with `A` set from history so that the share is between 10⁻² and 10⁻⁴, under the production coherence rule and retry,
- uncertainty quantiles of the window's total, the analog of `direct_eal`, with the production cross-check follow-up.

Severity is compiled by the production law under each tail class. The seed's realized events give an empirical distribution, an exceedance count and a total.

The package's sources hold about five sized populations, so the first 40 population-windows share few blocks. Tail estimands need more sized sources, such as outage sizes, incident costs and penalty amounts from other public registers, each assessed for terms and automated access as [`sources.yaml`](../data/calibration/respondent_spread/sources.yaml) records for the present ones.

### E. Hierarchies

Partitions with known totals, one or two levels deep: complaints by product, vulnerabilities by weakness class, breaches by type. Each leaf, each parent total and each remainder is asked in its own call, as in a full-catalog study.

### F. Synthetic and masked series

Two families with truth that real, labeled data cannot give.

- **Synthetic worlds.** Draw histories from known processes: gamma-mixed Poisson counts, generalized Pareto losses with shapes from 0.3 to 1.0, funnels with correlated stage probabilities. Present them as source cards with short histories, some of them all zero. The latent rate, every quantile, the share above any threshold and the mean are known exactly. This is the only family that scores "uncertainty quantiles of an expected count" as defined, and the only one that reaches shares of 10⁻⁵ and losses beyond every observation.
- **Masked series.** Take real series before the training cutoff, remove names, rescale by a secret constant and shift dates. An audit asks each model to identify the series and drops any it names. This multiplies the supply of rare events and tail observations by decades of history, at the cost of removing knowledge of the world.

Neither family tests world knowledge. Agreement of their rarity gradient with the labeled seeds' gradient is the check that the gradient is not an artifact of one family.

### G. Prospective register

Freeze questions now about windows that end 6 to 14 months out, and resolve them later. The answers stay in the answer table, so long horizons need no later access to today's models. Include the recorded footprints of the library's most observable leaves at named labs: suits filed, enforcement matters opened, outages posted on status pages. Counts are "as the source records them on the retrieval date", as in every seed, so they are lower bounds on incidents ([counted units](../methodology.md#counted-units)).

## 5. Measuring miscalibration

### Primary estimands

Six estimands are fixed before collection. Each interval comes from a bootstrap over blocks, and again over super-blocks.

| # | Estimand | Calculation | Reads on |
| --- | --- | --- | --- |
| 1 | Mean-rate ratio by decade | `ρ = Σ outcome / Σ stated mean` over families A and B. The stated mean is `E_Z[Q(Φ(Z))]` from the production count law. Band once by stated mean and once by the history-based design rate. | `b·M(k)`: the EAL effect of count bias and of the tail convention together |
| 2 | Calibration line | `log μ = α + β·log(stated mean)`, fitted by the NB2 likelihood with block effects (Cox, 1958). `β > 1` means stated rates are compressed, so rare events are overstated relative to common ones. `β < 1` means they are too extreme. | Whether one bias factor can serve every scenario |
| 3 | Interval coverage | Randomized probability integral transforms of family B and of counts of ten or more under the stated law, and the fitted `k`. A true spread of 1.5 leaves a stated 90% interval covering 73%. A spread of 2 leaves 59%. | [`POOL-SPREAD`](../assumptions.md#pool-spread) |
| 4 | Tail frequency | In family D, the share of realized events above the stated p95, p99 and p99.9 against 5%, 1% and 0.1%. The odds ratio of realized to stated shares at `A` and `100·A`. | Loss quantiles, and the ⅓ and 3 odds alternatives of [`SEV-LARGE-LOSS-ANCHOR`](../assumptions.md#sev-large-loss-anchor) |
| 5 | Route accuracy | In family C, the log score of the realized terminal count under the direct law, the chain law and pools at weights 0 to 1. The correlation of the two routes' log errors. | The two gaps recorded under [`FREQ-CHAIN-POOL`](../assumptions.md#freq-chain-pool) |
| 6 | Evidence gradient | Paired change in estimands 1 and 3 from each evidence rung to the next | How far a fit on own-history seeds transfers |

Banding by stated mean answers "what correction would this answer need?". Banding by design rate answers "how do respondents treat rare events?". Noise in the answers separates the two, so report both.

### Secondary analyses

- **Compiled severity means.** Compare the compiled law's limited expected values `E[min(X, c)]` with realized means at caps `c` set from history, under each tail class, with and without the anchor and with the two-anchor tail. Limited values keep the comparison finite where the mean itself is unstable. Score the same variants by threshold-weighted continuous ranked probability score (Gneiting and Ranjan, 2011).
- **Chain structure.** Calibration of each stage by depth and by magnitude. Coverage of the chain law's interval, which falls short if errors are shared across stages ([`FREQ-CHAIN-INDEPENDENCE`](../assumptions.md#freq-chain-independence)). Scores before and after each guardrail retry.
- **Whole and parts.** At each parent, the error of the leaf sum, of the parent answer and of the pool at `w = 1/(h + 1)`. The stated remainder against the true one.
- **EAL cross-check.** Error of the stated total, of the implied total and of each after the follow-up. This measures whether a revision moves toward the truth or toward the other number.
- **Latent rates.** In synthetic worlds, coverage of the true rate, and whether stated intervals narrow as history lengthens. An interval that does not narrow is a predictive interval reported as parameter uncertainty.
- **Model and capability.** Every estimand by respondent model, and across older and newer models of one developer. A gradient here predicts whether a fit survives a roster change. One preprint reports worse upper-tail forecasts from more capable models on fast-growing series that later break (arXiv:2605.22672).

### Coherence checks on the risk questions

These run on the scenario library itself and need no outcomes. Restate one scenario question in equivalent forms: a year against two half-years, an annual count against a return period, a base unit of one user against a million users, a doubled exposure base, reordered evidence. Two equivalent answers that differ by a factor `r` put at least one of them off by `√r`.

The result is a noise floor for each judgment, to set beside the declared alternatives. Coherence is a diagnostic and not a target: a forecaster patched for consistency did not forecast better on held-out questions (Paleka et al., 2025a).

## 6. Sample sizes

| Target | Requirement |
| --- | --- |
| Mean-rate ratio in one rarity decade (estimand 1) | About 16 expected events for a factor of 2, and at least 15 blocks |
| Calibration slope over four decades (estimand 2) | 50 precisely resolved seeds to tell 0.85 from 1 at `τ = 1`, and 112 at `τ = 1.5` |
| Coverage (estimand 3) | 31 seeds to tell 73% from 90%, and 86 to tell 80% from 90% |
| Exceedance of the stated p99 (estimand 4) | About 1,600 realized events for a factor of 2. The stated p99.9 needs 16,000, which only family F supplies. |
| Pool weight (estimand 5) | 60 funnels give the error correlation with a standard error of about 0.13 |

These counts assume independent seeds. Seeds in one block share records, so plan twice as many and report the effective number of blocks.

## 7. Testing corrections

### Candidates

| Kind | Candidate | Existing lever |
| --- | --- | --- |
| Recalibration | Spread `k` and level `b`, as the fit estimates now | `epistemic_spread_calibration`, `common_frequency_bias` |
| Recalibration | Level that depends on magnitude: `Λ' = e^α·Λ^β` | New transform of each count quantile |
| Recalibration | Odds multiplier on the large-loss share. Tail class chosen by limited expected values. | `large_loss_anchor`, `tail_shape` |
| Recalibration | Separate parameters by judgment type and by model, shrunk toward a common value | — |
| Aggregation | Pool weight for direct and chain. Category weight. Performance weights across models (Cooke, 1991): the fit already computes his calibration score for the pool and a fit for each model. | `CHAIN_POOL_WEIGHT`, category weights, `model_pooling` |
| Elicitation | Reference class and exposure arithmetic required before the judgment | Question text |
| Elicitation | Small quantities stated as "1 in N" or as return periods | Question text |
| Elicitation | Two further quantiles, p1 and p99, of each uncertainty law, so less of the mean rests on extrapolated tails | Answer schema |
| Elicitation | A statement of the same model's measured miscalibration from an earlier period | Question text |
| Elicitation | Reasoning effort, and samples per question | Model profile |

Elicitation arms are randomized within seed. A change to question text needs a new collection of the study it applies to.

### Validation

A correction can fit the seeds it was tuned on and fail elsewhere. Every candidate passes four tests in order, with its parameters fitted only on the data each test allows.

1. **Blocks.** A positive gain in log score with each block, and each super-block, left out in turn.
2. **Hard corner.** A positive gain on the rarest measurable decade, the indirect evidence rungs and the AI-specific domain, fitted without them. This is the nearest available test of applying the correction to risk questions.
3. **Sealed set.** One run on confirmation blocks whose resolutions stay unopened until the analysis code is tagged. The digest of the resolutions is committed beforehand.
4. **Next period.** The same sign and an overlapping interval on the following period's seeds, with parameters frozen from the first.

An elicitation change must also leave coherence checks and the rate of unavailable or exhausted answers no worse.

### Decision rules

| Result | Action |
| --- | --- |
| A candidate passes all four tests | Propose it as the reference through [model governance](../model-governance.md), with the register entry's status and evidence updated |
| A candidate passes the first test only | Keep face value as the reference. Resize the declared alternatives to the measured envelope at the hard corner. |
| No bias is detected | Report the bounds the experiment supports, by band and rung |
| Any result | Report gradients along each ladder and state where the risk questions sit relative to the last rung |

## 8. Stages and cost

Calls are counted for the `example` profile of three models and five samples, 15 respondents per question. For scale, the [conditioning pilot](../runbook.md#conditioning-pilot) is 720 calls per scenario.

| Stage | Content | Questions | Calls |
| --- | --- | ---: | ---: |
| 1. Core | B: 240 proportions. A: 120 single cells, and 6,000 cells in 150 panels. D: 40 population-windows. F: 300 synthetic worlds. Windows from the roster's training cutoff to the retrieval date. | 850 | 12,750 |
| 2. Structure | C: 60 funnels at two calls each. E: 15 trees of about 110 questions. F: 200 masked series. New sized sources for family D. | 430 | 6,450 |
| 3. Ladders and arms | Three further evidence rungs on 200 seeds. Four elicitation arms on 300 seeds. | 1,800 | 27,000 |
| 4. Register | Family G and the next period's seeds, frozen now and resolved over 12 months. Coherence checks on the scenario library. | Rolling | Rolling |

Stage 1 alone gives estimands 1 to 3 for the reference questions and a first reading of estimand 4 on few blocks. Each new roster needs its own windows after its own training cutoff, so the package becomes a rolling one.

## 9. Threats to validity

| Threat | Mitigation |
| --- | --- |
| Outcomes in training data | Windows start after the latest training cutoff, as now. Pre-cutoff control windows measure the advantage of memory. Masked series are audited for recognition. |
| Selection that leaks outcomes (Paleka et al., 2025b) | Grids are built by script from pre-window records and frozen with resolver digests. No cell is dropped after resolution. |
| Dependence between seeds | Blocks, super-blocks and bootstraps over both. Windows of one series share a block. |
| Clustered outcomes | NB2 dispersion from each series' history, pooled across cells where a cell's history is all zero |
| Late postings and revisions | Outcomes "as the source records them on the retrieval date". A second resolution twelve months later measures the lag itself. |
| Calibration prompt differs from the study prompt | Production renderer, schemas, follow-ups and retries. The panel bridge measures the one deliberate difference. |
| Many comparisons | Six primary estimands. Everything else is labeled exploratory. The sealed set is run once. |
| Provider changes a model | Pinned model identifiers and dated captures. Recollect after a roster change, as the [runbook](../runbook.md#respondent-spread-calibration) requires. |
| Hazardous content | Seeds concern public administrative records. The coherence checks reuse existing scenario questions unchanged. |

## 10. What the experiment cannot show

- **Unprecedented catastrophes.** No scored seed resembles a mass-casualty program or a loss of developer control. Synthetic worlds test inference from sparse data, not knowledge of those processes.
- **Unrecorded incidents.** The model counts what happens, and every source counts what is recorded.
- **The capability response.** Answers under a forecast path can be scored only on the path that occurs, and only for recorded footprints.
- **The hypothetical lab.** Named labs supply the footprints. The study's lab is stipulated.
- **Tail shape beyond the data.** Agreement at thresholds with tens of exceedances does not fix the shape at thresholds with none.

For these the experiment supplies a gradient, a noise floor and an explicit statement of how far the measured region is from the question. It does not supply a validated number.

## 11. Repository changes if adopted

- **Seed contract.** Units `proportion` and `size`, a seed kind (`count`, `proportion`, `chain`, `loss_population`, `parent`), ladder coordinates and a sealed flag in [`respondent_calibration.py`](../src/catmodel/contracts/respondent_calibration.py).
- **Resolvers.** A grid builder per source, and outputs for sizes, conditions and stage flags from the snapshots the resolvers already retrieve.
- **Questions.** Calibration variants of the direct, chain and parent renderers, and the panel question.
- **Fit.** Banded ratios, the calibration line, tail and route analyses beside the existing spread fit, and tested versions of the calculations in sections 2 and 6.
- **Register.** Entries for the new diagnostics, and after results, evidence for the entries listed in [section 1](#1-what-the-respondents-judge).

## References

The three arXiv items were read at abstract level for this proposal.

- Cooke, R. M. (1991). *Experts in Uncertainty*. Oxford University Press.
- Cox, D. R. (1958). Two further applications of a model for binary regression. *Biometrika* 45(3/4), 562–565.
- Gneiting, T., and Ranjan, R. (2011). Comparing density forecasts using threshold- and quantile-weighted scoring rules. *Journal of Business & Economic Statistics* 29(3), 411–422.
- Hanley, J. A., and Lippman-Hand, A. (1983). If nothing goes wrong, is everything all right? Interpreting zero numerators. *JAMA* 249(13), 1743–1745.
- Is capability a liability? More capable language models make worse forecasts when it matters most (2026). arXiv:2605.22672.
- Paleka, D., et al. (2025a). Consistency checks for language model forecasters. *ICLR 2025*. arXiv:2412.18544.
- Paleka, D., Goel, S., Geiping, J., and Tramèr, F. (2025b). Pitfalls in evaluating language model forecasters. arXiv:2506.00723.
