# Chain decomposition experiment

**Proposed design. No answers have been collected.** Every number below comes from [`chain_decomposition_design.py`](../scripts/chain_decomposition_design.py), which calls no provider. The numbers size the experiment and describe no respondent.

[The question](#the-question) · [The measure](#the-measure-chain-weight) · [What the simulation shows](#what-the-simulation-shows) · [Design](#design) · [Size](#size) · [Phases](#phases) · [Limits](#limits)

## The question

Each scenario's annual count is estimated twice and [pooled](../methodology.md#combining-the-counts). A respondent gives a direct count. In a separate call it estimates an [event chain](../methodology.md#event-chain): opportunities per base unit and the probability of each stage given the stages before it. The chain count is their product, and the final count is the geometric mean of the two at each quantile.

Nothing measures whether this helps. The register lists each chain's structure as a judgment [without matched data](../assumptions.md#freq-event-chain), the pool's weight of one half as an [initial estimate](../assumptions.md#freq-chain-pool) and the correlation of the two estimates' errors as an unmeasured gap. The [first limitation](limitations.md#1-the-risk-judgments-come-from-llms-and-cannot-be-backtested-in-general) says the same of every rule that combines one respondent's judgments.

The experiment asks three questions about counts whose outcomes are known.

1. Is a chain count closer to the outcome than a direct count?
2. Under which conditions does the answer change?
3. Does the pool beat both, and is one half the right weight?

Like the [respondent spread calibration](../methodology.md#respondent-spread-calibration), it is a diagnostic. No setup would read its result.

## The measure: chain weight

One number answers all three questions. For one respondent and one question, take the log error of each count's median against the outcome, each with one half added so that a zero is finite.

```text
e_D = ln(direct p50 / outcome)
e_C = ln(chain p50 / outcome)
gap = e_C − e_D = ln(chain p50 / direct p50)
```

A pool with weight `w` on the chain has log error `e_D + w·gap`. The weight that minimizes its mean square over questions is the **chain weight**.

```text
w* = −mean(e_D · gap) / mean(gap²)
```

It is the slope, through the origin, of `ln(outcome / direct p50)` on `ln(chain p50 / direct p50)`. When the chain count disagrees with the direct count by some factor, `w*` is the share of that factor the outcome follows. Zero means the disagreement is noise. One means the chain is right. The model assumes one half.

The gain from pooling follows from `w*` and the size of the disagreement.

```text
MSE(direct) − MSE(pool at w) = mean(gap²) · (2·w·w* − w²)
```

| At the model's weight of 0.5 | Value |
| --- | --- |
| Gain over the direct count alone | `mean(gap²) · (w* − 0.25)` |
| Gain over the chain count alone | `mean(gap²) · (0.75 − w*)` |
| Loss against the best fixed weight | `mean(gap²) · (w* − 0.5)²` |

So the pool beats the direct count when `w*` is above 0.25 and beats the chain count when it is below 0.75. Three properties make `w*` the primary measure.

- **Outcome noise cancels.** A realized count varies around its expected value. That variation enters `e_D` and `e_C` alike and drops out of `gap`. It widens the estimate without biasing it.
- **It isolates location.** The chain and direct laws also differ in width. Width is the subject of the [spread calibration](../assumptions.md#pool-spread), and the chain law is [compared on medians](../src/catmodel/elicitation/chain_law.py) by design.
- **It splits by condition.** Estimating `w*` within an arm or stratum shows where chains help.

Secondary measures cover the whole law: the NB2 log score the spread fit uses, coverage of p5 to p95, and the spread and level factors refitted with each route's law in place of the direct answer. EAL depends on a law's mean, so the level factor matters as much as the median.

## What the simulation shows

`regimes` passes synthetic respondents through the production `chain_count_law` and `pooled_count`. Each row stipulates how large each judgment's error is. Stages count the chain's probabilities, the terminal one included. A direct error of 0.4 matches a mechanical forecaster that sees the target's own history (`benchmark` gives 0.36 to 0.49 on the committed seeds). A direct error of 1.2, a miss by a factor of 3.3, stands in for a target with no history.

| Regime | Stages | RMSE direct | RMSE chain | RMSE pool | Chain bias | Error correlation | Chain weight | Coverage direct | Coverage chain | Coverage pool |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Informed direct | 1 | 0.40 | 0.53 | 0.34 | -0.01 | 0.05 | 0.36 | 89% | 87% | 97% |
| Informed direct | 2 | 0.40 | 0.61 | 0.36 | -0.01 | -0.01 | 0.31 | 90% | 88% | 97% |
| Informed direct | 3 | 0.41 | 0.69 | 0.40 | -0.07 | 0.00 | 0.26 | 89% | 89% | 97% |
| Uninformed direct | 1 | 1.22 | 0.78 | 0.71 | -0.04 | -0.03 | 0.71 | 89% | 88% | 98% |
| Uninformed direct | 2 | 1.22 | 0.92 | 0.75 | -0.10 | -0.03 | 0.64 | 89% | 88% | 97% |
| Uninformed direct | 3 | 1.21 | 1.06 | 0.80 | -0.12 | -0.00 | 0.56 | 90% | 87% | 97% |
| Uninformed direct | 4 | 1.22 | 1.17 | 0.83 | -0.22 | -0.04 | 0.52 | 89% | 87% | 98% |
| Uninformed direct, shared level | 2 | 1.21 | 0.91 | 0.93 | -0.09 | 0.52 | 0.77 | 90% | 88% | 93% |
| Uninformed direct, coupled stages | 3 | 1.20 | 1.40 | 0.91 | -0.08 | -0.02 | 0.43 | 90% | 75% | 95% |
| Uninformed direct, shaded stages | 3 | 1.19 | 1.55 | 0.99 | -1.09 | 0.03 | 0.37 | 90% | 70% | 93% |
| Uninformed direct, overconfident | 2 | 1.22 | 0.94 | 0.77 | -0.02 | 0.01 | 0.63 | 58% | 55% | 73% |

These rows follow from the stipulated errors. They show which quantities decide the answer, and so what the experiment must measure.

- **A chain helps when the direct judgment is poorly informed.** Component errors add, so each stage costs accuracy. With an informed direct count the chain is worse from the first stage. With an uninformed one it stays better through four stages, by a margin that shrinks from 0.44 to 0.05.
- **The equal pool is robust to independent errors.** It matches or beats the direct count in every row and beats both routes in every row but one. Pooling stops paying when the chain is about 1.7 times as noisy as the direct count.
- **Shared errors remove the pool's gain.** When the direct count and the opportunity rate miss together, the pool is no better than the chain alone.
- **Coupled or shaded stages hurt the chain.** Stage errors that move together widen the chain's error past the direct count's, and its interval covers 75% in place of 90%, because [recomposition assumes independence](../assumptions.md#freq-chain-independence). Shading each stage down by 0.4 in log-odds lowers a three-stage count by a factor of about three.
- **Long chains run low under symmetric log-odds errors.** `ln p` is concave in log-odds, so stage errors with no bias in log-odds already pull a four-stage product down by 0.22 in logs, about 20%.
- **The pool is wider than its error.** It keeps the two laws' average width while independent errors partly cancel, so it covers 97%, and it recovers some coverage from overconfident respondents.

### Hypotheses

Each is stated before collection, with the result that would count against it.

| | Hypothesis | Counts against it |
| --- | --- | --- |
| H1 | Without the target's history, the pool beats the direct count: `w*` is above 0.25. | An interval for `w*` wholly below 0.25 |
| H2 | `w*` is higher without the target's history than with it. | A difference whose interval lies below zero |
| H3 | A finer chain for the same target gives a lower count than a coarser one. | A mean log ratio whose interval excludes negative values |
| H4 | A respondent's stage errors move together, so the chain law covers less than its direct law. | Stage error correlations and coverage gaps whose intervals include zero |

H1 and H2 follow MacGregor and Armstrong (1994, *International Journal of Forecasting*), who found that decomposition helped for extreme and uncertain quantities and could harm otherwise. H3 follows the finding that people judge a conjunction as a whole to be more probable than the product of its parts (Bar-Hillel, 1973, *Organizational Behavior and Human Performance*). It predicts a direction only. Scoring both chains against the outcome shows which is closer.

## Design

### Questions

Each question is a count over a window with a known outcome, as in the [calibration seeds](../data/calibration/respondent_spread/README.md), with four further requirements.

1. **Every stage resolves.** One frozen resolver computes the opportunity count, each stage's frequency among the records that passed the earlier stages, and the final count, all from one snapshot. The realized chain then multiplies out exactly, and each stated probability has its own outcome.
2. **The chain mirrors the library's.** It has a stipulated base count, an opportunity rate and two to four probabilities: one to three authored stages and a final qualifying one, as every scenario's chain has. Where the source allows, the final stage is a size threshold, like the library's loss threshold.
3. **Questions form ladders.** A source gives up to three nested questions, one per rung, in one block. Deeper rungs are rarer, so realized counts span single digits to thousands.
4. **No model has seen the window.** Windows follow the latest training cutoff of the roster, or answers are collected before the window closes.

Candidate ladders use sources the seed package already resolves. Stages in bold use fields today's resolvers read. Check every other field against its source before freezing the question.

| Source | Opportunity | Stages, the last a threshold where possible |
| --- | --- | --- |
| CISA KEV | Vulnerability added to the catalog | **Vendor is Microsoft**; marked as used in ransomware campaigns |
| NVD | CVE record published | **Description contains "prompt injection"**; severity high or critical |
| NVD | CVE record published | Severity critical; listed in KEV by retrieval |
| HHS OCR | Breach report submitted | Hacking or IT incident; on a network server; **100,000 or more individuals** |
| openFDA | Device recall event reported | **Reason mentions software**; Class I |
| NHTSA recalls | Vehicle recall campaign received | **Component contains SOFTWARE**; **100,000 or more vehicles** |
| NHTSA SGO | Automated-driving crash report | Any injury reported; hospitalization or death |
| GitHub advisories | Advisory reviewed | Severity critical; ecosystem npm |
| CFPB | Money-transfer complaint received | Issue is fraud or scam; closed with monetary relief |
| OFAC | Entry added to the SDN list | Entry is an individual; under a cyber program |

The committed vintage already holds five chains of a rate and one probability, because five seeds count a share of other seeds' records (`benchmark`). They need no new resolver, and they are shorter than any chain in the library.

| Target seed | Opportunities resolved | Target resolved | Stage frequency | In the seeds' history |
| --- | --- | --- | --- | --- |
| `kev-microsoft-additions-2026q3` | 100 | 12 | 0.1200 | 0.1768 |
| `nvd-prompt-injection-cves-2026q3` | 36,958 | 37 | 0.0010 | 0.0008 |
| `cisa-ics-medical-advisories-2026q3` | 151 | 7 | 0.0464 | 0.0373 |
| `nhtsa-software-recalls-2026q3` | 201 | 15 | 0.0746 | 0.0844 |
| `fda-device-software-recall-events-2026q3` | 305 | 30 | 0.0984 | 0.0911 |

### Arms

Every question is asked on both routes at both evidence levels. Calls are stateless, so one respondent can answer all four without one answer shaping another.

| Factor | Levels | Purpose |
| --- | --- | --- |
| Route | Direct count; event chain | The comparison |
| Evidence | With history: the opportunity's and the target's past counts. Without history: definitions and the source's description only. | Whether a chain helps more when the direct judgment has no base rate. The library's questions have none. |

Both routes see the same evidence within a level. Otherwise the comparison would mix the route with the information given.

Two more chain variants test the chain's structure. They are asked without history on one question per block whose chain has two or more probabilities. Neither needs an outcome, because each compares two chain counts for one target.

| Variant | Change | Tests |
| --- | --- | --- |
| Coarse | Merge all stages into one that states their conjunction | Whether more stages lower the count (H3) |
| Reordered | Swap two stages whose conjunction is the same either way | How much an arbitrary authoring choice moves the count |

Any difference between two valid chains for one target bounds the chain's error from below. If two orderings differ by a factor `F` on average, at least one misses by `√F`.

### Prompts and respondents

- **Direct.** The existing [calibration question](../src/catmodel/calibration/respondent_questions.py), with the evidence card of its level.
- **Chain.** The study's [chain question](example-questions/chain.txt) wording: opportunity, counting rule, base count, stages and the instruction not to work back from an overall count. The [guardrail retry](../assumptions.md#freq-chain-guardrail) runs as in a study, and the analysis reports the chain before and after it.
- **Respondents.** The study's profile, three models with five samples each. Match its roster, reasoning effort and output budget, as the [spread calibration](../runbook.md#respondent-spread-calibration) does.

### Analysis

Each case is one respondent's answers to one question at one evidence level. `chain_count_law` recomposes its chain at the stipulated base count and `pooled_count` pools it, exactly as a study does. Cases are weighted so that each model has equal mass on each question ([`POOL-WEIGHTS`](../assumptions.md#pool-weights)). A case without a chain answer keeps its direct count, as in a study. Its gap is zero, so it leaves `w*` unchanged.

| Step | Estimate | Reading |
| --- | --- | --- |
| Primary | `w*` at each evidence level | H1 and the two thresholds, 0.25 and 0.75 |
| Moderation | `w*` without history minus `w*` with it | H2 |
| Structure | Mean `ln(fine p50 / coarse p50)`, the spread of `ln(order A p50 / order B p50)` and each variant's error against the outcome | H3, the chain's structural noise and which structure is closer |
| Stages | Each stated rate and probability against its realized value: log-odds error by position, its correlation across stages, and coverage of p5 to p95 | H4, and where a chain's error sits |
| Law | NB2 log score, coverage and refitted spread and level, by route and for pools of weight 0 to 1 | Whether the median result holds for the whole law |

Intervals resample whole blocks, as the spread fit does, at the same 5% and 95% percentiles, with the super-block bootstrap as a check. The fit's leave-one-block-out step gives an out-of-sample `w*`.

Report these splits without a test: number of stages, realized count, the direct law's width, the size of the gap, guardrail trips, respondent model, and the direct answer's stated method (`construction` or `direct_judgment`). A direct answer built by construction is itself a decomposition the respondent chose.

Score two mechanical forecasters beside every route: the last period's count and a log-linear trend. They show whether a respondent with history adds anything to extrapolation.

## Size

`power` simulates the experiment and estimates `w*` with its block-bootstrap interval. It stipulates that a block's questions share 30% of each error's variance and that outcome noise has a log standard deviation of 0.25.

| Truth | True weight | Questions | Blocks | SD of estimate | Interval half-width | Interval holds truth | Wholly above 0.25 | Wholly below 0.75 | Excludes 0.5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Chain as good as direct | 0.50 | 60 | 20 | 0.10 | 0.16 | 86% | 80% | 80% | 14% |
| Chain as good as direct | 0.50 | 90 | 30 | 0.08 | 0.13 | 87% | 92% | 93% | 13% |
| Chain better | 0.73 | 60 | 20 | 0.10 | 0.14 | 84% | 100% | 11% | 80% |
| Chain better | 0.73 | 90 | 30 | 0.08 | 0.12 | 87% | 100% | 12% | 92% |
| Chain noisier | 0.11 | 60 | 20 | 0.08 | 0.13 | 86% | 0% | 100% | 100% |
| Chain noisier | 0.11 | 90 | 30 | 0.07 | 0.11 | 87% | 0% | 100% | 100% |
| Routes nearly redundant | 0.50 | 60 | 20 | 0.23 | 0.34 | 85% | 37% | 34% | 15% |
| Routes nearly redundant | 0.50 | 90 | 30 | 0.18 | 0.28 | 86% | 46% | 44% | 14% |
| Chain shaded down | 0.46 | 60 | 20 | 0.09 | 0.15 | 86% | 72% | 93% | 19% |
| Chain shaded down | 0.46 | 90 | 30 | 0.08 | 0.12 | 85% | 86% | 98% | 20% |

- **Use 90 questions in 30 blocks.** If the truth is one half, the interval then clears each threshold in about nine experiments in ten. At 60 questions in 20 blocks it does so in eight. The committed vintage's size, 43 questions in 18 blocks, gives seven.
- **The interval is slightly narrow.** A nominal 90% interval holds the truth about 86% of the time at these sizes. Report that beside every interval.
- **Redundant routes are hard to weigh and matter little.** If the two errors correlate at 0.8, the weight's interval is twice as wide. The pool's gain, which scales with `mean(gap²)`, shrinks in step.
- **Five questions measure nothing about `w*`.** Its standard deviation is at least 0.35 at the pilot's size.
- **H2 needs the larger size.** The difference between two arms has up to 1.4 times one arm's standard deviation: about 0.11 at 90 questions and 0.14 at 60. The regimes above differ by about 0.3.

The structure variants compare two chains for one target, so no outcome noise enters. Their standard error is the standard deviation of the log ratio over the square root of the number of blocks.

| Collection | Initial calls |
| --- | --- |
| 90 questions × 2 routes × 2 evidence levels × 15 respondents | 5,400 |
| 30 questions, one per block × 2 chain variants × 15 respondents | 900 |
| Pilot: 5 questions × 2 routes × 2 evidence levels × 15 respondents | 300 |

For scale, one spread calibration asks 735 questions. Three samples per model would cut every row by 40%. Decide that from the pilot's within-model variation.

## Phases

1. **Pilot on the committed vintage.** Ask the five nested pairs on both routes at both evidence levels. The pilot checks the chain question's wording, parse and guardrail rates, and replaces the stipulated error sizes above with measured ones. It supports no conclusion about `w*`. Use only models whose training cutoff is on or before 2026-06-30.
2. **Confirmatory vintage.** Author about 30 ladders with resolvers. Freeze the questions, the resolvers and this analysis before any outcome is retrieved. Collect before the windows close where the calendar allows, which also removes the committed vintage's [non-blind selection](../data/calibration/respondent_spread/README.md#known-weaknesses).
3. **Checks inside the library.** The structure variants need no outcome, so they can be asked of a few scenarios directly. Existing study captures already hold every case's gap, which gives `mean(gap²)` by scenario and number of stages at no cost.

The script holds the estimators. Collection still needs three additions.

| Addition | Reuses |
| --- | --- |
| Chain definitions for seeds: base count, opportunity and stages, with each stage's resolved frequency | The seed package's resolvers and assembler |
| A chain question and answer for seeds, and the evidence switch | The study's chain wording and answer contract, and the calibration's frozen-call collection |
| An analysis command | `chain_count_law`, `pooled_count`, the spread fit's likelihood and this script's `chain_credence` |

### Reading the result

A change to the model goes through [governance](../model-governance.md). The experiment would support these proposals.

| Result without history | Proposal |
| --- | --- |
| Interval for `w*` inside 0.25 to 0.75 | Keep the weight. Record the measured weight and error correlation in [`FREQ-CHAIN-POOL`](../assumptions.md#freq-chain-pool). |
| Interval wholly below 0.25 | Lower the weight, or report the chain count as a comparison only. |
| Interval wholly above 0.75 | Raise the weight. |
| Finer chains give lower counts | Limit stages in [new scenarios](adding-a-scenario.md) and review the library's three- and four-probability chains. |
| Stage errors move together | Give [`FREQ-CHAIN-INDEPENDENCE`](../assumptions.md#freq-chain-independence) a measured coupling as its alternative. |

## Limits

- **Transfer.** The questions count public records with stable definitions. Scenarios count rare AI incidents, and their stages include judgments with no observable analogue, such as an attacker's gain over having no model. The arm without history is the nearer comparison, but respondents still know these sources from training. A result here bears on the method and leaves any one scenario's count untested.
- **Authored chains.** The experiment tests chains as its authors wrote them. A poor chain and a poor respondent look alike. The structure variants separate them only in part.
- **One roster, one period.** As with the spread calibration, the result describes the collected models' answers in one window.
- **Medians.** `w*` scores medians, and EAL uses means. The law-level measures cover the difference and carry more noise.
- **Small counts.** A question that resolves near zero carries little information. Ladders should reach rare counts without stopping there.
- **Selection.** Unless collection precedes the windows, the authors can see outcomes while choosing questions.
