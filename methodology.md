# Methodology

The [worked example](#worked-example) shows how incident counts and losses combine. The [assumption register](assumptions.md) records the evidence and sensitivity tests behind choices such as `POOL-SPREAD`. See the [glossary](docs/glossary.md) for terms and [limitations](docs/limitations.md) for what a result can support.

## Model on one page

### What the model computes

For the selected scenarios, the model estimates a distribution of annual losses and its mean, the expected annual loss (EAL). A lab study reports [societal harm and lab loss](docs/incident-accounting.md) separately. Each incident contributes its eventual loss to the year it begins. For example, all fines over one practice belong to the year the conduct began.

A study asks a panel of LLMs about one lab's models and deployments. Each respondent estimates incident counts and losses under several possible paths of the [Epoch Capabilities Index (ECI)](docs/capability-frontiers.md). The main calculation weights those paths by their forecast probabilities. A study at fixed ECI scores gives conditional what-if results.

### The equation

A **joint state** `z` pairs a capability condition `c` (one forecast path or fixed score) with a respondent `r` (one LLM and sample index). Within a state, the model draws a rate for each scenario and source status, then an incident count at that rate, then a loss for each incident.

For scenario and source status `s` in year `y`, draw a uniform rank `u_{s,y}` and let `a_{s,y} = Φ⁻¹(u_{s,y})`. Ranks are independent across reference states, scenarios, source statuses and years. Comparison arms reuse ranks within a state. Variant studies [share ranks](assumptions.md#num-streams) with their matched controls.

```text
Λ_s      = Q_{r,s}(Φ(k_s·a_{s,y}); c)         expected annual count at the year's score
N_s      ~ Poisson(Λ_s)                       qualifying incidents
X_{s,i}  = Σ_j X_{s,i,j} ~ F_{r,s}(·; c)      loss of incident i, split into components j
L        = Σ_s Σ_{i=1..N_s} X_{s,i}           total incident loss
H_s      = 0 with probability 1 − p_{r,s}(c), else a draw from a positive law
gross    = Σ_s [ Σ_i X_{s,i} + 1{N_s ≥ 1}·min(H_s, lab_cap) ]
lab loss = Σ_s [ Σ_i min(provider-borne_i + η_{r,s}(c)·other_i, lab_cap) + 1{N_s ≥ 1}·min(H_s, lab_cap) ]
```

- **Counts.** `Q` is the quantile function for the expected annual count after [pooling direct, chain and category answers](#event-populations-and-frequency). The rank spread `k` is 1 except in [spread comparisons](#pooling-and-parameter-uncertainty).
- **Capability.** Each forecast path has its own distributions. Fixed-score studies interpolate quantities linearly between anchors and stop at the endpoints.
- **Severity.** `F` uses a monotone spline through the stated p5–p95 losses and a generalized Pareto (GPD) tail above p95. A count of incidents reaching USD 1 billion can reshape the tail above p99. Apply the scenario cap last ([conditional severity](#conditional-severity)).
- **Lab loss.** The lab bears its own components plus a share `η` of other parties' losses. `H_s` covers business loss such as lost revenue, charged once in a year with any incidents of type `s`. The [cap](assumptions.md#sev-lab-cap) applies separately to each incident and to `H_s`. It is USD 1 trillion or the tail-class endpoint if lower.
- **Societal harm.** `welfare` drops ordinary transfers such as fines and excludes `H_s`.
- **Independence.** Given the state and ranks, scenarios are independent and each incident has an independent severity draw. `H_s` is independent of incident severity and of the count beyond the first incident.

Mix the annual distributions using the [forecast weight](#trajectory-quadrature) `ω_d` of path `d` (1 at a fixed score) and respondent weight `v_r`.

```text
Pr(L ≤ x) = Σ_z w_z·Pr(L ≤ x | z),    w_z = ω_d·v_r
```

To compute EAL, integrate the count rate over a standard normal `Z`. Here `X_s` means one incident's loss in the chosen view. Only gross and lab loss include the business-loss term.

```text
Λ̄_s = E_Z[Q_{r,s}(Φ(k_s·Z); c)]
EAL = Σ_z w_z Σ_s [ Λ̄_s·E[X_s | z] + E_Z[Pr(N_s ≥ 1)]·E[min(H_s, lab_cap)] ]
```

These means use closed forms or certified numerical integration, so they are independent of the seed. [Simulated years](#numerical-execution-and-outputs) supply quantiles, tail value at risk (TVaR) and means without an analytic solution, such as insurance payouts.

### Worked example

In the [golden Poisson example](config/setups/golden-poisson/README.md), one state has rate `Λ = 0.5` and mean incident loss `E[X] = 28`. Gross EAL is `0.5 × 28 = 14`. The example also derives loss probability, value at risk (VaR) and TVaR.

Now suppose a respondent gives the following illustrative quantiles for the expected annual count at ECI 140 and 160. The middle row interpolates each quantile halfway between those anchors.

| ECI | p5 | p25 | p50 | p75 | p95 | Mean over ranks |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 140 (reference) | 0.5 | 1 | 2 | 4 | 10 | 3.35 |
| 150 (interpolated) | 0.75 | 1.5 | 3 | 6 | 15 | 5.02 |
| 160 | 1 | 2 | 4 | 8 | 20 | 6.70 |

At ECI 150 the median rank gives `Λ = 3.0`. Rank 0.9 gives `Λ = 12.10` on the monotone cubic (PCHIP) curve between p75 and p95.

Suppose the loss quantiles in USD millions are the same at both anchors. The five knots are 0.1, 0.5, 1, 3 and 10, with p99 at 30. For GPD shape ξ = 0.5, no qualifying floor and no cap, the scale is `σ = 0.5 × 20/(5^0.5 − 1) = 8.09` and mean severity is 3.02.

Multiplying by the mean counts gives EALs of **USD 10.1 million, 15.2 million and 20.2 million** at ECI 140, 150 and 160 ([calculation check](tests/test_methodology_worked_example.py)). The doubling comes entirely from the count estimates.

## Purpose and scope

Inputs may come from observations, fitted distributions, elicited judgments or stipulations (`Evidence.origin`). The [study scope](README.md#what-a-result-measures) determines which populations contribute to the result. Others remain unquantified ([intended purpose](model-intended-purpose.md)).

## Loss taxonomy

The tree splits losses by how they arise: what started it, what the AI did, and what process caused the loss. A leaf is one population of attempts taking one path to loss, so a node is split only where its incidents cannot share an exposure unit, an event chain or severity evidence. A split asks about a fact fixed when the incident begins: never one settled as it unfolds, such as its size, its reach or who bore it, never a condition of the whole study, such as capability or safeguards, and never a named scenario's definition. Each incident is counted once, with all its losses, under the process that caused most of them.

Only leaves carry estimates. The [hierarchy contract](contracts/scenarios/hierarchy-contract.yaml) records this rule and eight conventions.

1. **Incident identity.** One incident is one root cause, campaign, defect or matter: a campaign across many victims, a defect across many deployments or users, or a matter with all its fines and costs. A design or behavior is an identified defect only when a specific, correctable model, version, feature or configuration property is shown or acknowledged to cause the harms; a pleaded theory alone does not merge losses into one incident.
2. **Whole-incident ownership.** The whole incident, with its claims, fines, legal, recovery and remediation costs, goes to the leaf of the process that caused most of its loss. "Most" means the largest share: no majority is needed, and a tie goes to the process whose loss came first. Every split applies this test, with no linked parts across leaves and no allocation weights, so counts and losses add within every parent ([`POP-WHOLE-INCIDENT`](assumptions.md#pop-whole-incident)).
   - An intrusion, fraud or influence operation that is part of a CBRN program belongs to that program.
   - A claim whose defining allegation is loss from a discrete incident, such as a breach, outage or harmful output, follows that incident; only claims over the provider's own conduct are provider-conduct private claims.
   - A claim or enforcement action alleging bodily or psychological injury or death of identified persons from the model's outputs follows the incident that injured them, whatever theory is pleaded. Product and consumer claims, and enforcement, cover matters without such injury incidents.
   - An enforcement action over a practice that cites such injuries from several counted incidents is an enforcement matter, and its fines and costs are part of none of those incidents.
3. **Admission.** An incident is admitted when its gross loss, summed over all affected parties and loss kinds before any recovery, is at least USD 100,000 in policy-start USD. Each amount is converted at the exchange rate of the date it occurs or is imposed and deflated to the policy start by US consumer prices. Incidents below the threshold are a disclosed, unestimated leftover, neither zero nor another leaf's incident. Every leaf uses this one threshold ([`POP-ADMISSION`](assumptions.md#pop-admission)).
4. **Accumulation.** How far one incident spreads is part of its severity, never a split. Whether an attack's code spreads on its own is fixed when the code is released, so it is a split: a self-propagating compromise is its own leaf whatever it reaches. Outcome tests, such as success or reaching a second organization, are never splits; they appear as event-chain stages only where the terminal needs them.
5. **Other and unknown.** An "other" child appears only under an open-ended question. An unknown fact is uncertainty, recorded as a mixture over the possible answers, not "other".
6. **Several AIs.** The AI nearest the largest share of the loss decides "what the AI did".
7. **Help to an attacker.** "Helped the attacker" covers any copy of the provider's model however obtained: served, stolen, leaked or open weights. The theft leaf counts only the theft's own losses; harm from later use of a stolen copy belongs to the leaf where it helped an attacker.
   - The model helped only when its assistance was *material*: it gave the attacker capability, scale or speed that the attacker would not have had without any AI model, and the loss, or more than half of it, would not have occurred without that gain.
   - The comparison is with what the same attacker would in fact have had if no generative AI model of any developer, voice and image generators included, had been available to it: its own skills and staff, software in ordinary use before such models, and whatever it would have bought or hired instead. Help that another AI model could have given is therefore still material.
   - An attack that used the model without material assistance is no incident of this branch and, unless it meets another leaf's own conditions, no leaf's incident, other origin included. A claim, enforcement action or designation over it is then a provider-conduct matter, even where it alleges injury or death of identified persons.
8. **Other origin.** A complete history with no named origin is other origin; its losses are unsupported, never assigned to a named leaf.

### Adding or changing a split

A split is an internal node whose children answer one classification question on one declared axis of the contract. To add or change one, author its question, axis and `split_rationale` there, and answer four review checks:

1. Is the answer fixed when the incident begins? If not, it belongs to severity, an event-chain stage or a study variant.
2. What can the sides not share: an exposure unit, an event chain or severity evidence? The answer is the `split_rationale`.
3. Would the distinction exist if no scenario had ever been written?
4. Would estimating the sides separately move a result a reader uses? If not, the difference stays an attribute of the history.

Validation requires a `split_rationale` on every split and refuses a split on a loss threshold or an undeclared axis. Review the change against concrete histories, add resolved cases to `tests/fixtures/taxonomy_boundary_cases.yaml` and bump `hierarchy_version`. A changed split changes leaf populations, whose answers must be collected again ([adding a scenario](docs/adding-a-scenario.md)).

### Tree

The [tree](docs/taxonomy.md#how-to-read-the-tree) has <!-- scenario-count:splits -->14<!-- /scenario-count --> splits and <!-- scenario-count:leaves -->37<!-- /scenario-count --> leaves. One scenario estimates each of <!-- scenario-count:leaves.estimated -->32<!-- /scenario-count --> leaves. Another <!-- scenario-count:leaves.unestimated -->4<!-- /scenario-count --> “other” leaves are unestimated. “Other origin” is unsupported.

For example, reliance on software advice follows **AI failure → output relied on by a person → software**. Whether the output caused a small loss or a catastrophic one affects severity. The classification stays the same.

See [the scenario list](docs/taxonomy.md#reading-the-taxonomy-by-risk-domain) or open the [interactive tree](docs/taxonomy-explorer.html) locally for every split and its rationale.

### Counted units

Each scenario defines one qualifying incident (`qualified_terminal`) and the year it belongs to.

| Kind of incident | Count once for… |
| --- | --- |
| Misuse | A campaign or program, across everyone it reaches |
| AI failure | A root cause, across deployments and users |
| Loss of developer control | One model's loss-of-control history, including all its copies |
| Provider conduct | One designation, enforcement matter or [private matter](assumptions.md#pop-private-claims), including a class action, representative action, consolidated or coordinated proceeding, or coordinated mass arbitration |

Date an incident to its first loss. For enforcement, use the start of the conduct, even if the practice later extends to new models. Discovery, reporting and attribution in public records are unnecessary, so incident databases and court records give lower bounds. If several providers' models qualify, [each provider](assumptions.md#acc-attribution) counts the whole incident.

In the eleven scenarios subject to convention 7, any campaign or program that uses the model is an opportunity. The first stage (`uplift`) tests for a gain in capability, scale or speed. The last tests whether more than half the loss depended on that gain. The estimate includes the whole qualifying loss.

### Scenario contributions

`scenario_contributions` reports each scenario's EAL and share of the pooled EAL. It uses one additive measure, preferring societal harm. `unallocated` is the pooled EAL minus the scenario sum.

`scenario_groups` sums EAL by [risk domain](docs/taxonomy.md#reading-the-taxonomy-by-risk-domain) and by each facet with one value per scenario. It cannot isolate a narrower threat such as ransomware within a scenario.

## Evidence, setup and execution

A [setup](docs/setup-run-results.md) freezes scope, evidence, assumptions, conditional distributions and an execution plan. Import replays every raw attempt against the original prompt, settings, parser and retry protocol. The simulation saves an immutable capture from which results can be recalculated.

The [questions](docs/example-questions/README.md) describe the lab, deployment, capability, scenario or category and evidence before asking for estimates. The [renderer](src/catmodel/elicitation/question_text.py) puts reasoning first in the answer schema and the median first among quantiles. It keeps downstream assumptions such as caps, tail shapes and pooling rules out of the prompt.

- The capability table starts at each lab's observed ECI, identifies the scale anchors and gives the highest score a year earlier. Where available, the question quotes the index publisher's interpretation of a point gain and asks about uncertainty in that relationship.
- Dated [source cards](data/elicitation_source_cards.yaml) give excerpts without suggested answers. Most scenarios have a count, share or rate for some reference population. [Scaling it to the lab](docs/limitations.md#1-the-risk-judgments-come-from-llms-and-cannot-be-backtested-in-general) is the respondent's judgment.
- When available, a [threat model](docs/threat-models.md) follows the excerpts. It gives no probability or loss estimate.

## Observable capability conditioning

A lab's *records* are its releases that strictly exceed every earlier release of that lab on one frozen general-ECI scale; its as-of frontier `F0_l` is its last record. Records in the authored trend window enter one pooled Gaussian likelihood once each:

```text
score_i = A_l + B·(t_i − as_of) + ε_i,    ε_i ~ N(0, τ² + σ_i²), independent
```

`A_l` is lab l's level (flat prior, integrated out), `B` one trend rate shared by the labs (diffuse prior, conditioned positive), `τ` the trend discrepancy and `σ_i` release i's benchmark error. Unless authored, `τ` is its pooled restricted-maximum-likelihood estimate. On Epoch AI's ECI table captured 2026-10-29, with a 24-month window (44 records), that estimate is 1.64 ECI points (90% profile interval 1.12 to 2.27) and the rate 16.2 ± 0.6 points a year ([`test_public_frontier_epoch.py`](tests/test_public_frontier_epoch.py)).

Each lab's forecast path is linear from its observed frontier:

```text
F_l(t) = F0_l + B·M_l·(t − as_of)
```

`B` is drawn once from the positive rate posterior, and each lab's pace `M_l` independently from a median-one log-logistic law truncated at the pace cap:

```text
G(m) = [m^pace_shape/(1 + m^pace_shape)] / [pace_cap^pace_shape/(1 + pace_cap^pace_shape)],    0 < m ≤ pace_cap
```

The public frontier is the pointwise maximum of the lab paths, so its leader can change ([capability forecasting](docs/capability-frontiers.md); [`OBS-PUBLIC-JOINT`](assumptions.md#obs-public-joint)). Both pace defaults are judgments: `pace_shape` is 5, and `pace_cap` is 4, about twice the fastest lab-year in the table. An untruncated pace has a power-law tail; under a cap every moment of the pace is finite. The forecast comparison repeats the baseline at pace shapes 3 and 8, at a pace cap of 2 where the forecast's own cap is higher, and at the ends of `τ`'s 90% interval. A cap above the forecast's needs a study planned and collected under it.

### Trajectory quadrature

The study integrates the forecast over the frontier progress `P`, the public frontier's gain over its as-of level at the middle of the policy period, by a fixed rule, not by sampled paths ([`public_frontier_quadrature.py`](src/catmodel/forecast/public_frontier_quadrature.py)). With `Δ` the years from as-of to the period's middle and `F0_max` the highest as-of frontier, `P ≤ p` exactly when every lab's pace is at most its threshold `m_l`:

```text
m_l = (p + F0_max − F0_l)/(B·Δ),    Pr(P ≤ p) = E_B[ Π_l G(m_l) ]
```

The covering law, with density ψ and distribution function Ψ, is an equal mixture of the base law and the widest pace alternative (shape 3), both under the forecast's cap. With `x_d` and `ν_d` the nodes and weights of Fejér's second rule on (0, 1), the `n` interior nodes (odd, default 7) and a forecast law's normalized node weights are

```text
p_d = Ψ⁻¹(Φ(1.5·Φ⁻¹(x_d))),    ω_d ∝ ν_d·J_d·f(p_d)/ψ(p_d)
```

where `f` is the law's density of `P` and `J_d` the Jacobian of the stretched scale. Each interior node carries one representative joint path drawn from the base law given its progress: the rate, the leading lab at its threshold pace, and every other lab's pace from its own law below its threshold. A no-progress node holds every lab at its as-of frontier and carries the no-progress law's whole weight.

The base law and the forecast alternatives are integrated on the same collected nodes, so every forecast comparison is exactly paired. On the committed forecast, seven nodes recover the shape-3 alternative's effect on the mean of `P` and of `P²`, +23% and +61%, and give the lower cap's as −6% and −16% against exact −8% and −19% ([`test_public_frontier_epoch.py`](tests/test_public_frontier_epoch.py)). Any other feature of a path, such as which lab leads, enters through one draw per node ([limitation 4](docs/limitations.md#4-the-main-pipeline-challenges-only-some-of-its-assumptions)).

Fejér's rule with `n` nodes contains the rule with `(n − 1)/2` nodes, and the sensitivity summary reports each integrated arm's EAL under both. The difference indicates the coarser rule's error and bounds neither rule's. Its indicator is `uninformative` when one node carries more than 95% of the embedded rule's weight, and `exact` for the no-progress point mass.

No capability response is extrapolated without a bound. A fixed-anchor instrument's anchors must cover its integer range, and authored `LocalResponse` curves with `extrapolation: last_slope` continue the top slope for one top-anchor spacing and are flat beyond (`LAST_SLOPE_CAP_SPACINGS`).

## Event populations and frequency

Each scenario has two estimates of the same quantity, the expected number of [qualifying incidents](#counted-units) in a year. A respondent gives a direct count and, in a separate call without that answer, estimates the steps leading to an incident. Both questions ask for p5, p25, p50, p75 and p95 of the respondent's uncertainty.

### Direct count and EAL cross-check

The direct question also asks for expected annual societal harm. Compare its mean with the implied EAL from the answers.

```text
implied EAL = mean direct count × mean societal harm per incident
```

A gap greater than a factor of three triggers [one follow-up](assumptions.md#freq-eal-crosscheck) showing both values. The respondent can revise the count, severity, large-loss count or direct EAL. Revisions stand even if the estimates still disagree. Only the incident counts and losses enter the simulation.

### Event chain

The [event chain](assumptions.md#freq-event-chain) defines what counts as an opportunity and the year's population at risk. Its [exposure base](docs/adding-a-scenario.md#exposure-bases) is fixed or tied to deployment size. Each opportunity passes through one to four stages and a final qualification test. It can yield at most one incident.

```text
expected count = base count × opportunities per unit × Π stage probabilities
```

Each probability is conditional on passing all earlier stages. The calculation allows those events to depend on each other. It assumes [independent uncertainty](assumptions.md#freq-chain-independence) about the rate and stage probabilities, combining their distributions in log space between their respective p5 and p95.

A rate with p95/p5 above 1,000 or a final probability with p50 below 10⁻³ triggers [one retry](assumptions.md#freq-chain-guardrail). The prompt gives neither a threshold nor a suggested direction.

### Combining the counts

At each quantile, take the [geometric mean](assumptions.md#freq-chain-pool) of the two estimates.

```text
pooled = exp(0.5·ln direct + 0.5·ln chain)
```

If either quantile is zero, the pooled quantile is zero. If one distribution is entirely zero, use the other alone. A missing chain leaves the direct count in place. [Missing direct answers](#missing-answers) follow separate rules.

Scale both large-loss counts by the ratio of pooled to direct mean count. This preserves the respondent's large-loss shares.

### Reconciling categories with scenarios

A full-catalog study also asks about each category containing an estimated scenario. The respondent estimates the category's annual societal harm without seeing the children's answers. Where there are modeled children, a separate estimate covers the [remainder](assumptions.md#hier-remainder), including unestimated leaves, branches without estimates and children that cannot be collected. At the root this includes other origin.

[Pool categories](assumptions.md#hier-category-pool) from the leaves up. At each parent, let

- `D` be the mean of the direct category estimate,
- `M` be the sum of the children's EALs and the remainder, using each leaf's pooled count times mean harm and each child category's pooled value,
- `h` be the height, 1 for a parent of leaves and otherwise one plus the greatest child height.

```text
w_h = 1/(h + 1),    g = (D/M)^w_h,    pooled value = M·g = M^(1 − w_h)·D^w_h
```

Pool any two known positive values (`pooled`). Otherwise set `g = 1` and report `not_pooled` for a zero, `parent_exhausted` for a failed parent question or `comparison_unavailable` for a missing comparison.

This weighting gives the leaf sum and each category answer along the tallest branch equal weight. Tree structure matters. If leaves sum to 100 and their parent gives 900, the pool is 300. Insert a category with its own answer of 100 between them and the top parent now has height 2. The pool falls to 208.

Apply `g` to every descendant's count and both large-loss counts, leaving severity unchanged. Multiply the factors along each path and clamp the result to [0.0001, 10,000]. Scale remainders too, but report them separately and leave them out of simulated totals.

The `frequency_estimate` [diagnostic](docs/setup-run-results.md#sensitivity-diagnostics) shows EAL with either count alone, each follow-up undone in turn and category weights at either extreme.

### Hand-authored counts

For [authored setups](docs/setup-run-results.md#frozen-workflow), the Poisson rate can also depend on exposure segments `T_j`, their shares `e_j`, initiation probabilities `q_j` and a capability response curve.

```text
Λ = λ·Σ_j e_j·q_j·(1/|T_j|) ∫_{T_j} response(c(t)) dt
```

Here λ is the reference rate. A lab study asks for counts that already qualify, so the multiplier on λ is one.

## Pooling and parameter uncertainty

Each model has [equal weight](assumptions.md#pool-weights), divided equally among its samples. A sample is one respondent at one trajectory node, covering both source statuses. In a fixed-anchor study it spans all coordinates.

### Missing answers

A call ends after three failed validations, including refusals or output-limit stops. If a follow-up fails, the original answers stand. A missing chain leaves the direct count in place. A missing category answer skips that pool.

[Import](src/catmodel/setup/excluded_samples.py) handles missing direct answers across the study in this order.

1. **Set aside a model's answers to a scenario** if more than 10% of its samples lack that scenario (`max_excluded_sample_share`). For that scenario alone, each retained sample borrows one complete case from an answering model at the same node. A fixed rotation distributes borrowing roughly evenly across donors ([`POOL-UNANSWERED-SCENARIOS`](assumptions.md#pool-unanswered-scenarios)).
2. **Exclude a sample** if it still lacks any scenario. The model's remaining samples at that node split its weight equally ([`POOL-EXCLUDED-SAMPLES`](assumptions.md#pool-excluded-samples)).
3. **Reject the study** if no model answers a scenario, a model misses more than half the scenarios, a model retains fewer than half its samples at any node, or exclusions exceed 10% for one model or the study.

### Missing lab losses

A respondent may give a direct answer but mark compensation or annual business loss unavailable. This leaves the previous steps unchanged. Only lab-loss and gross views need those inputs, because both include [annual business loss](assumptions.md#acc-lab-annual-business-loss).

In those views, a sample that uses such an answer (its own or a donor's) gets zero weight. Redistribute its weight proportionally within the same model and node. For group `g` in one arm, let `W_g` be the total weight and `L_g` the weight left out.

```text
w_lab(s) = w(s) · W_g / (W_g − L_g)    for a sample s of group g that is not left out
w_lab(s) = 0                           for a sample that is left out
```

The same weights apply to totals and breakdowns, so the source-status lab losses and per-scenario gross losses reconcile with their respective totals. If a group with positive weight has no usable sample, both families of views are unavailable for that arm.

The exclusion limits also apply to excluded and omitted samples combined. If omitting lab-loss answers would breach a limit, the study keeps the samples and drops both families of views. Welfare and net resource cost retain their original weights throughout.

### Count distribution

[`pchip_local_tails`](assumptions.md#pool-pchip) interpolates the expected count on its original scale with a PCHIP curve through p5, p25, p50, p75 and p95. Above p95 the quantile follows

```text
Q(u) = q95·exp(width·[Φ⁻¹(u) − Φ⁻¹(0.95)]),    width = min(secant, Φ⁻¹(0.95))
```

Here `secant` is the log difference between p75 and p95 divided by their normal-score distance. Below p5 the same rule uses p5 and p25. Tied edge knots or a zero anchor give a flat tail. The cap `Φ⁻¹(0.95) ≈ 1.645` is the largest width for which the upper tail's contribution to the mean peaks at p95.

The reference uses rank spread `k = 1` and level bias `b = 1`. The following comparisons use fixed alternatives independent of the [calibration fit](#respondent-spread-calibration).

| Change | Calculation |
| --- | --- |
| [Rank spread](assumptions.md#pool-spread) | Read `Q(Φ(k·a))` at `k = 0.75` or `1.5`, preserving the median. Cap `width·k` at `Φ⁻¹(0.95)` after stretching (`calibrated_p95_peak`). |
| Tail width | Multiply capped widths by 0.75 or 1.5 (`epistemic_tail_scale`). |
| [Shared bias](assumptions.md#pool-common-bias) | Multiply every count quantile by 0.5 or 2. |

For a log-symmetric distribution with p95/p5 of 20, `k = 1.5` multiplies the mean by 1.7. At ratios of 160–400 it multiplies the mean by 2.2. At `k = 2` the corresponding multipliers are 2.8 and 3.3–3.4 ([calculation check](tests/test_rank_spread.py)).

### Annual losses and uncertainty in EAL

VaR and TVaR describe one predictive year, mixing states and fresh count ranks. The 1-in-N loss is its `1 − 1/N` quantile. With positive probability at that exact loss, strict exceedance can be less than `1/N`.

The [EAL parameter band](assumptions.md#num-eal-parameter-band) instead holds each scenario's normal score fixed across years. It shows how uncertainty about expected counts and variation among respondents affect EAL. Let `Λ_s(a) = Q_{r,s}(Φ(k_s·a); c)`.

```text
EAL_{z,s}(a) = Λ_s(a)·E[X_s | z] + Pr(N_s ≥ 1 | Λ_s(a))·E[min(H_s, lab_cap)]
EAL_{r,s}(a) = Σ_{z∈r} (w_z/W_r)·EAL_{z,s}(a),    W_r = Σ_{z∈r} w_z
band         = distribution of Σ_s EAL_{R,s}(Z_s)
```

Draw respondent `R` with probability `W_r` and standard normal scores `Z_s`. The reference uses independent scores. A second calculation aligns all ranks (comonotonicity), giving the largest sum in convex order (Dhaene et al., 2002, *Insurance: Mathematics and Economics* 31).

Borrowing can erase apparent dispersion. Two equally weighted EALs of 1 and 3 collapse to a single value of 1 if the second respondent copies the first. Removing duplicates cannot recover independent judgments because a state can combine its own category answers with a donor's counts. The capture retains the band for replay, but results omit it for any view that gives a borrowing state positive weight.

### Respondent-sampling standard error

`respondent_sampling` estimates how far EAL might move if the same models answered again. Treat one model's `n` retained samples at one node as independent, equally weighted draws. Let `W` be the group's weight, `ē` its mean EAL and `var` its unbiased sample variance.

```text
EAL = Σ_groups W·ē,    SE² = Σ_groups W²·var/n
```

Pair each arm with its control on the same samples. If `δ` is a sample's weighted EAL in the arm minus its weighted EAL in the control, then `SE² = Σ_groups n·var(δ)`. A change within two standard errors is within respondent-sampling noise. Lab-loss and gross views use their own retained samples and weights. The reported group and sample counts refer to the reference arm.

Borrowing makes groups dependent. Suppose two equally weighted states with EALs 1 and 3 each lend their answer to another state. Treating all four as independent gives a standard error of 0.71 instead of 1.0. Results therefore omit the standard error and z-score whenever a borrowing state has positive weight on either side. At such a node, [trajectory quadrature](#trajectory-quadrature) also omits `state_eal_sd` and gives a `state_eal_sd_reason`.

### Respondent spread calibration

The calibration is a diagnostic of how wide and how biased the respondents' one-shot answers to known-count questions were in one period. No setup reads its fit ([limitation 1](docs/limitations.md#1-the-risk-judgments-come-from-llms-and-cannot-be-backtested-in-general)).

Seeds ask the direct expected-count question about counts with known outcomes. Primary seeds have windows that start after the latest training cutoff among the roster's models. For primary seed i with resolved count x_i, each kept answer gives a five-quantile law Q_{r,i}, weighted v_{r,i} with equal mass per model. The realized count is negative binomial (NB2) around its expected count μ, with variance `μ + phi_i·μ²` and `phi_i` estimated from the seed's pre-window history. The fit maximizes the pooled likelihood over a spread k and a common level bias b ([`respondent_spread.py`](src/catmodel/calibration/respondent_spread.py)):

```text
ℓ_i(k, b) = Σ_r v_{r,i}·E_Z[ NB2(x_i | b·Q_{r,i}(Φ(k·Z)), phi_i) ]
(k̂, b̂)   = argmax Σ_i log ℓ_i(k, b),    0.5 ≤ k ≤ 4,    0.1 ≤ b ≤ 10
```

k̂ is the spread around the bias-corrected level, so it is read with b̂. The fit is accepted only if the optimum is interior on both axes, the leave-one-block-out gain of the fitted k over k = 1 is positive, at least two blocks of related seeds are available and no primary seed has zero likelihood at every coarse grid cell. The [seed package](data/calibration/respondent_spread/README.md) describes the seeds and their weaknesses, and the [runbook](runbook.md#respondent-spread-calibration) gives the commands.

## Conditional severity

**Body.** A five-quantile law's body is a monotone cubic (PCHIP) spline through p5, p25, p50, p75 and p95 of the log excess over the qualifying floor against the normal score Φ⁻¹(u) ([`test_quantile_spline_body.py`](tests/test_quantile_spline_body.py)). Equal knots form atoms.

**Tail.** A GPD tail of shape ξ starts at p95, with the scale that reproduces the stated p99:

```text
σ = ξ·(p99 − p95)/(5^ξ − 1)
```

The scale also sets the body's slope at p95, so a larger tail scale lowers the quantiles between p75 and p95. An uncapped shape of at least 1 has no finite mean, and one of at least 0.5 has infinite variance.

### Tail classes

The [scenario policy](scenarios/severity_governance_policies.yaml) sets ξ by class ([`SEV-GPD-SHAPE`](assumptions.md#sev-gpd-shape)).

| Tail class | ξ | Rationale |
| --- | ---: | --- |
| `liability_enforcement` | 0.5 | Claimants' economic interests, statutory limits or one firm's balance sheet tend to bound enforcement, civil matters and business loss from a designation. |
| `cyber_operational` | 0.7 | Compromise, fraud, influence, hijack, tampering, asset attacks and operational failures can affect many organizations or users. These include defects in outputs or bounded decisions across deployments. |
| `mass_casualty_catastrophe` | 0.8 | CBRN, loss of developer control and critical-infrastructure compromise can affect whole populations and economies. |

Tail-shape comparisons shift each ξ down and up by 0.2, holding the knots and p99 fixed. Stated p999 values serve as diagnostics.

**Caps.** Every catastrophe-class scenario caps one incident at USD 100 trillion, about one year of world output, with USD 10 trillion, USD 500 trillion and uncapped stresses ([`SEV-CAP`](assumptions.md#sev-cap)). The other classes are uncapped apart from authored endpoint stresses. A cap is a valuation convention, not a physical bound, and it bounds one incident only, so annual losses remain unbounded.

### Large-loss anchor

The direct question asks for two [large-loss counts](assumptions.md#sev-large-loss-anchor), each as five quantiles of an expected annual count.

- `large_loss_count` counts admitted incidents of at least `A = USD 1 billion`. This anchors the reference tail.
- `very_large_loss_count` uses `A₂ = USD 100 billion`. It enters only the two-anchor comparison.

The probability that an admitted incident reaches A stays constant across count ranks.

```text
π = E[large_loss_count]/E[count]
```

Let x₀ be the admission floor and S₁ the survival function of the law without the anchor, with 0.99 quantile x₉₉. Where A > x₉₉ and 0 < π < 0.01, the anchor replaces the tail above x₉₉:

```text
S(x) = 0.01·((x − x₀)/(x₉₉ − x₀))^(−ζ),    ζ = ln(0.01/π)/ln((A − x₀)/(x₉₉ − x₀))     for x₉₉ ≤ x ≤ A
S(x) = π·S₁(x)/S₁(A)                                                                    for x > A
```

So S(A) = π exactly, and the law at or below p99 is unchanged. Above A the law is a GPD of the governed shape with scale σ_A = σ + ξ(A − p95): the anchor changes how many incidents reach A, not how losses beyond A are distributed ([`test_large_loss_anchor_law.py`](tests/test_large_loss_anchor_law.py)). Where A ≤ x₉₉ the stated quantiles govern and the anchor is a diagnostic.

A share contradicts the quantiles when it implies a different tail band from the one A occupies: A ≤ p95 needs π ≥ 0.05, p95 < A ≤ p99 needs 0.01 ≤ π < 0.05, and A > p99 needs π < 0.01. A contradicting answer gets one retry that is neutral about which judgment should change. If that does not resolve it, the original answers stand and the law uses the p99-only tail (`severity_unresolved`).

**Two-anchor tail.** The reference law takes no answer beyond A. The two-anchor tail, a comparison and never the reference, takes π₂ = E[`very_large_loss_count`]/E[count] as a second point. Where 0 < π₂ < π, a second power law through (A, π) and (A₂, π₂) replaces the reference law between the levels, and the governed GPD continues above A₂ with mass π₂ ([`test_two_anchor_tail.py`](tests/test_two_anchor_tail.py)).

## Loss ownership and financial views

[Incident accounting](docs/incident-accounting.md) defines the loss views, the lab-loss rule and financial routing. Financial totals sum contract exposures without coordination, so they can exceed unique gross. A contract responds to the losses the origin-year ultimate basis assigns to the study year, and its retentions and limits apply without claim inflation.

## Dependence and capability mixture

Authored setups have three count-dependence experiments: a negative binomial count with a fixed variance-to-mean ratio, a shared gamma intensity factor and a Gaussian fixed-marginal count copula, the last two with matched controls. Joint states may have sparse support, so trajectories, respondent judgments and physical factors can be dependent; product weights are an assumption.

## Numerical execution and outputs

VaR, TVaR and occurrence (OEP) statistics are reported as illustrative. They depend more than the EAL does on the [tail conventions](docs/limitations.md#3-tail-shapes-caps-and-spread-factors-are-judgments) and on [conditional independence between scenarios](docs/limitations.md#5-scenarios-are-conditionally-independent).

### Simulation and analytic means

- [Random streams](src/catmodel/probability/keyed_streams.py) use the plan seed, state, origin, year and purpose. Inverting the same uniform draw pairs each count with its control. Adding years or workers leaves existing draws unchanged. [Export verification](docs/setup-run-results.md#evidence-and-verification) allows a relative difference of 10⁻⁹ across CPUs and BLAS builds.
- For a single severity draw split by fixed shares, the simulation can [aggregate many small incidents](assumptions.md#num-small-events) using normal distributions with the exact conditional mean and variance. It draws large incidents individually. This [approximation](src/catmodel/simulation/small_events.py) preserves EAL and reports a bound on the TVaR difference.
- [Analytic EAL](src/catmodel/simulation/incident_moments.py) uses closed forms for linear losses. Binding lab caps and annual business loss use [numerical integration](tests/test_aggregate_lab_loss.py) with bounds at most 0.1% of the mean apart.

### VaR and TVaR

VaR at level α is the smallest annual loss whose cumulative weight reaches α. At `v = VaR`, TVaR is `v + E[(L − v)₊]/(1 − α)` (Acerbi and Tasche, 2002, *Journal of Banking and Finance* 26).

Heavy tails can bias sample TVaR downward. When every state has an analytic mean, the [estimator](src/catmodel/simulation/capability_mixture.py) uses the simulated mean as a control variate.

```text
TVaR = sample tail mean + β·(EAL − simulated mean)/(1 − α),    floored at VaR
```

Use β = 1 if any state has infinite variance. Otherwise use `Cov((L − v)₊, L)/Var(L)` clipped to [0, 1]. Without an analytic mean, [use β = 0](tests/test_tail_precision.py).

### Tail convergence gate

The [gate](src/catmodel/simulation/tail_gate.py) splits each state's years into 16 batches. The 95% half-width is `t₁₅,₀.₉₇₅·sd/√16` over batch estimates (Asmussen and Glynn, 2007, *Stochastic Simulation*, III.5). Treat the states and weights as fixed. For TVaR, add any integration margin.

| [Default check](assumptions.md#num-tail-gate) | Condition |
| --- | --- |
| Precision | Half-width at most 10% of the estimate. For an arm effect, use paired differences over common years and 10% of the reference value. |
| Tail observations | At least 10 years per batch at or above VaR for VaR and TVaR. For a positive exceedance estimate, count years strictly above the threshold. |
| [EAL reconciliation](tests/test_tail_gate.py) | With finite variance, the simulated mean must agree with analytic EAL within five standard errors, allowing for numerical error. With infinite variance, limit each year's loss to the highest requested VaR and check only for excess over EAL. |

An inconsistency with analytic EAL withholds the view's VaR and TVaR. This includes an EAL above the largest simulated loss or any reported TVaR beyond numerical tolerance.

The run doubles years while the designated views need more draws, up to [2,000,000 state-years for the reference and 500,000 per comparison](assumptions.md#num-budgets). A state-year is one year simulated in one state. Statistics that fail remain [`withheld`](docs/setup-run-results.md#status-and-coverage).

## Sensitivity, validation and communication

Import lists every [comparison family](src/catmodel/setup/sensitivity_catalog.py) as `required`, `unavailable` or `inapplicable`, including [assumption challenges](assumptions.md#declared-and-executed-sensitivity-scope) the study cannot run. Fixed-score studies run only the reference.

[Public studies](docs/setup-run-results.md#contextual-comparisons) select six families by default. The method depends on what changes.

| Method | Default families | How to compare |
| --- | --- | --- |
| Reweight existing draws | `public_forecast`, `model_pooling_leave_one_out` | Apply [alternative forecast weights](#observable-capability-conditioning), including no progress, or omit one model and renormalize. |
| Simulate changed losses | `tail_shape`, `uncapped_severity` | Shift GPD shapes by ±0.2 or remove severity caps. Reuse draws for unchanged states. |
| [Collect a variant](runbook.md#variant-studies) | `exposure_scale`, `safeguard_level` | Halve or double path-linked scales, or change [safeguards](assumptions.md#pop-safeguard-level). Reweight the main study to the variant's nodes for a matched control. |

Optional families change [count uncertainty or bias](#count-distribution), large-loss anchors, cap endpoints, [lab-loss assumptions](assumptions.md#acc-lab-bearer) or count family. `model_pooling` runs each respondent model alone.

### Reading the diagnostics

- **EAL effects.** `frequency_estimate` varies the [count estimates](#event-populations-and-frequency). `large_loss_anchor` ignores the anchor, adds a [second anchor](#large-loss-anchor) or multiplies the conditional odds of reaching USD 1 billion given a loss above p99 by ⅓ or 3. Both analyses report EAL changes without simulating new years.
- **Plausibility.** Flag a scenario above 0.1% of [world output](data/reference/world_output.yaml) in welfare EAL or a total above 1%. The 2027 denominator is the IMF projection of USD 135.093 trillion retrieved on 2026-11-11. Also flag at least 0.1 expected billion-dollar incidents per year in one scenario or 1 across scenarios. These checks leave the results unchanged.
- **Dependence.** The [dependence bracket](src/catmodel/results/dependence_bracket.py) aligns annual loss ranks across scenarios within each state. For fixed marginal distributions, this gives the convex-order upper bound on the sum and thus an upper bound on TVaR. VaR has no such bound.

See [testing](TESTING.md) for validation, [intended purpose](model-intended-purpose.md) for reporting and [model governance](model-governance.md) for change control.
