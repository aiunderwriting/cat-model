# Glossary

[Several meanings](#words-with-more-than-one-meaning) · [A–C](#a-to-c) · [D–H](#d-to-h) · [I–P](#i-to-p) · [Q–S](#q-to-s) · [T–V](#t-to-v)

## Words with more than one meaning

| Word | How to tell the meanings apart |
| --- | --- |
| Model | *The model* estimates losses. An *assessed model* is the AI system under study. A *respondent model* answers questions about it. A *law* is a probability distribution. |
| Node | A *trajectory node* carries one forecast path for all labs. A *taxonomy node* is a split or leaf. A `ContextualRiskNode` describes a scenario in a questionnaire. |
| Origin | *Causal origin* is what started the incident. A *physical origin* (`origin_id`) owns its losses in a setup. `Evidence.origin` records how an input was obtained. |
| Kernel | A conditional distribution of incident details (`MarkKernel`), annual loss at one capability value (`ConditionalKernel`) or a developer's payment share (`NativePaymentKernel`). |
| Provider | The lab under study in the scenarios. In `catmodel.llm` and collection, the company serving a respondent LLM. |
| Sample | `sample_index` identifies a repeat answer from one model. Exclusion rules consider one respondent at one trajectory node. |
| Cell | Usually a scenario. Within a scenario's composition roster, `cell_id` identifies a loss form. |
| Control | A developer can lose *control* of a model. A study specifies safeguards (`fixed_controls`), a baseline for comparisons (*matched control*) and execution settings (*numerical controls*). |
| Capture | A *run capture* saves aligned annual draws and state weights. *Captured evidence* includes frozen sources, prompts, raw responses and parsed answers. |

## Terms

### A to C

**Admission.** Checking an input's population, units and conditions before using it. This check cannot establish whether the input is true.

**Admission threshold.** The [scenario library](taxonomy.md#severity-tiers) counts incidents with gross loss of at least USD 100,000 in policy-start dollars. Smaller incidents remain unestimated.

**AEP (aggregate exceedance probability).** The chance that total annual loss exceeds a threshold.

**Anchor.** A fixed capability score at which respondents answer questions. [Fixed-score studies](../runbook.md#fixed-eci-anchors) interpolate between anchors.

**Answer table.** A [store of responses](../runbook.md#answer-table) keyed by exact prompt, model, settings and sample index. Collection can reuse a matching response.

**Arm.** One case in a run. The reference is the base case. An alternative changes an assumption (`scientific_alternative`) or the numerical budget (`numerical_refinement`).

**Campaign, member and cluster.** One initiating incident can affect several members. A cluster law specifies how many. The scenario library uses one member per incident.

**Category pool.** A weighted geometric mean of a category's expected annual harm and the sum for its children and remainder. It [scales the counts](../methodology.md#event-populations-and-frequency) of the leaves below it.

**Chain pool.** The [rule](../assumptions.md#freq-chain-pool) combining direct and event-chain counts. It takes the geometric mean at each quantile, with exceptions for zero or missing estimates.

**Comonotone.** Increasing together with one shared rank. This models perfectly aligned bad outcomes in the [dependence comparison](setup-run-results.md#sensitivity-diagnostics).

**Comparison family.** A [group of alternatives](setup-run-results.md#contextual-comparisons) testing one assumption, such as severity tail shape.

**Component.** A distinct item of loss with a bearer and a type, such as a resource cost, injury valuation or transfer.

**Contextual path.** The [workflow](workflows.md) that asks about one lab, model and deployment along forecast paths or at fixed capability scores.

**Coverage and result limitations.** `coverage` lists included and omitted views, comparisons and populations. `limitations` combines the setup's caveats, gaps in the run and [model-wide limitations](limitations.md).

### D to H

**EAL (expected annual loss).** Mean loss over possible years, also called average annual loss (AAL). Results compare the analytic mean, where available, with the mean of simulated years.

**EAL cross-check (leaf).** A [comparison](../assumptions.md#freq-eal-crosscheck) of the respondent's direct estimate of annual societal harm with the mean direct count times mean harm per incident.

**EAL parameter band.** The p5, p50 and p95 of EAL as respondents and expected counts vary. [Annual loss quantiles](../methodology.md#annual-losses-and-uncertainty-in-eal) also include variation from year to year.

**ECI (Epoch Capabilities Index).** [Epoch AI's](https://epoch.ai/eci) composite score across AI benchmarks. The [capability forecast](capability-frontiers.md) uses general ECI.

**Elicitation.** Asking LLMs structured questions. An *instrument* fixes the questions and respondent roster. A *collection* records one execution, including every prompt, attempt and parsed answer.

**Entity.** A lab, model, operator, deployment or population in a setup, marked `actual` or `hypothetical`.

**Epistemic.** The code's term for uncertainty about a parameter, such as an expected count (`ParameterRankLaw`).

**Event chain.** A [second estimate](../methodology.md#event-populations-and-frequency) of incident count. Multiply the exposure base by opportunities per unit and the conditional probabilities of all stages. Each opportunity yields at most one incident.

**Exceedance probability (EP), AEP and OEP.** `P(loss > threshold)`. Aggregate EP uses total annual loss. Occurrence EP uses the year's [largest single occurrence](incident-accounting.md#loss-and-view-definitions).

**Exhibit.** A [diagnostic analysis](setup-run-results.md#diagnostics) that leaves the headline figures unchanged.

**Exposure base.** The number of units, such as users, against which opportunities are counted. A scenario [fixes the number or derives it](adding-a-scenario.md#exposure-bases) from deployment size.

**Governed tail.** A severity tail whose shape and cap come from the scenario's [tail class](../scenarios/severity_governance_policies.yaml). Respondents supply quantiles and large-loss counts.

**GPD (generalized Pareto distribution).** The [tail distribution](../methodology.md#conditional-severity) above p95. Larger shape ξ means a heavier tail. Without a cap, variance is infinite at ξ ≥ 0.5 and mean at ξ ≥ 1.

**Gross loss.** All distinct losses across affected parties before recoveries, including transfers. The annual `gross` view also includes the lab's [annual business loss](incident-accounting.md#lab-economic-loss).

### I to P

**Incident.** One root cause, campaign, defect or matter, with all its losses assigned to one [leaf](../methodology.md#loss-taxonomy). A scenario defines the *counted unit*. The simulation calls it an *episode*.

**Joint state.** A capability condition paired with one respondent's judgments. The model mixes annual loss distributions across states using their weights.

**Lab.** The company whose models a study assesses, also called the provider or developer in scenarios.

**Lab economic loss.** The lab's own costs, compensation paid to others and lost business before recoveries. The [lab view](incident-accounting.md#lab-economic-loss) applies separate caps to each incident and each scenario's annual business loss.

**Large-loss anchor.** The expected annual count of admitted incidents reaching USD 1 billion. Dividing by the expected count of all admitted incidents gives the [large-loss share](../methodology.md#large-loss-anchor).

**Leaf.** A population at the end of a branch of the [loss taxonomy](taxonomy.md). Each leaf is estimated, unestimated or unsupported.

**Mark.** Details attached to a simulated incident, including its cluster size, member outcomes, loss components and their owners.

**Material assistance.** Under [convention 7](../methodology.md#loss-taxonomy), the model gave an attacker capability, scale or speed unavailable without generative AI, and more than half the loss depended on that gain.

**Matched control.** A baseline arm that shares all assumptions with an alternative except the one under test. For [variant studies](../runbook.md#variant-studies) it uses the original study on the same nodes and weights.

**Native law.** A distribution sampled and integrated directly, preserving point masses, floors, caps and tails.

**Origin-year ultimate.** The year an incident originates bears all its eventual losses, however late they are paid. Each scenario specifies [how to date it](../methodology.md#counted-units).

**PCHIP.** A piecewise cubic Hermite interpolating polynomial. It connects stated quantiles with a smooth curve that preserves their ordering.

**PML and return period.** The probable maximum loss for a return period of T years is the annual loss quantile at `1 − 1/T`. For example, a 1-in-100 loss is the 99th percentile. Larger losses are possible.

**Population.** The incidents a scenario covers, including its units, threshold, currency and valuation basis. *Qualification* defines which incidents count. *Standing* defines whose loss counts.

**Profile (model profile).** A named [respondent roster](../runbook.md#model-profiles) with provider, reasoning, output and collection settings.

### Q to S

**Quadrature.** Approximating an integral with a weighted sum. [Trajectory quadrature](../methodology.md#trajectory-quadrature) weights selected capability paths to represent the forecast.

**Rank.** A uniform draw between 0 and 1 that selects a value on a respondent's quantile curve. The same state reuses ranks across arms.

**Rank spread k.** In `Q(Φ(k·z))`, increasing k moves ranks toward the tails while preserving the median. A separate bias factor b scales all count quantiles. Both [default to 1](../methodology.md#count-distribution).

**Respondent.** One LLM and one sample index answering an instrument.

**Risk domain.** A [reporting group](taxonomy.md#reading-the-taxonomy-by-risk-domain) of whole scenarios, such as service failures. The results sum their EALs in `scenario_groups`.

**Safeguards.** Measures the lab takes against misuse and failure. A study holds them fixed (`fixed_controls`) unless a variant specifies a change.

**Scenario (cell).** A [definition](adding-a-scenario.md#the-scenario-file) of which incidents count, how they arise and which losses they cause. Each current scenario covers one leaf.

**Scope.** The period, information dates, entities, deployments, capability scales and populations a setup covers.

**Sensitivity.** The effect of changing one assumption, measured against the reference or a matched control. Changes that require fresh answers need a variant study.

**Setup.** The [frozen inputs](setup-run-results.md#inputs-and-saved-setups) to a run, including scope, evidence, assumptions, states, distributions, alternatives and execution plan.

**Societal harm.** The `welfare` view counts resource costs, monetary injury valuations and appropriated assets once across all parties. Ordinary transfers cancel. `net_resource_cost` also excludes appropriated assets.

**Source bundle.** [Frozen upstream evidence](../runbook.md#1-evidence-and-scope), identified by the digest of its manifest. Build provenance and collected answers fall outside that identity.

**Source status.** Whether the originating model was `public` or `not_yet_public` when the incident began. The latter includes pre-release testers. Each status has its own questions and exposure base.

**Statistic status.** A number can be `available`, `withheld` after a failed numerical check or `unavailable`. [Coverage](setup-run-results.md#status-and-coverage) also records `not_requested`.

**Stipulation.** An input assumed for illustration or as an explicit judgment without supporting evidence.

**Structural zero, unavailable and unquantified.** A structural zero is explicit. An unavailable result lacks a required input or a finite value. An unquantified population falls outside the estimate.

**Study and study year.** A study pairs a plan of instruments for one context with their collections. The study year is the period in which incidents must originate to count.

### T to V

**Tail convergence gate.** A [precision check](../methodology.md#numerical-execution-and-outputs) on simulated tail statistics. A statistic that fails is `withheld`.

**Threat model.** A [sourced account](threat-models.md) of how an incident could arise and what limits it. Respondents estimate probabilities and losses separately.

**Unanswered leaf.** A scenario for which a respondent model lacks direct answers in more than 10% of its samples. Its retained samples [borrow answers](../methodology.md#missing-answers) from other models at the same node.

**VaR and TVaR.** Value at risk at level α is the smallest loss x with `P(L ≤ x) ≥ α`. Tail value at risk is the mean loss over the worst `1 − α` of probability.

**Variant study.** A [separate collection](../runbook.md#variant-studies) after changing one input, such as exposure or safeguards. Forecast variants reuse the same answers.

**View.** A [measure of loss](incident-accounting.md#loss-and-view-definitions) computed for each simulated year, such as societal harm, a lab's loss or insurance payments.

**Vincentization.** Pooling distributions by averaging their quantiles at matching probability levels. The chain pool averages log quantiles.
