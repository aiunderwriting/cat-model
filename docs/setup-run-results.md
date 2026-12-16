# Setup, run and results

A **setup** fixes the inputs and execution plan. A **run** simulates one study year many times and saves the draws in a **capture**. You can replay that capture to change tail levels or state weights without running the simulation again.

| Task | Command | Files to keep |
| --- | --- | --- |
| Freeze inputs | `setup build` or [`setup import`](#captured-evidence) | `setup-manifest.json`, `setup.json`, `execution-plan.json`, `alternatives/` and `evidence/` |
| Simulate | `run` | `capture/`, both [results files](#results-files) and `tornado.svg` |
| Read or plot a result | `results summary` | [`summary.md` and `summary.csv`](#readable-summary) |
| Recalculate from saved draws | `results replay` | A new pair of results files |
| Share a reproducible result | `results export` | The [export directory](#portable-results-and-conditional-distributions), including `export.json` |

The [runbook](../runbook.md) gives the commands for a study. See [reading results](research-results.md) for interpretation.

## Readable summary

`catmodel results summary --results path/to/results.json --output summary` reads both results files without recomputing statistics. Open [an example summary](../tests/fixtures/summary/golden-poisson-summary.md). Documentation links use the reducer's recorded commit for a clean checkout and `main` otherwise.

1. **Check the evidence.** The label under the title and above each table distinguishes stipulated inputs, synthetic answers, LLM judgments, mixtures and missing evidence. Treat stipulated or synthetic examples as software checks. If the basis is missing, don't infer one.
2. **Check what ran.** The opening statement covers run completion, planned alternatives, requested views for the reference arm and sensitivity families. It names missing arms and views. An arm with missing views still ran. A withheld statistic does not make its view unavailable.
3. **Check the scope.** The study lists the period, scenarios, currency, entities and deployments. Studied models are the subjects of the questions. Respondents answer them. The counts distinguish models, samples integrated over paths and samples at individual nodes.
4. **Read the headline.** The table rounds expected annual loss (EAL) to two significant figures for [societal harm and lab loss](incident-accounting.md). If the plan requests neither, it shows the requested gross, net resource cost and insurance measures.
5. **Check the gaps.** Missing and withheld items are grouped by reason, with the affected views and levels. The limitations section lists [registered gaps](../registries/coverage_gaps.yaml) from high to low materiality, grouped by type and bias direction. It also covers run and setup limitations and links to the [model-wide limitations](limitations.md). The assumption register explains the [admission threshold](../assumptions.md#pop-admission), [exposure bases](../assumptions.md#freq-chain-exposure) and [annual business loss](../assumptions.md#acc-lab-annual-business-loss). The full limitations remain in `results.json`.

### Status and coverage

**`partial` describes comparison coverage.** A successful run can report an EAL even when some sensitivity analyses never ran. The [quickstart](../README.md#quickstart) is one example. The opening statement counts complete and partial families out of the applicable catalog. It excludes `inapplicable` families and counts `unavailable` and `not_requested` families as unrun. See `coverage.comparisons` and `coverage.sensitivity_families` for details.

| Status | Meaning | How to use it |
| --- | --- | --- |
| `available` | The run supports the statistic under its assumptions. | Report it with the evidence basis and [limitations](limitations.md). |
| `withheld` | A value exists but fails a numerical check, such as [tail convergence](../methodology.md#numerical-execution-and-outputs). | Keep the label. Never quote the point estimate or interval. |
| `unavailable` | A required input is missing or the statistic has no finite value. An infinite mean rules out EAL and TVaR even when quantiles exist. | Give the reason. |
| `not_requested` | The plan did not request this output. | Leave it out or show the status. |

A dash never means zero. `summary.md` suppresses withheld values and intervals. **`summary.csv` and JSON retain withheld values** for diagnostics. Filter on `status` before plotting.

A result is `complete` only if every required alternative ran and was compared in the requested views, with all requirements available or inapplicable. An empty inventory (`not_requested`) or one containing only inapplicable requirements also leaves the result `partial`. [Contextual studies](#contextual-comparisons) always have outstanding requirements.

A view's ranking can be `available`, `unavailable` (incomplete coverage or missing finite effect), `not_requested` or `inapplicable`. `rankings_available` requires a complete result, at least one available ranking and no unavailable rankings.

### Tables and CSV

The headline's p5–p95 band describes uncertainty in EAL under independent count ranks. The minimum and maximum sample EALs show variation among respondents. Neither range predicts the loss in a single year.

The summary breaks EAL down by scenario and risk domain. Where the data allow, it includes counts by [severity tier](taxonomy.md#severity-tiers), respondent dispersion, sensitivity comparisons, cross-checks, follow-up effects, excluded samples and [plausibility flags](../methodology.md#sensitivity-validation-and-communication). Aggregate (AEP) and occurrence (OEP) tables show 1-in-10, 100, 200 and 250 losses. Keep the **illustrative** label on these and on VaR and TVaR.

The [tail table](../tests/fixtures/summary/golden-poisson-summary.md#tail-value-at-risk-illustrative) includes every reduced level, including levels added on replay. Each estimate shares a cell with its 95% numerical interval. The table also gives the TVaR control-variate coefficient β, its basis and years strictly above VaR. When a statistic is withheld, the gaps section gives the smallest batch count or relative half-width where relevant.

`summary.csv` has one row per reported value or label.

| Column | Contents |
| --- | --- |
| `basis` | `stipulated`, `no_elicitation`, `synthetic`, `mixed_synthetic`, `elicited` or `not_recorded` |
| `section`, `subject`, `view`, `statistic`, `level` | Which quantity the row describes |
| `value`, `unit` | The number and unit. The value is empty for labels, unavailable statistics and unrequested outputs. |
| `label` | A category or qualifier. `lower_bound` marks a sum of available scenarios only. `flagged` marks a plausibility check for review. |
| `status`, `reason` | Availability and explanation for this row |

## Frozen workflow

Build, inspect, run and replay the [golden Poisson setup](../config/setups/golden-poisson/). From the repository root after [installation](../README.md#quickstart), use a fresh directory for each output.

```sh
out=$(mktemp -d)
uv run --frozen catmodel setup build \
  --spec config/setups/golden-poisson/setup.json \
  --plan config/setups/golden-poisson/plan.json \
  --evidence config/setups/golden-poisson/evidence \
  --setup-id golden-poisson --output "$out/setup"
uv run --frozen catmodel setup inspect --setup "$out/setup"
uv run --frozen catmodel run --setup "$out/setup" --output "$out/run"
uv run --frozen catmodel results replay --setup "$out/setup" \
  --capture "$out/run/capture" --output "$out/replay"
```

### Inputs and saved setups

`setup build --spec` takes a flat JSON object with all values inline. Specify annual rates explicitly. Converting `P(N ≥ 1) = p` to `−log(1 − p)` assumes a conditional Poisson count.

Each law gives the expected annual count (`reference_annual_rate`), count family and optional `parameter_rank`. Its `kernel` holds one `outcome` and any `lab_losses` per incident. Annual business losses are separate. The law records any source model, revision and public status together. Its `domain` distinguishes a local law, optionally restricted to an `anchor_score`, from an annual kernel conditional on a public trajectory.

The saved `setup.json` (schema 2) cannot serve as `--spec`. It stores repeated `severity_laws`, `mark_kernels`, `public_trajectories` and `texts` once, keyed by SHA-256. An alternative's `overrides` is null or points to `alternatives/<digest>.json` so the loader can read one arm at a time.

`execution-plan.json` specifies the reference and required arms, views, years per state, seed, comparison requirements and numerical controls. Each requirement names its scenario scope, what stays fixed and whether the comparison is required, unavailable or inapplicable.

- The controls cover work allowances, `event_batch_size` (default 65,536), small events and the tail gate. The gate's driver views must be requested. Unknown or malformed controls fail validation.
- Exceeding a work allowance stops the simulation without clipping losses or saving a capture. See [simulation limits](../runbook.md#simulation-limits).
- The [worker count](../runbook.md#choosing-the-worker-count) appears in `execution_context` and affects neither results nor identities.

### Provenance

A setup's ID for verification is the SHA-256 of its manifest. A capture's is `content_sha256`. Neither includes a timestamp. The [scientific fingerprint](../ARCHITECTURE.md#identities-and-hashing) excludes the setup ID, execution plan, title, limitations and alternative descriptions.

The setup manifest, `producer_provenance` and `analysis_spec.reducer_provenance` record the code and numerical environment. For a checkout, `tree_state` is `clean`, `dirty` or `unknown` and `commit` identifies HEAD when available. An installed package records `installed` and its version. `asserted` means a Python caller supplied `code_commit` without inspection.

### Replay weights

`results replay --level` adds to the default levels 0.9, 0.99, 0.995, 0.996 and 0.999. Repeat the option for multiple levels.

By default each arm uses its own `state_weights` if present, otherwise the joint states' weights. To change them, pass `--weights file.json`.

| Setup | JSON mapping |
| --- | --- |
| All arms share weights | Every declared state ID → target probability |
| Any arm sets its own weights, including public studies | Every required arm ID → a complete state-to-probability mapping |

A single mapping in the second case is accepted only if it repeats the setup weights. Each arm can assign positive weight only to states it captured. For example, the public study's reference arm excludes the no-progress node.

Changing weights makes the analyses that rely on the original weights `unavailable`, including `trajectory_quadrature`, `capability_scenarios`, `frequency_estimate`, `hierarchy_pool`, `large_loss_anchor` and `eal_parameter_band`. Replay keeps producer provenance and records the reducer, tail levels, target weights and atom conventions in the analysis identity.

Changes to the laws, ownership, occurrence grouping or any quantity the capture omitted require a new run.

## Results files

Keep `<name>.diagnostics.json` beside `<name>.json`. They form one report (`NativeResults`). [`load_results`](../src/catmodel/results/results_file.py) reads the headline alone by default. Pass `diagnostics=True` for the full report.

```python
from pathlib import Path
from catmodel.results.results_file import load_results

report = load_results(Path("results.json"))
arm = report["arms"][report["analysis_spec"]["reference_arm"]]
if arm["status"] == "unavailable":
    raise ValueError(arm["reason"])
for view, metrics in arm["metrics"].items():
    if metrics["status"] == "unavailable":
        print(view, "unavailable", metrics["reason"])
        continue
    eal = metrics["statistics"]["expected_annual_loss"]
    print(
        view, metrics["expected_annual_loss"] if eal["status"] == "available" else eal
    )
```

### Headline fields

| In `results.json` | What to look for |
| --- | --- |
| `study` | Setup, dates, scenarios, entities, deployments and monetary bases |
| `status`, `coverage`, `limitations` | Included and missing views, populations and comparisons. The JSON lists setup limitations first, then run gaps and model-wide items. |
| `arms` | Metrics and statistic statuses by view. `eal_reconciliation` compares the simulated mean with analytic EAL. |
| `comparisons`, `comparison_reference_arms` | Effects against a matched control if one exists, otherwise against the reference. `reference_comparisons` also compares arms that have a different control to the reference. |
| `comparison_requirements`, `comparison_families` | Outcomes by requirement and family, with rankings. See [coverage](#status-and-coverage) for `rankings` and `rankings_available`. |
| `scenario_contributions` | EAL and share per scenario, plus the unallocated amount |
| `analysis_spec`, `analysis_sha256` | The calculation and its identifier. See also `producer_provenance` and `execution_context`. |

Use `analysis_spec.state_weights_by_arm` for state weights. Where missing lab-loss answers affect the lab-loss and gross views, those views use the arm's `lab_loss_state_weights` instead ([pooling](../methodology.md#pooling-and-parameter-uncertainty)).

A relative effect that is undefined or overflows is null with a reason. The absolute effect remains. Effects between analytic EALs have no Monte Carlo `half_width`.

### Diagnostics

| In `results.diagnostics.json` | Contents |
| --- | --- |
| `arms` | Mean, tail and per-state diagnostics for each arm and view |
| `sensitivity_summary` | [Sensitivity analyses](#sensitivity-diagnostics) and the EAL effects drawn in `tornado.svg` |
| `capability_scenarios` | [Results along selected paths](research-results.md#capability-conditioned-results) for public studies |
| `scenario_groups` | [Scenario EALs](../methodology.md#scenario-contributions) summed by risk domain and single-valued facets |
| `small_event_aggregation`, `tail_gate`, `workload` | Approximation bounds, convergence rounds, years, withheld statistics and work performed |

Both files carry `schema_version` and the same `analysis_sha256`. Each has a `reasons` table mapping the first 12 hex digits of the reason's SHA-256 to its text. `load_results` resolves the codes.

### Results file versions

Both files use `schema_version` **4**. Any field, type or meaning change to either file increments the shared version. Readers accept only the current version. To recover older results, run `results replay` on the capture or read the files with the code recorded in their provenance. The export index uses a separate `format` (`cat.results/1`).

The [headline schema](../contracts/results/results.schema.json) and [diagnostics schema](../contracts/results/results.diagnostics.schema.json) define the fields. Both ship in the wheel and source archive. Records reject unknown fields except inside collection-specific payloads such as `acquisition` and `eal_crosscheck`. The loader also checks the digest of `analysis_spec`, reason codes and the link between files. See [adding a results field](../ARCHITECTURE.md#adding-a-results-field) for regeneration.

## Captured evidence

`setup import` accepts two kinds of [collection](../runbook.md#2-contextual-labdeployment-questions).

| Option | Result |
| --- | --- |
| `--study public-study.json` | One setup combining public and not-yet-public captures across forecast paths |
| `--run-directory path/to/collection` | A fixed-anchor setup for conditional analysis, with only the reference arm |

Import validates the source bundle, prompts, collection settings, raw attempts and fitted inputs, then compiles the annual incident distributions. Insurance terms require [authored inputs](#inputs-and-saved-setups).

For custom instruments, `capability-risk collect --dry-run` warns about nodes with multiple outcome branches before any provider call. Import marks a node unavailable if more than one branch has positive probability at the requested score. This can leave pooled results unavailable. Branches with zero probability do not count.

### Contextual comparisons

Every [catalog family](../src/catmodel/setup/sensitivity_catalog.py) has a recorded requirement. A public study selects six by default.

| Families | What changes |
| --- | --- |
| `public_forecast`, `model_pooling_leave_one_out` | Reweight the same draws under alternative forecasts or with one model omitted. Leave-one-out requires at least three models. |
| `tail_shape`, `uncapped_severity` | Recompile the losses with different tail shapes or without severity caps. |
| `exposure_scale`, `safeguard_level` | Compare [separate variant studies](../runbook.md#variant-studies) to controls on the same nodes. These stay unavailable until imported with `--variant-study`. |

Repeat `--comparison-family` to replace the selection, or use `--comparison-family all` alone. Lab-loss comparisons are opt-in. `lab_loss_cap` adds three runs and `lab_loss_provider_only` adds one, all for lab loss only.

Each simulated alternative costs at most one reference run. An unsupported change at a node leaves its reference distribution in place and marks the change unavailable. A change with no numerical effect is inapplicable. The seed and state identity determine draws, so importing the same captures under a different setup ID preserves the reference draws.

Even `all` leaves some [assumption challenges](../assumptions.md#declared-and-executed-sensitivity-scope) unavailable, such as a causal test of capability response. Find them under `coverage.sensitivity_families` with kind `register_challenge`. This is why contextual results remain `partial`.

### Sensitivity diagnostics

Use `sensitivity_summary` to investigate a result. These analyses leave the headline unchanged.

| Question | Field | What to compare |
| --- | --- | --- |
| Which assumptions matter most? | `tornado` | EAL effects against controls, plus families the run could not assess |
| Could scenarios have worse years together? | `dependence_bracket` | Simulated tails versus aligning bad years within each state. The latter bounds TVaR for those marginals, with no equivalent VaR bound. |
| Are there enough forecast paths? | `trajectory_quadrature` | EAL under the full and embedded [rules](../methodology.md#trajectory-quadrature). Each node's `state_eal_sd` needs multiple independent samples. |
| How did the questions change EAL? | `frequency_estimate` | Direct versus chain counts, follow-ups undone one at a time, and both extremes of parent weighting. `eal_crosscheck` compares stated and implied EAL. |
| Did parent answers move the leaves? | `hierarchy_pool` | Parent heights, pool weights, case statuses and unsimulated remainders excluded from totals |
| How sensitive is the tail? | `large_loss_anchor` | Stated, pooled and modeled counts at USD 1 billion and 100 billion, and [alternative EALs](../methodology.md#sensitivity-validation-and-communication) |
| Would new answers change the result? | `respondent_sampling` | EAL standard errors and paired changes with `sampling_z`. Sample and group counts refer to the reference arm. |
| Which answers were missing? | `excluded_samples` | Exhausted calls, unavailable lab losses, excluded samples, weights and donor models under `unanswered_scenarios`. Variants include a `matched_control` comparison. |
| How large are the estimates? | `plausibility` | Scenario and total welfare EAL relative to world output. Review `flagged_scenarios`. |
| How uncertain is EAL? | `eal_parameter_band` | EAL p5, p50 and p95 with independent or perfectly aligned count ranks |

If a view gives weight to a sample that uses another model's answers, the parameter band and respondent-sampling error are unavailable. For paired changes, this applies to either side. [Pooling and parameter uncertainty](../methodology.md#pooling-and-parameter-uncertainty) explains why.

## Portable results and conditional distributions

`results export` writes `export.json`, copies of the setup, capture and results under `native/`, and three capability files (`capability_scenarios.json`, `capability_scenarios.csv` and `capability_nodes.csv`). The index lists paths and SHA-256 digests under `source` and `outputs`.

By default the command derives the results from the setup and capture. Supply `--results` to export a replay, including any extra levels or weights. The supplied file must reproduce from the same setup and capture. Export preserves the headline file and omits per-view diagnostics (`arms` is empty in the diagnostics file). Replay restores those diagnostics.

### Evidence and verification

Export from the full setup. The copy omits captured prompts, responses and parsed answers by default, including `calls/` and `contextual-risk.json`. It retains the source bundle, study plan, forecast, instruments and collection metadata. `omitted-evidence.json` records the path and digest of each omitted file. The copy still supports replay and conditional queries.

`--include-answers` copies the whole setup. A setup without captured answers is always copied whole. **Retained material is unredacted.** Check [publication rights and hazardous content](limitations.md#11-captured-evidence-can-carry-third-party-rights) before sharing.

[`load_results_export(directory)`](../src/catmodel/results/results_export.py) checks the files and regenerates the index and capability tables. Replayed structure, statuses, reasons, integers and digests must match exactly. Floating-point comparisons use a relative tolerance of 10⁻⁹ for CPU and BLAS differences. If results no longer reproduce, regenerate the export from the capture.

`chain_summary` reports medians over retained cases by scenario and source status at the center node or anchor. Each case counts once. This calculation alone needs the answers. If omitted, the loader uses the recorded summary. Pass `answers=path_to_original_setup` to check the omitted digests and recompute it.

### Curves and joint samples

The index reports societal harm and lab loss separately, with absent views marked unavailable. Display curves give `P(loss > threshold)` at zero and each percentile of annual loss, at most 102 points. Use the native arrays and weights for the full distribution.

Societal and lab losses share annual rows **only within the same arm and state**. Never join marginal curves or match rows across states or arms.

### Conditional lookups

For a [conditional setup](../config/setups/stipulated-conditional/), `ConditionalCapture(setup, capture_directory).kernel_at(context_id, integer, arm_id)` returns the stored mixture at one integer ECI score. Every required arm needs a kernel at every modeled integer, even where forecast probability is zero.

The lookup neither interpolates nor estimates interventions. It raises `ValueError` with `out_of_modeled_range` for a score outside the range or `integer_required` for a noninteger. Export marks a context supported only if both loss views have joint samples for every score and arm.
