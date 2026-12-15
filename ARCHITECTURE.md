# Architecture

[Trace a study](#the-pipeline) · [Find a calculation](#from-the-equation-to-the-code) · [Make a change](#where-to-start) · [Browse packages](#package-map)

## The pipeline

Each stage reads files from earlier stages. The model keeps upstream evidence separate from answers and simulation outputs. Paths below are relative to [`src/catmodel/`](src/catmodel/).

| Stage | Entry point | Output contract |
| --- | --- | --- |
| Freeze sources | [`evidence/source_inputs.py`](src/catmodel/evidence/source_inputs.py) | `SourceBundleManifest` |
| Plan the study | [`setup/public_study.py`](src/catmodel/setup/public_study.py) and [`setup/contextual_inputs.py`](src/catmodel/setup/contextual_inputs.py) | `PublicFrontierForecast`, `PublicFrontierQuadrature`, `ContextualRiskInstrument` |
| Collect and validate | [`collection/contextual_collection.py`](src/catmodel/collection/contextual_collection.py) and `setup/contextual_inputs.py` | `ContextualRiskArtifact`, raw attempts and prompts |
| Import or build a setup | `setup/public_study.py`, [`setup/contextual_import.py`](src/catmodel/setup/contextual_import.py) or [`setup/store.py`](src/catmodel/setup/store.py) | `RunSetup` and `ExecutionPlan` |
| Simulate | [`results/execution.py`](src/catmodel/results/execution.py) | `RunCapture` and `NativeResults` |
| Replay | `results/execution.py` and [`results/reduction.py`](src/catmodel/results/reduction.py) | `NativeResults` from existing draws |
| Summarize | [`results/results_summary.py`](src/catmodel/results/results_summary.py) | Markdown and CSV |
| Export | [`results/results_export.py`](src/catmodel/results/results_export.py) | `ResultsExport` and checksummed files |

[`catmodel study STUDY OUTPUT`](src/catmodel/cli/_study.py) runs the stage commands as subprocesses and records each request beside its output for `--resume`. The [command map](docs/workflows.md) lists the individual commands. The [file guide](docs/setup-run-results.md) describes the saved records. Collections can reuse an [answer table](runbook.md#answer-table). [Respondent calibration](runbook.md#respondent-spread-calibration) runs separately and never adjusts study inputs.

## From the equation to the code

[`compile_contextual_node`](src/catmodel/setup/contextual_node.py) converts one scenario's answers into a distribution of incidents. [`public_frontier_setup_fields`](src/catmodel/setup/public_frontier.py) assembles these distributions into joint states. The table follows the [model equation](methodology.md#the-equation) from capability to annual losses.

| Quantity | Implementation |
| --- | --- |
| Capability condition `c` | [`public_frontier_quadrature`](src/catmodel/forecast/public_frontier_quadrature.py) selects paths. For fixed scores, `bracket_anchors` and `interpolated_rate` in `setup.contextual_node` interpolate between anchors. |
| Count quantiles `Q` | [`chain_count_law` and `pooled_count`](src/catmodel/elicitation/chain_law.py) combine chain and direct counts after the [EAL cross-check](src/catmodel/elicitation/eal_crosscheck.py). [`hierarchy_outcome`](src/catmodel/setup/contextual_hierarchy.py) supplies category factors to [`contextual_respondent_selections`](src/catmodel/setup/contextual_setup.py). |
| Annual rate `Λ_s` | [`parameter_scores` and `score_multiplier`](src/catmodel/simulation/incident_runtime.py) draw the normal score and scale the mean rate. [`stretched_score_quantiles` and `epistemic_mean`](src/catmodel/elicitation/epistemic.py) evaluate the quantile function and mean. |
| Count `N_s` | `incident_runtime._origin_counts` calls [`poisson_counts`](src/catmodel/probability/count_inversion.py) to invert one uniform draw. |
| Severity `X` and components | [`Distribution`](src/catmodel/probability/distributions.py) implements the spline, GPD tail, large-loss anchor and cap. `contextual_node._shared_total` builds the distribution. `_branch_outcomes` and `_component` split each draw. |
| Lab loss | `_component` assigns provider costs and compensation weights. `_lab_losses` sets the cap. [`linear_values`](src/catmodel/simulation/incident_linear.py) applies both to each incident. |
| Annual business loss `H_s` | `contextual_node._lab_annual_business_loss` builds the distribution. `incident_runtime._add_annual_lab_losses` draws once per affected year. |
| Annual loss `L` | [`simulate_incident_state`](src/catmodel/simulation/incident_runtime.py) sums annual losses using [`component_view_weight`](src/catmodel/simulation/components.py) for each view. Only gross and lab views add business loss. |
| State weights `w_z` | `public_frontier_setup_fields` multiplies forecast weights by respondent weights from [`pooled_weights`](src/catmodel/setup/excluded_samples.py). |
| Expected annual loss | [`analytic_linear_eals`](src/catmodel/simulation/incident_moments.py) computes state means with `at_least_one_probability` for business loss and `capped_episode_lab_mean` for capped lab loss. |
| Annual distribution | [`CapabilityMixture`](src/catmodel/simulation/capability_mixture.py) combines simulated years across states. `native_mixture_mean` combines state means. |

## Where to start

### Adding a scenario

Follow [adding a scenario](docs/adding-a-scenario.md) to update the taxonomy, roster and evidence. Collect new answers before including the scenario in a study.

### Changing a law

1. Update the [implementation](#from-the-equation-to-the-code) and the independent mean calculation in `simulation.incident_moments`.
2. Test against a [separate calculation](TESTING.md#numerical-tests). A changed analytic mean invalidates replay of older captures. Rerun the affected setups.
3. For material numerical changes, [compare before and after](model-governance.md#change-controls) with fixed seeds.

### Adding a results field

1. Put headline metrics in `HeadlineResults`, report-only analyses in `ResultsExhibits` and per-view details in `diagnostics`. The latter two go in `results.diagnostics.json`.
2. Declare the field in [`contracts/results.py`](src/catmodel/contracts/results.py). Use `NotRequired` for optional fields and `Literal` for fixed choices. Name reason fields `reason` or end them in `_reason` or `_reasons` to use the reason table.
3. Increment `RESULTS_SCHEMA_VERSION` for any change to either file's fields, types or meaning. Run `uv run python scripts/generate_results_schemas.py` and commit the [schemas](contracts/results/). [Schema tests](tests/test_results_schema.py) also check headline size.
4. For a new difference or standard error, add its operands to the export tolerance tables in `results.results_export._scale_of`.
5. Document new sections in the [file guide](docs/setup-run-results.md#results-files) and describe the change in the pull request.

### Adding a CLI option

- Put public-study-only import flags in `_PUBLIC_STUDY_ONLY` in [`cli/_workflow.py`](src/catmodel/cli/_workflow.py) so `--run-directory` rejects them.
- Record choices that change a calculation in the setup or plan. Keep operational settings such as worker count out of their identities.
- Update the [command map](docs/workflows.md) and [runbook](runbook.md). Exercise the option in [workflow tests](tests/test_workflow_cli.py) or [collection CLI tests](tests/test_contextual_risk_cli.py). Check the [CLI contract](tests/test_cli_stages.py).

## Terms in the code and in the documentation

These names differ from the [glossary](docs/glossary.md) or depend on the package.

| Code | Meaning |
| --- | --- |
| `contextual`, `capability-risk` | Questions about one lab, model and deployment |
| `ContextualRiskNode` | A scenario as presented in an instrument. A forecast node holds a capability path. |
| `cell` | Usually a scenario. A composition `cell_id` identifies a loss form. |
| `episode` | One simulated incident. `CampaignLaw` describes multi-member incidents in authored setups. |
| `terminal_event_unit`, `qualified_terminal` | What counts as one incident |
| `severity_occurrence_scope`, `occurrence_unit_id` | The unit of severity. `oep_*` views take the year's maximum occurrence. |
| `event_chain.cohort` | The year's set of opportunities |
| `origin_regime`, `misuse_role`, `failure_role` | What started the incident and what the AI did |
| `provider` | The lab in scenarios, the API provider in `llm` and `collection` |
| `source_model_status`, `capability_access` | Public or not-yet-public source model, with the corresponding public or internal exposure base |
| `fixed_controls`, `policy_period_start_utc`, `policy_period_end_utc` | Safeguards and study year |
| `epistemic`, `ParameterRankLaw` | Uncertainty about an expected count |
| `Alternative` | A comparison arm |
| `welfare`, `lab_compensation`, `lab_annual_business_loss` | Societal harm, compensation share η and annual business loss H |

## Repository layout

| Path | Contents |
| --- | --- |
| [`scenarios/`](scenarios/) | Scenario YAML by origin, shared rosters, tail classes and generated catalog |
| [`contracts/`](contracts/) | Taxonomy, thresholds and results schemas |
| [`registries/`](registries/) | Coverage gaps and roster lineage |
| [`config/`](config/) | Stipulated setups and the example study |
| [`data/`](data/) | Forecast inputs, source cards, threat models, profiles, reference values and calibration seeds |

The wheel includes these directories, with only selected files from `data/`. [`catmodel.resources`](src/catmodel/resources.py) locates them in a checkout or installed wheel.

## Package map

Imports flow down the ten layers in [`pyproject.toml`](pyproject.toml). Separate packages in the same row cannot import each other. `uv run lint-imports` checks the boundaries, excluding imports under `TYPE_CHECKING`. [Contract tests](tests/test_import_contract_config.py) check layer membership and private imports.

| Layer | Packages under `catmodel` | Responsibilities |
| ---: | --- | --- |
| 1 | [`cli`](src/catmodel/cli/) | Parse commands, global options and flags. Only this layer uses Click. |
| 2 | [`collection`](src/catmodel/collection/), [`results`](src/catmodel/results/) | Collect provider responses, or simulate, replay and report. Only collection calls the LLM transport. |
| 3 | [`setup`](src/catmodel/setup/) | Plan studies, replay captured answers, compile incident laws and save setups. |
| 4 | [`calibration`](src/catmodel/calibration/), [`evidence`](src/catmodel/evidence/), [`forecast`](src/catmodel/forecast/), [`simulation`](src/catmodel/simulation/) | Fit respondent diagnostics, build source bundles, forecast capability and simulate losses. |
| 5 | [`elicitation`](src/catmodel/elicitation/) | Render questions, select follow-ups, parse answers and pool judgments. |
| 6 | [`contracts`](src/catmodel/contracts/) | Define typed records, validation rules and file formats. |
| 7 | [`probability`](src/catmodel/probability/) | Evaluate distributions, invert counts and compute weighted percentiles. |
| 8 | `config`, `frozen_calls`, [`scenarios`](src/catmodel/scenarios/), `worker_pool`, `worktree` | Load profiles, replay calls, read scenarios, distribute work and record code identity. |
| 9 | Shared utilities and `llm` | File handling, hashing, logging, vocabulary, resource lookup, numerical threads and provider transport. |
| 10 | `validation_errors` | Stable codes and locations sent back on retries. |

Two boundaries matter when changing how respondents are asked.

- [`question_flow`](src/catmodel/elicitation/question_flow.py) determines the next call and parser for collection and replay. [`frozen_calls`](src/catmodel/frozen_calls.py) validates stored attempts. [`collection_scheduler`](src/catmodel/collection/collection_scheduler.py) controls request rates, and [`collection_workers`](src/catmodel/collection/collection_workers.py) shares each model's ceiling across processes.
- The capability CLI and collection cannot import the source-bundle builder. Only [`source_inputs`](src/catmodel/evidence/source_inputs.py) builds a bundle from a recipe. [`source_bundle`](src/catmodel/evidence/source_bundle.py) reads and validates it.

## Cross-cutting ideas

### Identities and hashing

Most identities use SHA-256 of canonical JSON (sorted keys, compact separators and no NaN). Timestamps of execution and worker counts stay outside these identities. The setup includes code provenance and the numerical environment. Its scientific fingerprint excludes both.

| Identity | What it covers | Recorded in |
| --- | --- | --- |
| Source bundle | `manifest.yaml`, including source checksums and metadata. `provenance.yaml` is separate and unauthenticated. | Instrument's `source_bundle_manifest_sha256` |
| Instrument | Frozen questions' specification and respondents | Collection plan and artifact (`instrument_sha256`) |
| Frozen call | Call ID, respondent, prompt digest and parser protocol (name, schema and code) | `calls/`, `acquisition/` and `parser-protocols/` |
| Setup | `setup-manifest.json` with code provenance and file checksums | Capture's `originating_setup_sha256` |
| Scientific fingerprint | Scientific inputs without disclosure prose, setup ID or execution plan | Capture's `originating_scientific_sha256` and result's `analysis_spec` |
| Conditional key | One arm and state's compiled laws, populations, entities, period and deployments | Capture, per arm and state |
| Capture | `run-capture.json` excluding its own digest. Each array file is named by its SHA-256. | `content_sha256` |
| Result | `analysis_spec`, including scientific and plan digests, capture provenance, weights, tail levels and reducer | `analysis_sha256` in `results.json` |
| Reason | First 12 hexadecimal digits of the text's SHA-256 | `reasons` in each results file |

Arms share a simulation when a state's conditional key, years and controls match.

### Replay re-derives and compares

Checksums detect changed bytes. Readers also check the current version and reconstruct what they can.

- **Collection.** Validation and import parse the raw responses again and check that the recorded answers follow from them.
- **Setup.** The builder decodes the files before publishing them and compares them with the inputs. The loader checks checksums and rejects untracked files.
- **Capture.** Replay and export recompile laws, check conditional keys and recompute support, analytic EALs, work counts, small-event splits and tail gate rounds.
- **Results.** [`load_results`](src/catmodel/results/results_file.py) verifies the schema and analysis digest. [Export verification](docs/setup-run-results.md#evidence-and-verification) also reproduces the result from its capture.

### Determinism

From one commit and its inputs, the bundle, forecast, plan and frozen prompts rebuild byte for byte. Providers can return different samples on repeated calls. Keep the captured responses for replay.

- [Philox streams](src/catmodel/probability/keyed_streams.py) use the plan seed, state, risk unit and purpose. Import defaults to seed 42. A year's draws stay the same across batch sizes, requested views, worker counts and longer runs.
- [Count inversion](src/catmodel/probability/count_inversion.py) uses the same uniform draw for an arm and its control, pairing their counts.
- CPU and BLAS differences can affect long sums. Export comparisons allow a relative tolerance of 10⁻⁹. [Numerical comparisons](src/catmodel/probability/numerics.py) use tie tolerances or stated decimals. Set [one BLAS thread per process](src/catmodel/linear_algebra_threads.py) before importing NumPy.

### The tail gate

[`simulation.tail_gate`](src/catmodel/simulation/tail_gate.py) checks precision after each round. If the driver views fail, the arm doubles its years until the next round would exceed its budget. Unconverged statistics are `withheld`. Replay checks the recorded rounds against the [convergence rules](methodology.md#numerical-execution-and-outputs).

### Forecast quadrature and conditioned questions

[`public_study`](src/catmodel/setup/public_study.py) fits the forecast and saves nodes and weights in `public-frontier.json`. [`question_text`](src/catmodel/elicitation/question_text.py) renders the node's path as a dated ECI table for each source status. Import reproduces the [quadrature rule](methodology.md#trajectory-quadrature) before building the joint states.

### Governed constants and the assumption register

Keep constants and their evidence status near the code that uses them. For example, `DEFAULT_YEARS_PER_STATE` in [`contracts.incident`](src/catmodel/contracts/incident.py) cites [`NUM-BUDGETS`](assumptions.md#num-budgets). Scenario choices such as [tail shapes](scenarios/severity_governance_policies.yaml) live in data files.

[`sensitivity_catalog`](src/catmodel/setup/sensitivity_catalog.py) maps register entries to comparison families and explains unavailable challenges. [Tests](tests/test_assumption_register_sensitivity.py) check the mapping. Each [source bundle](runbook.md#1-evidence-and-scope) has its own assumption list, which may be empty.

### Write-once outputs

[`artifacts`](src/catmodel/artifacts.py) publishes complete files without overwriting them. Most commands stage a directory beside its destination, then rename it into place. [`output_paths`](src/catmodel/output_paths.py) rejects destinations inside existing bundles, setups, captures or results. Collections can resume in place.

## Tests

See [finding a test](TESTING.md#finding-a-test) and the [required checks](TESTING.md#repository-checks).
