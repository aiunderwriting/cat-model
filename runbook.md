# Model Runbook

For an offline run, start with the [quickstart](README.md#quickstart). Use [`catmodel study`](#a-small-study) to run a public-frontier study from a directory. Follow the manual steps 1–6 when you need to inspect intermediate outputs, use fixed ECI scores or replay a capture.

## A small study

This dry run uses the bundled [hypothetical lab](#hypothetical-frontier-lab-study) and the `dev` profile. Start from a clean checkout after `uv sync --frozen` and choose a new directory outside it.

```sh
uv run --frozen catmodel study config/studies/hypothetical-frontier-lab ../small-study \
  --profile dev --nodes 3 --scenario output_reliance_software --dry-run
```

Inspect `../small-study/public-study/collections/*/calls/*/request.json`. Three forecast paths plus a no-progress path, each with two source statuses, give eight contexts. Two questions per context × two models × five samples make **160 initial requests**. The dry run sends none.

To collect **paid responses**, set the [provider keys](.env.example) in your environment or `.env` and rerun the command with `--live --resume` in place of `--dry-run`. Allow for follow-ups and retries. The command validates the answers, imports the setup, runs the simulation and writes `../small-study/summary/summary.md` and `../small-study/export/`.

### Your own study directory

Copy `config/studies/hypothetical-frontier-lab` to a directory such as `../my-lab`, edit the inputs and pass that directory as the first argument to `catmodel study`. Its name becomes the setup ID. If you pass a symlink, the command uses the link's name.

| File in the study directory | When needed |
| --- | --- |
| `context.json`, `public-assembly-assumptions.json` | Required. Describe the lab, deployment and assumptions as in [step 2](#public-frontier-trajectory-studies). |
| `forecast.json` | Defaults to the [forecast template](data/capability/public-frontier-forecast-template.json). |
| `authored-source/recipe.yaml` | Required when building a bundle. Supply the files named in `files` and `sources[].metadata_file` relative to the recipe, with the defaults below. Subdirectories are preserved. |
| `authored-source/assumption_register.yaml` | Required by the [example recipe](config/studies/hypothetical-frontier-lab/authored-source/recipe.yaml). Match the register's `source_bundle_id` and `source_bundle_version` to the recipe's `bundle_id` and `bundle_version`. |
| `authored-source/epoch_eci_scores.csv`, `authored-source/epoch_eci_scores.provenance.yaml` | Default to the files of the same names in [`data/capability/`](data/capability/). Supply matching provenance with a new snapshot. |
| `authored-source/elicitation_source_cards.yaml`, `authored-source/threat_models.yaml` | Default to [the source cards](data/elicitation_source_cards.yaml) and [threat models](data/threat_models.yaml) in `data/`. |

Building a bundle requires a clean committed checkout. The command stages the source files together under `OUTPUT/authored-source/`. With `--source-bundle DIR`, it uses an existing bundle and needs no `authored-source/` directory. Use this option with an installed wheel or a checkout with local changes.

For the same small design, use one `--scenario` and `--nodes 3`. A [profile](#model-profiles) with one model and `samples_per_question: 1` reduces this to 16 requests. That leaves no way to estimate sampling error or leave one model out.

## 1. Evidence and scope

For the manual commands, put your recipe, its source files and the three JSON inputs from [step 2](#2-contextual-labdeployment-questions) in `../study-inputs`. The [example files](#hypothetical-frontier-lab-study) show the layout. Build the source bundle from a clean committed checkout. Use new paths for each `--output`.

```sh
inputs=../study-inputs
work=../study-run
uv run --frozen catmodel package build-source-bundle \
  --recipe "$inputs/recipe.yaml" --output "$work/source-bundle"
```

The recipe's `files` map pairs each bundle path with a file relative to the recipe. Keep the files inside that directory.

| Bundle path | Contents |
| --- | --- |
| `evidence/source_cards.yaml` | Dated excerpts and the ordered list of cards for each scenario. Cite sources by HTTPS URL or dated reference. Include only what the source reports. |
| `assumptions/assumption_register.yaml` | The study's assumptions. The list may be empty. |
| `evidence/epoch_eci_scores.csv` | [Epoch's score table](data/capability/README.md) for a forecast without its own release list. |
| `evidence/threat_models.yaml` | Optional [threat models](docs/threat-models.md) quoted after the source cards. |

For external snapshots, `sources` pairs the bundle's `snapshot_path` with a local `metadata_file`. Record the URI, vintage, transformations, loader, `qa_status` and `license_access_basis`. See the [recipe](config/studies/hypothetical-frontier-lab/authored-source/recipe.yaml) and [Epoch metadata](data/capability/epoch_eci_scores.provenance.yaml).

Keep elicited answers out of the bundle. Each instrument records the SHA-256 of `manifest.yaml`. Intake checks `evidence_file` references against the captured bytes. The separate `provenance.yaml` records the commit and input digests outside that identity and is unauthenticated.

## 2. Contextual lab/deployment questions

### Public-frontier trajectory studies

A study asks about one lab's models and deployments along several possible paths of public AI capability. Prepare these inputs.

| File in `$inputs` | What to specify |
| --- | --- |
| `forecast.json` | One general Epoch Capabilities Index (ECI) coordinate per lab on a common scale. Start from the [forecast template](data/capability/public-frontier-forecast-template.json) or [supply releases](docs/capability-frontiers.md#joint-public-frontier-forecast). Set any nondefault `pace_cap` before planning. |
| `context.json` | The studied lab, models, deployments, period, scales and safeguards. Start the study year on or after the forecast date. See the [example context](config/studies/hypothetical-frontier-lab/context.json). |
| `public-assembly-assumptions.json` | Explain `exposure_rationale`, `residual_independence_rationale` and `parameter_coupling_rationale`. [Example](config/studies/hypothetical-frontier-lab/public-assembly-assumptions.json) |

The planner fills in the respondents, bundle digest and capability fields of [`ContextualRiskInstrument`](src/catmodel/contracts/contextual_risk.py). In `context.json`, check three things.

- **Source status** is fixed when the incident begins. In `source_statuses`, `public` and `not_yet_public` must override the same subset of `model`, `deployment`, `deployment_binding`, `capability_access`, `exposure`, `fixed_controls` and `fixed_adoption`.
- **Deployment scales** must cover every exposure base in the selected event chains. Use `fixed_exposure` for fixed scales. For `path_linked_exposure`, give each scale an as-of level and an equal or higher median-path level, and set `max_growth_multiple` above 1. The planner fills each `{scale_id}` in `use_population` per path.
- **Scenarios** come from `nodes` or repeated `--scenario ID` flags. Use `--scenario all` alone for the [full catalog](docs/taxonomy.md). Multiple scenarios require `independent_node_origins_rationale`. A [changed population](docs/adding-a-scenario.md#changing-a-scenario) needs fresh answers.

```sh
uv run --frozen catmodel --profile dev capability-forecast public-study \
  --source-bundle "$work/source-bundle" --forecast "$inputs/forecast.json" \
  --context "$inputs/context.json" --scenario all \
  --assumptions "$inputs/public-assembly-assumptions.json" \
  --output "$work/public-study"
```

By default, seven [trajectory nodes](docs/capability-frontiers.md#trajectory-quadrature) plus a no-progress node give 16 contexts, two per path. `--nodes` accepts odd counts from three. For [variant studies](#variant-studies), choose 7, 11, 15 or the next count in that sequence.

Before collecting, check the fitted [forecast](docs/capability-frontiers.md). Inspect each lab's `likelihood_release_ids` and `as_of_value` and the trend discrepancy in `trend-posterior.json`. Check `forecast-comparison.json` for stale lab records and a leave-one-out residual RMS near one. A [conditioning pilot](#conditioning-pilot) can test whether respondents distinguish the paths.

For conditional estimates at fixed scores, see [fixed ECI anchors](#fixed-eci-anchors).

## 3. Collection settings and validation

Preview the questions using the same [profile](#model-profiles) as in step 2. A dry run freezes the initial prompts without calling a provider.

```sh
uv run --frozen catmodel --profile dev capability-risk collect \
  --study "$work/public-study/public-study.json" \
  --source-bundle "$work/source-bundle" --dry-run
```

**Check the volume before paying for calls.** For each context and respondent sample, the full catalog asks <!-- scenario-count:questions -->78<!-- /scenario-count --> initial questions (<!-- scenario-count:cells -->32<!-- /scenario-count --> direct, <!-- scenario-count:cells -->32<!-- /scenario-count --> event-chain and <!-- scenario-count:parents -->14<!-- /scenario-count --> taxonomy parents). A subset asks only the first two kinds. Budget about 1.5 times the initial count for [follow-ups and retries](methodology.md#event-populations-and-frequency). An [answer table](#answer-table) can reuse earlier responses.

Review `collections/*/calls/*/request.json` under the study directory. For live collection, set [API keys](.env.example) for all models and repeat the command **without `--dry-run`**. Respondents have no search or tools. The provider must allow the study's risk questions. See [failures and resumption](#failures-and-resumption) and [throughput](#what-bounds-throughput).

After collection, replay each context offline. Validation checks responses against the exact prompts and answer schema. It cannot assess the accuracy of a judgment.

```sh
for capture in "$work"/public-study/collections/*/; do
  uv run --frozen catmodel capability-risk validate --run-directory "$capture" || break
done
```

| Report field | What to check |
| --- | --- |
| `call_limits` | Output stops, refusals, provider failures, lost connections, queue times and generation times. Raise a binding output ceiling or deadline in a fresh run. |
| `unanswered_cases`, `exhausted_calls` | Inspect attempts under `calls/` for the failed rule or provider's `stop_reason`. Three failed validations exhaust a call. |
| `unanswered_scenarios` | A model missed a scenario in over 10% of this context's samples. Import applies the threshold across the whole study. |

## 4. Build a setup and run it

Import freezes the study inputs and selects six [comparison families](docs/setup-run-results.md#contextual-comparisons) by default. **If you plan to report lab loss**, use the [import command with both lab-loss comparisons](#lab-loss-comparisons) in place of the one below.

```sh
uv run --frozen catmodel setup import \
  --study "$work/public-study/public-study.json" \
  --setup-id public-frontier --output "$work/setup"
uv run --frozen catmodel setup inspect --setup "$work/setup"
```

- Repeated `--comparison-family FAMILY` flags **replace** the defaults. Use `all` alone for the full catalog.
- For hand-authored inputs, use [`setup build`](docs/setup-run-results.md#frozen-workflow) instead of import.

Before running, inspect the [workload](#choosing-the-worker-count) and `excluded_samples`. When a model misses a scenario in over 10% of its samples, other models at the same node supply that scenario's answers. Import excludes other incomplete samples. A missing lab-loss estimate affects only lab-loss and gross views. See the [pooling rules](methodology.md#pooling-and-parameter-uncertainty) for rejection limits.

```sh
uv run --frozen catmodel run --setup "$work/setup" --output "$work/model-run"
uv run --frozen catmodel results summary \
  --results "$work/model-run/results.json" --output "$work/summary"
```

Open `$work/summary/summary.md` and check [what you can report](#6-reporting-and-failures). Keep `$work/model-run/capture/` for replay.

## 5. Derive results from a capture

Replay recalculates results without simulating. Export bundles the setup, capture, results and capability files for another reader.

```sh
uv run --frozen catmodel results replay --setup "$work/setup" \
  --capture "$work/model-run/capture" --level 0.95 --output "$work/replay"
uv run --frozen catmodel results export --setup "$work/setup" \
  --capture "$work/model-run/capture" --results "$work/replay/results.json" \
  --output "$work/export"
```

`--level` adds a tail level. [`--weights`](docs/setup-run-results.md#replay-weights) changes state probabilities within the captured support. Changes to a law, ownership or occurrence grouping require a new run.

Omit `--results` to export the original plan. By default [exports](docs/setup-run-results.md#portable-results-and-conditional-distributions) omit captured prompts, responses and parsed answers. `--include-answers` copies them. Check [redistribution rights and sensitive material](docs/limitations.md#11-captured-evidence-can-carry-third-party-rights) before sharing.

## 6. Reporting and failures

Before quoting a number, check the [evidence basis, coverage and statistic status](docs/setup-run-results.md#readable-summary). Keep omitted populations visible as unquantified. Never substitute zero for a missing result.

- Check `respondent_sampling` before interpreting a change. An absolute `sampling_z` below 2 puts it within respondent-sampling noise.
- Check `trajectory_quadrature` before comparing forecasts. [Refine the study](#refining-a-forecast) if the difference between rules exceeds the sampling noise.
- Review the leaf judgments behind unresolved `frequency_estimate.eal_crosscheck` cases and flagged plausibility checks. Rerunning a simulation won't resolve them.

The [results guide](docs/research-results.md) covers interpretation and [intended purpose](model-intended-purpose.md#interpretation-and-exclusions) lists the disclosures to include. Fix checksum, population, acquisition and completeness errors at the source. Never patch a generated manifest, restamp stale evidence or invent missing answers.

## Other study designs

### Lab-loss comparisons

To report lab loss, [add both lab-loss comparisons](assumptions.md#declared-and-executed-sensitivity-scope) to the defaults. Use this import in [step 4](#4-build-a-setup-and-run-it), then continue with `setup inspect`.

```sh
uv run --frozen catmodel setup import \
  --study "$work/public-study/public-study.json" \
  --setup-id public-frontier --output "$work/setup" \
  --comparison-family public_forecast \
  --comparison-family model_pooling_leave_one_out \
  --comparison-family tail_shape --comparison-family uncapped_severity \
  --comparison-family exposure_scale --comparison-family safeguard_level \
  --comparison-family lab_loss_cap --comparison-family lab_loss_provider_only
```

### Fixed ECI anchors

For conditional what-if results, build one instrument at fixed ECI anchors. In `fixed-context.json`, supply `capability_scale`, `capability_domain_id`, `reference_eci`, `integer_min`, `integer_max` and `anchor_scores`. The anchors must span the integer range and include the exact reference score. If the context has `source_statuses`, select one with `--source-status`.

```sh
uv run --frozen catmodel --profile dev capability-risk build-instrument \
  --source-bundle "$work/source-bundle" --context "$inputs/fixed-context.json" \
  --scenario all --output "$work/instrument.json"
uv run --frozen catmodel --profile dev capability-risk collect \
  --instrument "$work/instrument.json" --source-bundle "$work/source-bundle" \
  --run-directory "$work/fixed-run" --dry-run
```

After [live collection](#3-collection-settings-and-validation), validate and import the single capture.

```sh
uv run --frozen catmodel capability-risk validate --run-directory "$work/fixed-run"
uv run --frozen catmodel setup import --run-directory "$work/fixed-run" \
  --setup-id fixed-eci --output "$work/fixed-setup"
```

Run this setup as in [step 4](#4-build-a-setup-and-run-it). It has a [conditional distribution](docs/setup-run-results.md#portable-results-and-conditional-distributions) at every modeled integer score, a reference arm only and no insurance terms.

### Variant studies

Two comparisons need separate collections. `exposure_scale` halves or doubles every path-linked scale. `safeguard_level` substitutes the context's `weaker` or `stronger` safeguards.

1. Repeat `public-study` in a new directory with `--variant half`, `double`, `weaker` or `stronger`. For a headline study with `n` interior nodes, set `--nodes` to `(n − 1)/2` (7 for 15, 3 for 7). Each variant uses three samples per model.
2. Collect and validate each study separately. Each collection uses the full concurrency allowance.
3. Append `--variant-study path/to/public-study.json` to the headline import for each variant.

Import checks the forecast, period, nodes and instruments. The control for each comparison reweights the headline samples to the same nodes (`exposure_scale::embedded_control` or `safeguard_level::embedded_control`).

### Refining a forecast

[Trajectory quadrature](methodology.md#trajectory-quadrature) compares expected annual loss (EAL) on all `n` interior nodes with EAL on an embedded subset of `(n − 1)/2` nodes. A noisy difference calls for more samples per node. A difference well beyond sampling noise calls for more nodes.

To refine, plan the same inputs with `2n + 1` nodes in a new directory. Each old context reappears unchanged. Collect with `--answers` pointing to an [answer table](#answer-table) of the first collection so you pay only for new questions.

### Conditioning pilot

Before a large collection, check [whether the path affects answers](docs/limitations.md#6-the-capability-forecast-rests-on-few-releases). The pilot compares the planned questions (`reference`), scales fixed at their median-path levels (`fixed_scale`) and the trajectory table with lab columns reversed (`placebo`).

```sh
uv run --frozen python scripts/conditioning_pilot.py plan "$work/pilot" \
  --source-bundle "$work/source-bundle" --context "$inputs/context.json" \
  --forecast "$work/public-study/forecast.json" \
  --scenario fraud_individuals --scenario output_reliance_software
uv run --frozen python scripts/conditioning_pilot.py collect "$work/pilot" --dry-run
```

Defaults are three interior nodes plus no progress and the `example` profile (15 respondent samples). All three arms together cost **720 initial calls per scenario**. Adjust `--nodes`, `--profile`, `--profiles` or `--samples` at planning. Collect with `--arm` for one arm or `--answers` for reuse.

For paid collection, replace `--dry-run` with `--live`. Then run the analysis.

```sh
uv run --frozen python scripts/conditioning_pilot.py analyse "$work/pilot" \
  --output "$work/pilot-analysis"
```

Read `pilot.md` alongside `pilot.csv`. The verdicts are informal checks. One noise floor is the within-model standard deviation of log answers at one node. With the defaults and equal noise across groups, standard errors are about 0.35 noise floors for the fitted change across paths and 0.18 for the placebo log ratio. Keep pilot results separate from study imports.

## Hypothetical frontier lab study

The [example study](config/studies/hypothetical-frontier-lab/) supplies the files for steps 1–2. [`catmodel study`](#running-the-hypothetical-lab-study) stages the source files automatically. To follow the steps manually, copy them into a new directory first.

```sh
example=config/studies/hypothetical-frontier-lab
mkdir ../study-inputs
cp "$example"/*.json "$example"/authored-source/*.yaml \
  data/capability/epoch_eci_scores.csv data/capability/epoch_eci_scores.provenance.yaml \
  data/elicitation_source_cards.yaml data/threat_models.yaml ../study-inputs/
cp data/capability/public-frontier-forecast-template.json ../study-inputs/forecast.json
```

Refresh the context's cutoff dates and the forecast's as-of date together. The bundle's assumption list is empty. Its assumptions live in the [register](assumptions.md) and the study files.

### Example assumptions and limitations

- [The lab and deployments](assumptions.md#pop-hypothetical-lab) are hypothetical. Deployment scales grow with capability, up to three times their growth on the median path.
- [Safeguard levels](assumptions.md#pop-safeguard-level) change permissions, scope and monitoring together. They hold adoption and human review fixed. Withholding a model would change adoption, and changing who reviews actions could move incidents between scenarios. The baseline has no cited source. The stronger level combines published measures that no lab is known to apply together.
- The three fastest of 15 paths gain 65–78 ECI points in 14 months, against 18 the previous year. They carry under 1% of forecast weight but would contribute 20% of EAL if loss grew with the fourth power of progress.
- Only [about 0.3% of a direct question's characters](docs/example-questions/fastest-trajectory.diff) differ between the slowest and fastest paths.

### Running the hypothetical-lab study

The `example` profile takes five samples each from OpenAI, Anthropic and xAI. At 15 interior nodes the headline study has 32 contexts and 37,440 initial calls. Each variant adds 16 contexts and 11,232 calls. The dry run below freezes **59,904 requests** and takes about 15 minutes on four cores and 4 GB of disk. See [memory and disk requirements](#choosing-the-worker-count) before running the simulation.

```sh
uv run --frozen catmodel study config/studies/hypothetical-frontier-lab ../hfl-run \
  --variant weaker --variant stronger --dry-run
```

Review prompts in `../hfl-run/*/collections/*/calls/*/request.json`. To proceed with paid collection, replace `--dry-run` with `--live --resume`. `catmodel study` collects one study at a time, validates each context, imports the setup, runs it and writes the summary and export.

| Option | Effect |
| --- | --- |
| `--variant NAME` | Add `weaker`, `stronger`, `half` or `double`. Repeat for more variants. Omitted variants stay unavailable. |
| `--scenario ID`, `--nodes N` | Restrict the catalog or change the default 15 interior nodes. See [a small study](#a-small-study). |
| `--profile NAME`, `--profiles FILE` | Change the respondent roster or settings. |
| `--source-bundle DIR`, `--answers DIR` | Reuse a bundle or a table of responses. |
| `--comparison-family FAMILY` | Replace the default comparisons. Repeat for more families. |
| `--resume` | Continue the same request in an existing directory. |

`catmodel study` accepts the same [lab-loss comparisons](#lab-loss-comparisons) as `setup import`.

On resume, the command skips validated outputs matching `<output>.request.json`. A dry run skips a collection when its frozen instrument, plan and initial requests match what the collector would write. With `--answers DIR`, it runs the collector to report how many requests the table covers. A live run [continues collections](#failures-and-resumption) from stored calls.

If the old script built your bundle, pass `--source-bundle OUTPUT/source-bundle` with `--resume` to keep using that exact bundle even if the recipe has changed. The command reads the setup ID from the setup manifest when the request record lacks it.

Move invalid outputs aside. Changed nodes, variants or inputs require a new directory. To change only comparisons, move `setup/`, `model-run/`, `summary/` and `export/` aside and resume with the new flags. This keeps the plans and collections.

## Collection reference

### Model profiles

Use `catmodel --profile NAME` before the subcommand. The CLI reads `CATMODEL_PROFILES` or, if unset, [the bundled profiles](data/example_model_profiles.yaml). Stage commands default to `dev`. The `study` command defaults to `example` and also accepts `--profile NAME` and `--profiles FILE` after the command name.

For a custom profile, save a file like this and set `export CATMODEL_PROFILES=../my-profiles.yaml` to its path. Use `--profile mine` for planning and collection.

```yaml
profiles:
  mine:
    models:
      - provider: anthropic
        model_id: "claude-opus-5-5"
        reasoning_effort: high
        max_output_tokens: 128000
    settings:
      samples_per_question: 1
      max_concurrency: 20
      max_concurrency_by_provider: {}
      request_timeout_seconds: 600.0
```

All profiles in the file must [validate](src/catmodel/config.py). Give each model a unique ID within its profile and a `max_output_tokens` ceiling. Settings are optional. Use 1–100 samples per question and 1–1,000 concurrent requests per model. A provider override applies to each of its models. The collection must cover the instrument's entire roster.

A provider that rejects the output ceiling stops collection. To probe support, `uv run --frozen python scripts/probe_output_ceilings.py --profile test` makes **one paid call per model**. Restrict it with repeated `--model MODEL_ID` flags. Probe Google, Meta and OpenRouter models before first use. The repository tests those requests only offline.

### Failures and resumption

LiteLLM sends OpenAI requests as background runs with `store: true` under the account's retention terms. Other providers stream responses. A cut stream or lost background run triggers a resend recorded as `connection_lost`.

| Failure | What happens after transport retries |
| --- | --- |
| Lost connection, timeout, 408, 429 or 5xx | The affected coordinate and respondent stop. Collection continues, then exits nonzero and lists incomplete contexts and calls. |
| Other client error, such as 401 | Collection stops immediately. |
| Refusal or output limit | Counts as a failed validation attempt. The call ends after three failed attempts. |

**To resume**, fix the cause and rerun the same collection command. Failed requests keep their original prompts. After three provider failures on one call, wait for the outage to clear and move that context's capture directory aside (the `capture` path under `collections/`).

Use a new run directory for changes to the profile, model, reasoning effort, deadline, output budget, response schema or parser. Concurrency is a scheduling setting, but `collection-plan.json` records the path and digest of a custom profiles file. Editing that file, even just to change concurrency, requires a new directory.

**To interrupt**, send Ctrl-C or SIGTERM to the parent `catmodel` process so workers cancel billable background requests. If a worker dies, find the run ID at `server-side run submitted` in the log and send `POST /v1/responses/{run_id}/cancel` with JSON body `{}`.

### What bounds throughput

A model with concurrency `c` and typical response time `t` seconds can answer about `c / t` requests per second. The slowest model sets the finish time. Rate limits reduce the affected model's concurrency by 10%, then successes raise it gradually.

`catmodel --workers N capability-risk collect --study …` divides contexts and each model's ceiling across up to N collectors. Each collector uses one core. Allow about 0.5 CPU-seconds per attempt (120 attempts per minute per core).

1. Sum `c / t` over the models and multiply by CPU-seconds per attempt. Add 25% for headroom. The `example` profile needs five or six cores at its ceilings.
2. With fewer cores, lower concurrency. Watch for CPU warnings, repeated `event loop late` messages and connection timeouts.

Allow about 6 GB of memory for the 15-node example at full concurrency with four collectors, plus about 0.4 GB per additional collector.

### Answer table

Use `--answers` to reuse responses across collections. To seed a table from earlier collections, use `catmodel answers add --answers ANSWERS COLLECTION...`. This also works for collections the current parser can no longer import.

```sh
uv run --frozen catmodel --profile dev capability-risk collect \
  --study "$work/public-study/public-study.json" --source-bundle "$work/source-bundle" \
  --answers "$work/answers" --dry-run
```

A dry run counts matching requests. Live collection sends only misses and adds every provider response. The key includes the exact system and user prompts, provider, model, reasoning effort, output budget and sample index. Reused responses undergo normal validation and carry `reused_from_answer_table`.

Refusals and output-limit stops are reused too. A provider can change the model behind an ID. Omit the table when you need independent samples.

### Respondent spread calibration

The [calibration](methodology.md#respondent-spread-calibration) compares count judgments with known outcomes. The fit is diagnostic only. Setups use `k = 1` and `b = 1`.

```sh
uv run --frozen python scripts/respondent_calibration.py collect \
  --seeds data/calibration/respondent_spread/seeds.yaml \
  --run-directory "$work/calibration" --profile example --dry-run
```

Match the study's profile and recollect after changes to its roster, reasoning effort, contract or output budget. Replace `--dry-run` with `--live` for paid collection. Then fit from the checkout containing the [seed package](data/calibration/respondent_spread/README.md) so the resolver digests match.

```sh
uv run --frozen python scripts/respondent_calibration.py fit \
  --run-directory "$work/calibration" \
  --resolutions data/calibration/respondent_spread/resolutions.yaml \
  --output "$work/respondent-spread-fit.json"
```

## Simulation resources and recovery

### Choosing the worker count

`catmodel --workers N` defaults to the CPUs available to the process. It applies to study collection, setup import, simulation, replay and export. `catmodel --workers N study` passes the count to each stage. On the same platform and dependencies, the [results and identities](ARCHITECTURE.md#determinism) are independent of N. `execution_context` records it.

Simulation, replay and export use temporary disk space beside the output for draws. Memory still grows with the number of states and arms. A synthetic 15-node study with both safeguard variants on four workers gave these estimates.

| Comparisons | Simulated arms | Peak memory | Allow |
| --- | ---: | ---: | ---: |
| Defaults | 7 | 5.3 GB | 8 GiB |
| `--comparison-family all` | 21 | Under 10 GB for run and export | 12 GiB |

With all families, the run used 14 GB of disk at peak and kept 5.5 GB.

### Simulation limits

Import starts at 1,024 years per state. The [tail gate](methodology.md#numerical-execution-and-outputs) doubles years until convergence or the next round would exceed 2,000,000 state-years for the reference or 500,000 per simulated comparison. A 1-in-N level needs roughly `160 × N` equally weighted state-years. Unconverged statistics remain `withheld`.

A state over its work allowance stops the run before capture. Reimport with larger `work_allowances`. The Python functions `import_public_frontier_study` and `import_contextual_setup` also accept `max_reference_state_years`, `max_comparison_state_years`, `years_per_state` and `seed` (default 42).

### Recovering a capture

If simulation finished but results failed, follow the `results replay` command in `INCOMPLETE.txt` beside `capture/`. A killed run can leave a complete capture in `.run-…/run/capture` beside the output. Replay it where more memory is available. Interrupted jobs can also leave temporary `.setup-arms-…` and `.compiled-…` directories.
