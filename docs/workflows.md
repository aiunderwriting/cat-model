# Workflows

Use the [runbook](../runbook.md) for commands you can run in sequence and the [file guide](setup-run-results.md) for inputs and outputs.

## The main pipeline

A study estimates annual losses for one lab's models and deployments across possible paths of public AI capability. Each path gets two sets of questions, one about public models and one about models that are not yet public.

```mermaid
flowchart LR
  B[Source bundle] --> P[Plan study]
  T[Lab and deployment] --> P
  P --> C[Collect and validate answers]
  B --> C
  C --> S[Import setup] --> R[Run simulation] --> X[Summarize, replay or export]
```

For [fixed ECI scores](../runbook.md#fixed-eci-anchors), build and collect one instrument. For [hand-authored inputs](setup-run-results.md#frozen-workflow), skip collection and build a setup directly.

## Command map

Run `catmodel COMMAND --help` for options. Put global flags before the command, as in `catmodel --workers 4 run --help`.

| Step | Command | Purpose |
| --- | --- | --- |
| [Evidence](../runbook.md#1-evidence-and-scope) | `package build-source-bundle` | Freeze the selected inputs and record provenance. |
| [Plan](../runbook.md#public-frontier-trajectory-studies) | `capability-forecast public-study` | Fit the forecast and write paired instruments per path. |
| | `capability-risk build-instrument` | Render one instrument for a fixed-anchor study or inspection. |
| [Collect](../runbook.md#3-collection-settings-and-validation) | `capability-risk collect` | Freeze prompts for a study or instrument. **Omit `--dry-run` only for paid calls.** |
| | `capability-risk validate` | Check stored responses against their prompts offline. |
| | `answers add` | Add earlier responses to an [answer table](../runbook.md#answer-table). |
| [Setup](../runbook.md#4-build-a-setup-and-run-it) | `setup import` | Compile a study (`--study`) or one fixed-anchor collection (`--run-directory`). |
| | `setup build` | Freeze authored inputs and an execution plan. |
| | `setup inspect` | Check a setup and review comparisons, controls and workload. |
| Simulate | `run` | Simulate the required cases and save the draws and initial results. |
| [Results](../runbook.md#5-derive-results-from-a-capture) | `results replay` | Recalculate from saved draws, optionally changing tail levels or weights. |
| | `results summary` | Write `summary.md` and `summary.csv`. |
| | `results export` | Package a run or replay for independent verification. |

## Setup features

| Support | Features |
| --- | --- |
| Main pipeline | [Poisson counts](../methodology.md#the-equation) with one member per incident and all gates equal to one. [Societal harm and lab loss](incident-accounting.md), including breakdowns by source status in public studies. |
| Supported outside the main pipeline | Fixed-anchor what-if studies. Authored setups can include cluster counts, member gates, exposure segments, capability response curves and [insurance terms](incident-accounting.md#financial-routing). |
| Exploratory comparisons | Negative-binomial counts with a fixed variance-to-mean ratio (`count_family`). Authored setups can also test shared gamma intensity or a Gaussian count copula against independent controls. These assumptions use provisional parameters and enter no reference case. |

## Scripts

Run these from the repository root with `uv run --frozen python scripts/NAME.py`.

| Task | Script |
| --- | --- |
| Try a study | [`offline_demo.py`](../README.md#try-a-study) uses synthetic answers. [`run_hypothetical_lab_study.py`](../runbook.md#running-the-hypothetical-lab-study) previews or runs the bundled study. |
| Check the questions | [`render_example_questions.py`](example-questions/README.md) regenerates examples. [`conditioning_pilot.py`](../runbook.md#conditioning-pilot) tests whether answers change with capability. |
| Check collection | `probe_output_ceilings.py` makes one paid call per selected model. `trace_collection.py` traces a synthetic run offline. `collection_timing.py` summarizes stored attempts. |
| Check assumptions | `backtest_public_frontier.py` scores forecast pace assumptions. [`respondent_calibration.py`](../runbook.md#respondent-spread-calibration) fits spread and bias on known counts. [`calibration_seeds/`](../data/calibration/respondent_spread/README.md) rebuilds the inputs. [`chain_decomposition_design.py`](chain-decomposition-experiment.md) sizes a proposed test of the event chain. |
| Maintain scenarios | [`validate_scenario_library.py`](adding-a-scenario.md) checks the library and regenerates derived files with `--fix`. [`threat_model.py`](threat-models.md) prints briefs, checks drafts and compares coverage. |
| Maintain the package | [`generate_results_schemas.py`](../ARCHITECTURE.md#adding-a-results-field) updates JSON schemas. [Testing](../TESTING.md) covers `check_dependency_pins.py`, `check_incident_wheel.py` and `check_sdist.py`. |
