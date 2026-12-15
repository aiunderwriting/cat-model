# cat-model

An experimental catastrophe model for AI risk from [AIUC](https://aiuc.com), the Artificial Intelligence Underwriting Company.

How much could incidents involving one frontier AI lab's models cost in a year? For the scenarios you select, `cat-model` estimates **expected annual loss (EAL)** and the probability that losses exceed a given amount.

A panel of large language models (LLMs) estimates incident frequency and severity. Most scenarios lack the data needed to check those judgments against actual losses. Read the [limitations](docs/limitations.md) before using a result.

[Run the quickstart](#quickstart) · [Read an example report](tests/fixtures/summary/golden-poisson-summary.md) · [See the calculation](methodology.md#model-on-one-page)

## What a result measures

A lab study reports two views of the same incidents.

| View | What it counts |
| --- | --- |
| Societal harm (`welfare`) | Resource costs, the monetary value of injuries and deaths, and stolen or extorted assets across all affected parties. Ordinary transfers such as fines cancel out. |
| Lab loss (`lab_loss::<lab_id>`) | The lab's direct costs, fines, compensation paid to others and lost business, before recoveries. |

**Don't add the two views.** A [compensation payment](docs/incident-accounting.md) counts toward lab loss. The victim's underlying loss counts toward societal harm. [Insurance payments](docs/incident-accounting.md#financial-routing) require separate policy terms.

The [scenario library](#scenario-library) counts incidents with at least USD 100,000 in gross loss across all parties. It assigns the full eventual loss to the year the incident began, even if the lab pays years later. For misuse that depends on a model's [material assistance](methodology.md#loss-taxonomy), the estimate includes the whole incident. It doesn't isolate the extra loss caused by AI.

Unstudied populations remain [unquantified](docs/taxonomy-coverage.md#research-scope-and-unquantified-harm). The model places no value on nonmonetary harm, diffuse economic effects, AI's benefits or extinction.

## Quickstart

### Check a result by hand

The [golden Poisson example](config/setups/golden-poisson/README.md) simulates 20,000 years with stipulated inputs and needs no API key. **Gross expected annual loss is USD 14** (0.5 incidents per year × USD 28 per incident).

At levels 0.95 and 0.98, the [replay's tail table](tests/fixtures/summary/golden-poisson-summary.md#tail-value-at-risk-illustrative) shows gross value at risk (VaR) of **USD 100 and USD 110**. The insured payment (`financial`) has VaR of **USD 50** at both levels.

Use Linux or macOS, Python 3.13–3.15 and [uv](https://docs.astral.sh/uv/) 0.9.17 or newer. Interfaces may change without notice.

```sh
git clone https://github.com/aiunderwriting/cat-model.git
cd cat-model
uv sync --frozen
out=$(mktemp -d)
uv run --frozen catmodel setup build \
  --spec config/setups/golden-poisson/setup.json \
  --plan config/setups/golden-poisson/plan.json \
  --evidence config/setups/golden-poisson/evidence \
  --setup-id golden-poisson --output "$out/setup"
uv run --frozen catmodel run --setup "$out/setup" --output "$out/run"
uv run --frozen catmodel results replay --setup "$out/setup" \
  --capture "$out/run/capture" --level 0.95 --level 0.98 --output "$out/replay"
uv run --frozen catmodel results summary \
  --results "$out/replay/results.json" --output "$out/summary"
```

Open `$out/summary/summary.md`. Replay reuses the simulated years and adds 16 statistics at the two levels above, all available. The original run withholds 17 of its 60 statistics because [some default tail levels have too few supporting years or too much variation across batches](config/setups/golden-poisson/README.md#tolerances-and-statuses).

### Try a study

Run one scenario offline from questions to report with a synthetic respondent. Start from a clean checkout. The script prints the output paths. Both quickstart examples test the software and say nothing about real-world risk.

```sh
uv run --frozen python scripts/offline_demo.py
```

To preview a study with LLMs, give `catmodel study` a study directory and a new output directory outside the checkout. This example freezes 160 initial requests without calling a provider.

```sh
uv run --frozen catmodel study config/studies/hypothetical-frontier-lab ../small-study \
  --profile dev --nodes 3 --scenario output_reliance_software --dry-run
```

See [A small study](runbook.md#a-small-study) to inspect the prompts, supply your own inputs or continue through export with **paid collection**.

## How it works

1. **Define the incidents.** Each scenario specifies what counts as one incident, which losses belong to it and a chain of events that can lead to it.
2. **Ask the panel.** Respondents see [dated evidence and questions](docs/example-questions/README.md), usually with a [threat model](docs/threat-models.md). They estimate annual counts both directly and through the event chain, and give loss quantiles for each scenario.
3. **Account for changing capability.** The study repeats the questions along forecast paths of the [Epoch Capabilities Index](docs/capability-frontiers.md) and weights the answers by the forecast.
4. **Calculate losses.** The model combines the answers with [assumptions](assumptions.md) about rare losses, including tail shapes and caps. It computes EAL from the resulting distributions where possible and simulates years of Poisson incident counts and individual losses to estimate annual quantiles.

## Scenario library

The [catalog](scenarios/scenario_catalog.json) covers <!-- scenario-count:cells -->32<!-- /scenario-count --> scenarios across <!-- scenario-count:risk_domains -->8<!-- /scenario-count --> [risk domains](docs/taxonomy.md#reading-the-taxonomy-by-risk-domain).

| What started the incident | Scenarios |
| --- | ---: |
| Deliberate misuse | <!-- scenario-count:origin.deliberate_misuse -->15<!-- /scenario-count --> |
| AI failure | <!-- scenario-count:origin.ai_failure -->11<!-- /scenario-count --> |
| Provider conduct | <!-- scenario-count:origin.provider_conduct -->6<!-- /scenario-count --> |

Each scenario covers one leaf of the [loss taxonomy](docs/taxonomy.md). The process that caused the largest share of the loss determines where the whole incident counts. Of the remaining leaves, <!-- scenario-count:leaves.unestimated -->4<!-- /scenario-count --> lack estimates and <!-- scenario-count:leaves.unsupported -->1<!-- /scenario-count --> is unsupported. Open [the explorer](docs/taxonomy-explorer.html) locally to browse the tree.

## Documentation

| Task | Guides |
| --- | --- |
| Understand the model | [Methodology](methodology.md) · [Assumption register](assumptions.md) · [Incident accounting](docs/incident-accounting.md) · [Glossary](docs/glossary.md) |
| Run a study | [Runbook](runbook.md) · [Command map](docs/workflows.md) · [Setup and results files](docs/setup-run-results.md) |
| Interpret a result | [Reading results](docs/research-results.md) · [Limitations](docs/limitations.md) · [Intended purpose](model-intended-purpose.md) |
| Contribute | [Architecture](ARCHITECTURE.md) · [Add a scenario](docs/adding-a-scenario.md) · [Contributing](CONTRIBUTING.md) · [Testing](TESTING.md) · [Governance](model-governance.md) · [Security](SECURITY.md) |

## About AIUC

[AIUC](https://aiuc.com) underwrites AI risk. The current product is [AIUC-1](https://github.com/aiunderwriting/AIUC-1-Changelog) certification for AI agents, and the long-term aim is to [underwrite superintelligence](https://underwriting-superintelligence.com). Send questions about the model to tom@aiuc.com.

## Citing

Use [CITATION.cff](CITATION.cff) and include the code revision recorded in the setup for any result you report.

## License

AIUC's code, data and documentation use the [Apache License, Version 2.0](LICENSE). See [NOTICE](NOTICE) for copyright and attribution. Third-party material retains its own terms, recorded in each source's provenance file. The [Epoch AI data](data/capability/README.md) uses CC BY 4.0.
