# cat-model

An experimental catastrophe model for AI risk, built by [AIUC](https://aiuc.com), the Artificial Intelligence Underwriting Company.

Insurers use catastrophe models to estimate how much rare, severe events could cost in a year, and how likely each amount is. This model does the same for incidents involving a frontier AI lab's models: misuse that a model materially helps with, failures of the models, and conduct of the lab itself. A panel of large language models (LLMs) judges how often incidents happen and what they cost. A simulation turns those judgments into a range of possible losses for one year, with the probability of each.

A study of a lab reports two views of the same simulated incidents:

**Societal harm** (`welfare`): the monetary loss to everyone an incident affects, with each loss counted once. It includes resource costs, the value placed on injuries, and appropriated assets.

**Lab loss** (`lab_loss::<lab_id>`): what the named lab pays or loses, including direct costs, fines, compensation to others and lost business.

The two views overlap, since harm the lab compensates counts in both, so they are reported side by side and not added together. A setup can also request other views. The [quickstart](#quickstart) example names no lab and reports a gross loss and an insured payment, which you can check by hand.

Every result is labeled with the kind of evidence behind it, such as stipulated inputs, synthetic answers from a test respondent, or LLM-elicited judgments. The label appears at the top of each summary and on every table.

The software is experimental, and interfaces may change without notice. The included study covers a hypothetical frontier lab defined by stipulated inputs. The judgments behind every number come from LLMs and in general cannot be backtested. See [limitations](docs/limitations.md) for how to read the outputs.

## What a result measures

A result covers less than the full catastrophic risk of frontier AI. It is the monetary loss from the incidents a study selects, for one lab over one study year.

| | A result counts | It is not |
| --- | --- | --- |
| Incidents | The scenarios a study selects, for the models of one named or hypothetical lab. An incident counts when the gross loss is at least USD 100,000. | A total for every lab or for all AI. A population without an estimate is reported as unquantified, not as zero. |
| Attribution | The whole loss of each counted incident. An attack that used a model without material assistance is not counted. | The loss that AI added. Nothing that would have happened without the model is subtracted. |
| Time | The eventual loss of each incident, in the year the incident begins. | The cash paid or lost in a calendar year. |
| Societal harm | Money: resource costs, injury and death valued as compensation, and appropriated assets. | A complete measure of welfare. No value per fatality is stipulated, so respondents value injury inside each loss judgment. Non-monetary harm, diffuse economic effects and the benefits of AI are outside it, and no scenario values extinction or irreversible political change. |
| Lab loss | Direct costs to the lab, fines, compensation paid to others and lost business, before recoveries. | An insured loss. Payments under a policy need authored terms. |

For more detail, see [limitation 7](docs/limitations.md#7-the-model-quantifies-selected-populations-only), [incident accounting](docs/incident-accounting.md) and [taxonomy coverage](docs/taxonomy-coverage.md).

## How it works

**Scenarios define what counts.** Each scenario is one leaf of a [loss taxonomy](docs/taxonomy.md). A scenario defines one incident, how the loss is measured, and a short event chain that gives a second estimate of frequency.

**LLMs give quantile judgments.** For each scenario, a panel of LLMs gives quantiles for the expected number of incidents a year, the loss from one incident, and the loss to the lab ([example questions](docs/example-questions/README.md)). Each model sees the question, dated evidence excerpts and, for most scenarios, a [threat model](docs/threat-models.md) researched in advance.

**Answers depend on AI capability.** Capability is measured on the [Epoch Capabilities Index](https://epoch.ai/eci) from Epoch AI. A study asks each question along several paths from a forecast of frontier capability, then weights the answers by that forecast ([capability inputs](docs/capability-frontiers.md)).

**Written assumptions fill the gaps.** The shape and cap of the loss tail, the distribution of incident counts and the loss accounting come from the scenario definitions and the [assumption register](assumptions.md).

**A simulation produces the distribution.** Incidents arrive as a Poisson process, each with a random loss. The model combines respondents, their stated uncertainty and the capability paths, then reports the expected annual loss (EAL) and the annual loss distribution for each view.

[Methodology](methodology.md#model-on-one-page) has the equation and a worked example.

## Quickstart

You need Linux or macOS, Python 3.13, 3.14 or 3.15, and [uv](https://docs.astral.sh/uv/) 0.9.17 or newer. Windows is not supported.

```sh
git clone https://github.com/aiunderwriting/cat-model.git
cd cat-model
uv sync --frozen
```

**Check the engine on a small example.** The [golden Poisson example](config/setups/golden-poisson/README.md) is the smallest study you can check by hand. The inputs are stipulated, so it tests the software and says nothing about risk.

```sh
uv run --frozen catmodel setup build \
    --spec config/setups/golden-poisson/setup.json \
    --plan config/setups/golden-poisson/plan.json \
    --evidence config/setups/golden-poisson/evidence \
    --setup-id golden-poisson --output /tmp/golden-setup
uv run --frozen catmodel run --setup /tmp/golden-setup --output /tmp/golden-run
uv run --frozen catmodel results summary \
    --results /tmp/golden-run/results.json --output /tmp/golden-summary
```

`/tmp/golden-summary/summary.md` reports an expected annual loss of USD 14: 0.5 incidents a year at USD 28 each on average. You can also [read the example output](tests/fixtures/summary/golden-poisson-summary.md) without running anything. In it:

- **It opens with "Evidence basis: stipulated inputs."** The numbers test the software.
- **The headline shows `gross` and `financial`:** gross loss and insured payment.
- **17 tail statistics read `withheld`.** The simulation cannot support them, as [the derivation](config/setups/golden-poisson/README.md#tolerances-and-statuses) explains.
- **`results.json` has status `partial`.** No sensitivity analyses ran ("0 complete, 0 partial and 18 not run"). The run did not fail.

**Run the full pipeline offline.** `scripts/offline_demo.py` takes one scenario from frozen questions to a results summary in about a minute, with no network or API key. A fake respondent supplies the answers, so the output shows what each step reads and writes and says nothing about risk. Run it from a clean checkout, and write to a new directory outside the checkout:

```sh
uv run --frozen python scripts/offline_demo.py /tmp/offline-demo
```

**Run a study with real models.** Set provider API keys as environment variables or in a `.env` file ([`.env.example`](.env.example) lists the names). The respondent models come from a [model profile](runbook.md#model-profiles). The [runbook](runbook.md#public-frontier-trajectory-studies) covers planning, a dry run and collection. Start with [a small study](runbook.md#a-small-study).

## Scenario library

The loss taxonomy is a tree that sorts losses by how they arise: what started the incident, what the AI did, and what process caused the loss. Each scenario is one leaf. An incident is counted once, with all of the losses, under the process that caused most of them.

The catalog has <!-- scenario-count:cells -->32<!-- /scenario-count --> scenarios, one for each estimated leaf of the [hierarchy contract](contracts/scenarios/hierarchy-contract.yaml): <!-- scenario-count:origin.deliberate_misuse -->15<!-- /scenario-count --> under deliberate misuse, <!-- scenario-count:origin.ai_failure -->11<!-- /scenario-count --> under AI failure and <!-- scenario-count:origin.provider_conduct -->6<!-- /scenario-count --> under provider conduct. Each scenario belongs to one of <!-- scenario-count:risk_domains -->8<!-- /scenario-count --> risk domains, such as cyber, CBRN weapons and loss of control, and results also give expected annual loss by domain. Another <!-- scenario-count:leaves.unestimated -->4<!-- /scenario-count --> leaves are not estimated, and <!-- scenario-count:leaves.unsupported -->1<!-- /scenario-count --> is not supported.

The [taxonomy guide](docs/taxonomy.md) and the [catalog](scenarios/scenario_catalog.json) list every scenario. [Taxonomy coverage](docs/taxonomy-coverage.md) lists the harms the model does not quantify. For an interactive view, open `docs/taxonomy-explorer.html` in a browser from a local clone.

## Documentation

- [Methodology](methodology.md): the model on one page, then the full calculation.
- [Limitations](docs/limitations.md): what to keep in mind when reading any output.
- [Assumption register](assumptions.md): every assumption, its evidence status and the sensitivity that challenges it.
- [Runbook](runbook.md): commands for evidence, collection and runs.
- [Workflow map](docs/workflows.md): every command and supported feature.
- [Setup, run and results](docs/setup-run-results.md) and [reading results](docs/research-results.md): the files a run writes and how to read them.
- [Taxonomy](docs/taxonomy.md), [threat models](docs/threat-models.md), [capability inputs](docs/capability-frontiers.md) and [incident accounting](docs/incident-accounting.md).
- [Architecture](ARCHITECTURE.md): how the code maps to the equation.
- [Glossary](docs/glossary.md): definitions of terms.
- [Intended purpose](model-intended-purpose.md), [governance](model-governance.md), [contributing](CONTRIBUTING.md), [testing](TESTING.md) and [security](SECURITY.md).

## About AIUC

[AIUC](https://aiuc.com) underwrites AI risk. The current product is [AIUC-1](https://github.com/aiunderwriting/AIUC-1-Changelog) certification for AI agents, and the long-term aim is to [underwrite superintelligence](https://underwriting-superintelligence.com). Send questions about the model to tom@aiuc.com.

## Citing

Citation metadata is in [CITATION.cff](CITATION.cff). When you report a result, also give the code revision recorded in the setup for that result.

## License

Code, data and documentation from AIUC in this repository are licensed under the [Apache License, Version 2.0](LICENSE). [NOTICE](NOTICE) has the copyright notice and the attributions required by the committed third-party data. Third-party data and documents keep their own licenses and attribution requirements, recorded in the provenance file for each source. For example, the Epoch AI data in [`data/capability/`](data/capability/README.md) is licensed under CC BY 4.0.
