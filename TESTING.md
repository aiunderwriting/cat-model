# Testing Policy

After [setting up the development environment](CONTRIBUTING.md#set-up), run the checks below before submitting a change. The required [CI job](#ci-jobs) is `ci-green`.

## Repository checks

```sh
uv run ruff check --fix
uv run ruff format
uv run lint-imports
uv run ty check
uv run pytest -n auto -q
```

If you change dependencies, run `uv lock` first and check the exact `==` pins with `uv run python scripts/check_dependency_pins.py`. The release job runs `uv lock --check` to catch stale lockfiles. Optional pre-commit hooks cover only part of the checks.

## Finding a test

[`tests/`](tests/) groups tests by behavior in `test_<name>.py`. A behavior can span several [packages](ARCHITECTURE.md#package-map). Search by module or function, then run a file or select tests by name.

```sh
git grep -l 'catmodel.simulation.tail_gate' -- tests
git grep -l 'analytic_linear_eals' -- tests
uv run pytest -q tests/test_tail_gate.py
uv run pytest -q -k golden_poisson
```

| If you're changing… | Start with |
| --- | --- |
| Scenarios or taxonomy | [Library validation](tests/test_scenario_yaml_validation.py), [hierarchy](tests/test_hierarchy_contract.py) |
| Evidence or forecasting | [Source bundles](tests/test_source_input_build.py), [frontier forecast](tests/test_public_frontier_epoch.py) |
| Questions or collection | [Question flow](tests/test_question_flow.py), [collection](tests/test_contextual_collection.py) |
| Setup or weighting | [Study import](tests/test_contextual_study_import.py), [excluded samples](tests/test_excluded_samples.py) |
| Simulation | [Count laws](tests/test_count_law_oracles.py), [tail precision](tests/test_tail_precision.py) |
| CLI or results | [Study command](tests/test_study_cli.py), [workflow](tests/test_workflow_cli.py), [results files](tests/test_results_file.py), [export](tests/test_study_export.py) |
| Documentation | [Links and anchors](tests/test_doc_links.py), [scenario counts](scripts/validate_scenario_library.py), [worked example](tests/test_methodology_worked_example.py) |

## What tests establish

Tests check implementation, data contracts and numerical behavior. The model's [empirical limitations](docs/limitations.md) still apply.

- Identify a plausible regression. Check observable behavior against an independent calculation or fixture. Avoid exact floating-point snapshots and tests of private details, wording, logs or third-party behavior. Check copy, layout or configuration only for explicit requirements.
- Check once that current inputs load. Exercise validation and provenance rules with invalid inputs. Preserve independent semantic checks and frozen reader fixtures.
- Use small end-to-end examples. Replace external services at the transport boundary so local parsing, validation and cryptography still run.
- Keep runs and evidence in temporary directories. Treat shared fixtures in [`tests/fixtures/`](tests/fixtures/) as read-only. Helpers and independent calculations live in [`test_support/`](test_support/).

## CI jobs

[CI](.github/workflows/ci.yml) runs on every pull request and push to `main`. `ci-green` passes only when all other jobs succeed.

| Job | Checks |
| --- | --- |
| `tests` | Python 3.13–3.15, four shards per version on pull requests. Pushes run the suite whole, with [coverage](#coverage) on 3.14. |
| `lint` | Ruff, formatting, import boundaries and dependency pins |
| `typecheck` | `ty` |
| `audit` | Dependency audit |
| `release-artifact` | Build and validate the [wheel](#installed-wheel-acceptance) and [source distribution](#source-distribution-check). Smoke-test the installed CLI on 3.13. |

To reproduce one shard and see the 25 slowest phases including fixture setup, run `uv run pytest -n auto --shard 2/4 --durations=25 -q`. Test IDs determine shard membership. Omit `--shard` to run the whole suite.

## Test markers

`stochastic` covers tests that use simulation, sampling, bootstrap or Monte Carlo diagnostics, even with a fixed seed. They run by default. To isolate them, run `uv run pytest -q -m stochastic --durations=30`. CI runs every test. Justify the cost of slow tests. There is no `slow` marker.

## Numerical tests

Test ordinary and extreme inputs. Check conservation, monotonicity, finiteness and reconciliation where they apply.

- Exercise quantiles, tails, caps, support boundaries, Poisson counts and negative-binomial counts with a fixed variance-to-mean ratio.
- Check trajectory integration, conditional independence, mixtures, loss allocation and policy terms.
- Check EAL, aggregate and occurrence probabilities, VaR, TVaR and convergence.
- Cover sensitivity direction, eligibility, unavailable alternatives, paired seeds and failures in evidence or setup validation.

Use `pytest.approx` or `numpy.testing.assert_allclose` with a justified tolerance. Derive expected values independently from closed-form moments, a separate recursion or an exact distribution. Include a small hand calculation.

For Monte Carlo tests, derive the tolerance from the estimator's standard error under the independent distribution, normally five standard errors. Avoid tuning to one seed. For an infinite-variance mean, use a one-sided bound from a truncated statistic with finite variance.

## Goldens and regression guards

| Fixture | Check |
| --- | --- |
| [LLM requests](tests/fixtures/llm/) | [Provider transports](tests/test_llm_litellm_provider.py) |
| [Example questions](docs/example-questions/README.md) | [Rendered prompts](tests/test_example_questions.py) and [answer schema](tests/test_contextual_risk.py) |
| [Golden Poisson](config/setups/golden-poisson/README.md) | [Hand-derived values through simulation, replay and export](tests/test_golden_poisson.py) |
| [Results schemas](contracts/results/) | [Generated schemas match the contracts](tests/test_results_schema.py). See [regeneration](ARCHITECTURE.md#adding-a-results-field). |
| [Offline demo](scripts/offline_demo.py) | [One study from planning to summary with synthetic answers](tests/test_offline_demo.py) |

Refresh a fixture only for a reviewed, intentional behavior change. Explain the rationale, regeneration steps and effect on downstream conclusions in the pull request.

Build fresh test bundles with real checksums using [synthetic evidence](test_support/capability_sources.py). Never restamp historical evidence or use it as a compatibility fixture.

## Installed-wheel acceptance

`uv run --frozen python scripts/check_incident_wheel.py --output ../wheel-check` builds and installs a wheel with hash-locked dependencies in a separate environment. Use a new output directory. Pass `--wheel path/to/package.whl` to reuse a build.

The check runs outside the checkout with sockets blocked and provider keys omitted. It checks packaged resources, a conditional query and replay, and the golden Poisson example against its hand calculation. A temporary copy of that example adds a law override with incomplete payment information. The check verifies that both arms survive replay and that only the alternative lacks a payout estimate. A separate insurance example checks defense costs outside the policy limit.

## Source-distribution check

```sh
out=$(mktemp -d)
uv build --sdist --out-dir "$out"
uv run python scripts/check_sdist.py "$out"/*.tar.gz
```

The archive must include the tracked tree except files marked `export-ignore` in [`.gitattributes`](.gitattributes). The check rejects missing or extra files and broken relative Markdown links in the archive.

## Coverage

Use coverage to find untested numerical branches, schema checks and failure paths. There is no percentage threshold. To reproduce the Python 3.14 report from `main`, run

```sh
uv run pytest -n auto --cov=catmodel --cov-branch --cov-report=term-missing --cov-report=json:coverage.json -q
```

When removing or replacing tests, review newly uncovered behavior. Where practical, introduce a temporary fault to confirm the new assertion catches it. Keep findings and before-and-after measurements in the pull request.
