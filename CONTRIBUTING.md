# Contributing

AIUC maintains this experimental research software. Open an issue before starting a substantial change. Report vulnerabilities [privately](SECURITY.md). Everyone follows the [code of conduct](CODE_OF_CONDUCT.md). Contact the maintainers at tom@aiuc.com.

## Set up

Use Python 3.13–3.15 and uv 0.9.17 or newer.

```sh
uv sync --frozen --group dev
uv run pre-commit install  # optional commit hooks
```

Check the installation with the [quickstart](README.md#quickstart) or [offline demo](README.md#try-a-study). Neither needs an API key. [Architecture](ARCHITECTURE.md#where-to-start) points to the code for common changes.

## Before you open a pull request

Run the [repository checks](TESTING.md#repository-checks). The required CI job is `ci-green`.

Tests run without provider calls and use the bundled profiles unless they supply their own. For development, use `--profile test`, `--profile dev` or a [custom profile](runbook.md#model-profiles). Use `--dry-run` to [preview collection](runbook.md#3-collection-settings-and-validation). The [output-ceiling probe](docs/workflows.md#scripts) makes one paid call per selected model.

## Conventions

- **Interfaces.** Update every caller when changing an interface. We don't maintain compatibility shims.
- **Dependencies.** Use exact `==` pins. Choose the latest stable version allowed by `exclude-newer` in [pyproject.toml](pyproject.toml). See [exceptions](scripts/check_dependency_pins.py) and note version changes in the commit message.
- **Logging.** Use `structlog.get_logger(__name__)` with structured keyword context. Ruff blocks `logging` (`TID251`).
- **Randomness.** Pass explicit seeds or `numpy.random.Generator` instances. Record seeds and simulation counts. Results can differ across platforms and dependency versions.
- **Assumptions.** [Record](assumptions.md) the rationale, evidence status and sensitivity range. Label placeholders.
- **Evidence.** Keep [source bundles](model-governance.md#authorities-and-ownership) independent of elicited answers.
- **Scenarios.** Follow the guides for [changing a split](methodology.md#adding-or-changing-a-split) and [adding or changing a scenario](docs/adding-a-scenario.md), including validation and regeneration.
- **Documentation.** Update the authoritative page in place to describe the current system. Put rationale, review findings and before-and-after comparisons in the pull request.

## Pull requests

Keep the change as small as possible while leaving the repository internally consistent. Write the title and description for someone new to the project.

## License

[Apache License 2.0](LICENSE), section 5, applies to contributions.
