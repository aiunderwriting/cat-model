"""Run a public-frontier study through the stage commands.

Each step that resume can skip records what its output was built from in a
request record beside it. Collections keep their own plans and frozen calls.
"""

from __future__ import annotations

import csv
import json
import os
import shlex
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import click
from click.core import ParameterSource
from yaml import YAMLError

from catmodel.cli._answers import ANSWERS, ANSWERS_HELP
from catmodel.cli._helpers import DIRECTORY, FILE, global_options
from catmodel.evidence.source_bundle import (
    MANIFEST_PATH,
    capture_source_bundle_snapshot,
    normalize_source_bundle_path,
)
from catmodel.hashing import sha256_file
from catmodel.path_safety import contained_local_path
from catmodel.resources import data_path, source_checkout_root
from catmodel.setup.sensitivity_catalog import (
    EXPOSURE_SCALE_VARIANTS,
    SAFEGUARD_LEVELS,
    SENSITIVITY_FAMILIES,
)

if TYPE_CHECKING:
    from catmodel.config import ModelProfile


@dataclass(frozen=True)
class Variant:
    """One variant study: its directory and the public-study ``--variant``
    that plans it."""

    directory: str
    value: str


VARIANTS = (
    *(Variant(f"exposure-{value}", value) for value in EXPOSURE_SCALE_VARIANTS),
    *(Variant(f"safeguard-{value}", value) for value in SAFEGUARD_LEVELS),
)
"""The variants ``--variant`` can name, the ones public-study plans, in the
order they are planned, collected and imported; none is collected unless it
is named."""


@dataclass(frozen=True)
class Step:
    """A command; with ``output``, ``--resume`` skips it when that output
    exists, ``check`` accepts it and the request record beside it equals the
    step's request.

    The request is ``arguments``, the options and committed input digests
    known before any step runs, with the SHA-256 of each file ``upstream``
    names: the files earlier steps wrote that this one reads."""

    command: list[str]
    output: Path | None = None
    check: Callable[[Path], object] | None = None
    arguments: Mapping[str, object] = field(default_factory=dict)
    upstream: Callable[[], Mapping[str, Path]] = dict
    frozen: Callable[[], bool] | None = None


def authored_source_files(study: Path) -> dict[str, Path]:
    """Stage just the recipe and its named inputs, preserving relative paths."""
    from catmodel.evidence.source_inputs import SourceInputRecipe
    from catmodel.yaml_io import safe_load

    source = study / "authored-source"
    files = {"recipe.yaml": source / "recipe.yaml"}
    recipe = SourceInputRecipe.model_validate(
        safe_load(files["recipe.yaml"].read_bytes())
    )
    defaults = {
        "epoch_eci_scores.csv": "capability/epoch_eci_scores.csv",
        "epoch_eci_scores.provenance.yaml": "capability/epoch_eci_scores.provenance.yaml",
        "elicitation_source_cards.yaml": "elicitation_source_cards.yaml",
        "threat_models.yaml": "threat_models.yaml",
    }
    for relative in (
        *recipe.files.values(),
        *(item.metadata_file for item in recipe.sources),
    ):
        name = normalize_source_bundle_path(relative)
        local = contained_local_path(source, name, artifact_label="source input")
        files[name] = (
            data_path(defaults[name])
            if name in defaults and not local.exists()
            else local
        )
    return files


def stage_authored_source(files: Mapping[str, Path], directory: Path) -> Path:
    """Copy the recipe and its source bytes into one directory."""
    for name, source in files.items():
        target = directory / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    return directory / "recipe.yaml"


def _cli_command(*arguments: str | Path) -> list[str]:
    return [
        sys.executable,
        "-m",
        "catmodel.cli",
        "--workers",
        str(global_options().workers),
        *(str(argument) for argument in arguments),
    ]


def _check_study(path: Path) -> None:
    from catmodel.setup.public_study import public_study_collections

    public_study_collections(path / "public-study.json")


def _check_model_run(path: Path) -> None:
    """``path`` is a run directory holding a capture and current results
    with their diagnostics file. The capture's draws are read from temporary
    files beside the run rather than held in memory."""
    from catmodel.results.execution import load_run_capture
    from catmodel.results.results_file import load_results

    load_run_capture(path / "capture", path.parent)
    load_results(path / "results.json", diagnostics=True)


def _check_summary(path: Path) -> None:
    from catmodel.results.results_summary import CSV_FIELDS

    if not (path / "summary.md").is_file():
        raise ValueError(f"{path} has no summary.md")
    with (path / "summary.csv").open(encoding="utf-8", newline="") as handle:
        if tuple(next(csv.reader(handle), ())) != CSV_FIELDS:
            raise ValueError(f"{path / 'summary.csv'} has another header")


def _sha256(path: Path) -> str | None:
    """The SHA-256 of the file at ``path``, or None where there is no file."""
    return sha256_file(path) if path.is_file() else None


def _record_path(output: Path) -> Path:
    """The request record of the step that writes ``output``, beside it."""
    return output.with_name(output.name + ".request.json")


def _read_record(path: Path) -> dict[str, object] | None:
    try:
        record = json.loads(path.read_bytes())
    except (OSError, ValueError):
        return None
    return record if isinstance(record, dict) else None


def _recorded_request(output: Path) -> dict[str, object] | None:
    """The request ``output`` was built from, or None without a readable
    record of it."""
    record = _read_record(_record_path(output))
    if output.name == "setup" and record is not None and "setup_id" not in record:
        # The old script recorded the ID only in the setup itself.
        from catmodel.setup.store import MANIFEST

        manifest = _read_record(output / MANIFEST)
        if manifest is not None:
            record["setup_id"] = manifest.get("setup_id")
    return record


def _request(step: Step) -> dict[str, object]:
    return {
        **step.arguments,
        **{name: _sha256(path) for name, path in step.upstream().items()},
    }


def _record_request(output: Path, request: Mapping[str, object]) -> None:
    record = _record_path(output)
    partial = record.with_name(record.name + ".partial")
    partial.write_text(
        json.dumps(request, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    partial.replace(record)


def _other_request(
    output: Path, recorded: Mapping[str, object], request: Mapping[str, object]
) -> str | None:
    """Why ``output``, built from ``recorded``, is not the output of
    ``request``; None where the two agree."""
    differences = [
        f"{name} was {json.dumps(recorded.get(name))} and is now "
        f"{json.dumps(request.get(name))}"
        for name in sorted({*recorded, *request})
        if recorded.get(name) != request.get(name)
    ]
    if not differences:
        return None
    return (
        f"Error: {output} was built from another request: "
        f"{'; '.join(differences)}. --resume continues only the request that "
        "built it; rerun in a new output directory."
    )


def _changed_arguments(steps: list[Step]) -> str | None:
    """Why the recorded output of one of ``steps`` was built with other
    arguments than the step's, compared before any step runs; None where none
    was."""
    for step in steps:
        if step.output is None or not step.output.exists():
            continue
        recorded = _recorded_request(step.output)
        if recorded is None:
            continue
        refusal = _other_request(
            step.output,
            {name: recorded.get(name) for name in step.arguments},
            step.arguments,
        )
        if refusal is not None:
            return refusal
    return None


def _run_all(
    steps: list[Step], *, resume: bool, env: dict[str, str] | None = None
) -> int:
    for step in steps:
        output = step.output
        if resume and step.frozen is not None and step.frozen():
            print(f"= complete, skipped: {shlex.join(step.command)}", flush=True)
            continue
        if output is not None:
            try:
                request = _request(step)
            except (ValueError, OSError) as exc:
                print(
                    f"Error: cannot read the inputs of {output}: {exc}",
                    file=sys.stderr,
                )
                return 2
            if resume and (output.exists() or output.is_symlink()):
                assert step.check is not None
                try:
                    step.check(output)
                except (ValueError, OSError) as exc:
                    print(
                        f"Error: {output} exists but does not validate ({exc}); "
                        "move it aside and rerun with --resume to rebuild it.",
                        file=sys.stderr,
                    )
                    return 2
                recorded = _recorded_request(output)
                refusal = (
                    f"Error: {output} exists without a readable request record "
                    f"({_record_path(output)}), so --resume cannot tell what it "
                    "was built from; rerun in a new output directory."
                    if recorded is None
                    else _other_request(output, recorded, request)
                )
                if refusal is not None:
                    print(refusal, file=sys.stderr)
                    return 2
                print(f"= complete, skipped: {shlex.join(step.command)}", flush=True)
                continue
            try:
                _record_request(output, request)
            except OSError as exc:
                print(
                    f"Error: cannot write the request record of {output}: {exc}",
                    file=sys.stderr,
                )
                return 2
        print("+ " + shlex.join(step.command), flush=True)
        result = subprocess.run(step.command, check=False, env=env)
        if result.returncode:
            print(
                f"Command failed with exit code {result.returncode}: "
                f"{shlex.join(step.command)}. Rerun the same command with --resume "
                "to continue; see runbook.md section 3 for collection resumption "
                "and provider-failure handling.",
                file=sys.stderr,
            )
            return result.returncode
    return 0


def _study(
    bundle: Path,
    variant: Variant | None,
    nodes: int,
    directory: Path,
    study: Path,
    scenarios: list[str],
    profile: str,
    profiles_sha256: str | None,
) -> Step:
    """Plan the headline study or one variant on its embedded rule."""
    forecast = study / "forecast.json"
    if not forecast.exists():
        forecast = data_path("capability", "public-frontier-forecast-template.json")
    context = FILE(study / "context.json")
    assumptions = FILE(study / "public-assembly-assumptions.json")
    return Step(
        _cli_command(
            "--profile",
            profile,
            "capability-forecast",
            "public-study",
            "--source-bundle",
            bundle,
            "--forecast",
            forecast,
            "--context",
            context,
            *(
                argument
                for scenario in scenarios
                for argument in ("--scenario", scenario)
            ),
            *(() if variant is None else ("--variant", variant.value)),
            "--assumptions",
            assumptions,
            "--nodes",
            str(nodes),
            "--output",
            directory,
        ),
        directory,
        _check_study,
        {
            "nodes": nodes,
            "variant": None if variant is None else variant.value,
            "profile": profile,
            "profiles_file_sha256": profiles_sha256,
            "forecast_sha256": sha256_file(FILE(forecast)),
            "context_sha256": sha256_file(context),
            "assumptions_sha256": sha256_file(assumptions),
            # The complete catalog, the default, records no selection.
            **({} if scenarios == ["all"] else {"scenarios": scenarios}),
        },
        lambda: {"source_bundle_manifest_sha256": bundle / MANIFEST_PATH},
    )


def _prompts_frozen(
    study_path: Path, profile: str, model_profile: ModelProfile
) -> bool:
    """Skip only if collect would freeze exactly these plans and requests."""
    from catmodel.artifacts import frozen_json
    from catmodel.collection.contextual_collection import collection_plan_files
    from catmodel.contracts.contextual_risk import ContextualRiskInstrument
    from catmodel.json_io import strict_json_loads
    from catmodel.setup.public_study import public_study_collections

    try:
        for path, capture in public_study_collections(study_path):
            instrument = ContextualRiskInstrument.from_saved(
                strict_json_loads(path.read_bytes())
            )
            _, files = collection_plan_files(instrument, profile, model_profile)
            for name, payload in files.items():
                if (capture / name).read_bytes() != frozen_json(payload):
                    return False
    except (OSError, ValueError):
        # Let collect resume or diagnose an invalid capture.
        return False
    return True


def _collect(
    study_path: Path,
    bundle: Path,
    profile: str,
    model_profile: ModelProfile,
    dry_run: bool,
    answers: Path | None,
) -> Step:
    command = _cli_command(
        "--profile",
        profile,
        "capability-risk",
        "collect",
        "--study",
        study_path,
        "--source-bundle",
        bundle,
    )
    if dry_run:
        command.append("--dry-run")
    if answers is not None:
        # Even a complete dry run needs collect's current answer-table coverage.
        command.extend(["--answers", str(answers)])
    elif dry_run:
        return Step(
            command, frozen=lambda: _prompts_frozen(study_path, profile, model_profile)
        )
    return Step(command)


@click.command("study")
@click.argument("study", type=DIRECTORY)
@click.argument("output", type=click.Path(file_okay=False, path_type=Path))
@click.option(
    "--profile",
    default="example",
    show_default=True,
    help="Respondent profile. Overrides a global --profile.",
)
@click.option(
    "--profiles",
    type=FILE,
    help="Profiles file for every step. Defaults to $CATMODEL_PROFILES or the packaged profiles.",
)
@click.option(
    "--scenario",
    "scenario_ids",
    multiple=True,
    metavar="ID",
    help="Scenario to ask about in every study (repeatable). Defaults to the complete catalog.",
)
@click.option(
    "--nodes",
    type=int,
    default=15,
    show_default=True,
    help="Interior trajectory nodes, an odd number from 3. With variants use 7, 11, 15, ...",
)
@click.option(
    "--source-bundle",
    type=lambda value: DIRECTORY(Path(value).expanduser()),
    metavar="DIRECTORY",
    help="Use an existing source bundle instead of building one.",
)
@click.option(
    "--variant",
    "variant_names",
    multiple=True,
    type=click.Choice([variant.value for variant in VARIANTS]),
    help="Include this variant study on the embedded rule (repeatable).",
)
@click.option(
    "--comparison-family",
    "comparison_families",
    multiple=True,
    metavar="FAMILY",
    type=click.Choice(["all", *(family.family_id for family in SENSITIVITY_FAMILIES)]),
    help="Replace the setup import defaults (repeatable). Use all alone for every family.",
)
@click.option("--answers", type=ANSWERS, help=ANSWERS_HELP)
@click.option(
    "--dry-run",
    is_flag=True,
    help="Freeze the initial prompts without calling a provider.",
)
@click.option(
    "--live",
    is_flag=True,
    help="Make paid provider calls, validate, import, simulate, summarize and export.",
)
@click.option(
    "--resume",
    is_flag=True,
    help="Continue the same request in OUTPUT. A dry run can continue with --live.",
)
@click.pass_context
def study_command(
    ctx: click.Context,
    study: Path,
    output: Path,
    profile: str,
    profiles: Path | None,
    scenario_ids: tuple[str, ...],
    nodes: int,
    source_bundle: Path | None,
    variant_names: tuple[str, ...],
    comparison_families: tuple[str, ...],
    answers: Path | None,
    dry_run: bool,
    live: bool,
    resume: bool,
) -> None:
    """Run a public-frontier study from STUDY into a new directory OUTPUT.

    STUDY holds context.json and public-assembly-assumptions.json. Without
    --source-bundle, build the bundle from STUDY/authored-source in a clean
    checkout. Write OUTPUT outside the checkout.

    Choose exactly one of --dry-run and --live. A live run of the complete
    catalog can make tens of thousands of billed calls.
    """
    from catmodel.config import EXAMPLE_PROFILES, PROFILES_ENV, load_model_profile
    from catmodel.forecast.public_frontier_quadrature import require_trajectory_nodes
    from catmodel.results.execution import CAPTURE_MANIFEST
    from catmodel.results.results_export import load_results_export
    from catmodel.results.results_file import diagnostics_path
    from catmodel.setup.public_study import public_study_collections
    from catmodel.setup.store import MANIFEST as SETUP_MANIFEST
    from catmodel.setup.store import load_setup

    if dry_run == live:
        raise click.UsageError(
            "Pass exactly one of --dry-run to freeze prompts without calling a "
            "provider or --live to collect answers with paid provider calls."
        )
    if (
        ctx.get_parameter_source("profile") is ParameterSource.DEFAULT
        and ctx.parent is not None
        and ctx.parent.get_parameter_source("profile") is ParameterSource.COMMANDLINE
    ):
        profile = global_options().profile
    try:
        require_trajectory_nodes(nodes)
    except ValueError as exc:
        raise click.BadParameter(str(exc), param_hint="--nodes") from exc
    if variant_names and (nodes < 7 or nodes % 4 != 3):
        raise click.UsageError(
            "--variant needs a headline of 7, 11, 15, ... interior nodes, so that "
            "its embedded rule has an odd number of at least 3 nodes."
        )
    families = sorted(set(comparison_families))
    if "all" in families and len(families) > 1:
        raise click.UsageError(
            "--comparison-family all selects every family; use it alone"
        )

    requested_output = output.expanduser()
    output = requested_output.resolve()
    checkout = source_checkout_root()
    if checkout is not None and output.is_relative_to(checkout.resolve()):
        raise click.UsageError(
            f"Output directory is inside the source checkout: {output}. "
            "The bundle build requires a clean committed checkout and setup import "
            "and the run record the checkout's state, so write outside the checkout."
        )
    if not resume and (requested_output.exists() or requested_output.is_symlink()):
        raise click.UsageError(
            f"Output path already exists: {output}. Pass --resume to "
            "continue an earlier run in it."
        )

    try:
        model_profile = load_model_profile(profile=profile, path=profiles)
    except ValueError as exc:
        raise click.UsageError(str(exc)) from exc
    profiles_sha256 = (
        _sha256(data_path(EXAMPLE_PROFILES))
        if model_profile.profiles_file is None
        else model_profile.profiles_file.sha256
    )

    bundle = source_bundle.resolve() if source_bundle else output / "source-bundle"
    through_collection: list[Step] = []
    files: dict[str, Path] = {}

    if source_bundle is None:
        recipe = output / "authored-source" / "recipe.yaml"
        try:
            files = authored_source_files(study)
            digests = {name: sha256_file(source) for name, source in files.items()}
        except (OSError, ValueError, YAMLError) as exc:
            raise click.UsageError(
                f"Cannot read the study's source files: {exc}"
            ) from exc
        through_collection.append(
            Step(
                _cli_command(
                    "package",
                    "build-source-bundle",
                    "--recipe",
                    recipe,
                    "--output",
                    bundle,
                ),
                bundle,
                capture_source_bundle_snapshot,
                digests,
            )
        )

    # The planner orders the selection by scenario ID. Each variant takes
    # the headline's embedded rule, including the no-progress node.
    scenarios = sorted(scenario_ids) or ["all"]
    variants = tuple(variant for variant in VARIANTS if variant.value in variant_names)
    study_path = output / "public-study" / "public-study.json"
    variant_studies = {
        variant: output / variant.directory / "public-study.json"
        for variant in variants
    }
    for variant, path in [(None, study_path), *variant_studies.items()]:
        through_collection.append(
            _study(
                bundle,
                variant,
                nodes if variant is None else (nodes - 1) // 2,
                path.parent,
                study,
                scenarios,
                profile,
                profiles_sha256,
            )
        )

    # One collection at a time, headline first: each takes every model's full
    # concurrency ceiling.
    study_paths = (study_path, *variant_studies.values())
    through_collection.extend(
        _collect(path, bundle, profile, model_profile, dry_run, answers)
        for path in study_paths
    )

    def collected() -> dict[str, Path]:
        """Each study's plan and each of its captures' answers."""
        return {
            path.relative_to(output).as_posix(): path
            for study in study_paths
            for path in (
                study,
                *(
                    capture / "contextual-risk.json"
                    for _, capture in public_study_collections(study)
                ),
            )
        }

    setup_id = study.absolute().name
    setup = output / "setup"
    setup_manifest = {f"setup/{SETUP_MANIFEST}": setup / SETUP_MANIFEST}
    model_run = output / "model-run"
    results = model_run / "results.json"
    summary = output / "summary"
    export = output / "export"
    reporting = [
        Step(
            _cli_command(
                "setup",
                "import",
                "--study",
                study_path,
                "--setup-id",
                setup_id,
                # None named: the families the import selects by default.
                *(
                    argument
                    for family in families
                    for argument in ("--comparison-family", family)
                ),
                *(
                    argument
                    for path in variant_studies.values()
                    for argument in ("--variant-study", path)
                ),
                "--output",
                setup,
            ),
            setup,
            load_setup,
            {
                "setup_id": setup_id,
                "variants": [variant.value for variant in variants],
                "comparison_families": families,
            },
            collected,
        ),
        Step(
            _cli_command("run", "--setup", setup, "--output", model_run),
            model_run,
            _check_model_run,
            upstream=lambda: setup_manifest,
        ),
        Step(
            _cli_command(
                "results", "summary", "--results", results, "--output", summary
            ),
            summary,
            _check_summary,
            upstream=lambda: {
                f"model-run/{path.name}": path
                for path in (results, diagnostics_path(results))
            },
        ),
        Step(
            _cli_command(
                "results",
                "export",
                "--setup",
                setup,
                "--capture",
                model_run / "capture",
                "--output",
                export,
            ),
            export,
            load_results_export,
            upstream=lambda: {
                **setup_manifest,
                f"model-run/capture/{CAPTURE_MANIFEST}": model_run
                / "capture"
                / CAPTURE_MANIFEST,
            },
        ),
    ]

    if resume:
        refusal = _changed_arguments([*through_collection, *reporting])
        if refusal is not None:
            print(refusal, file=sys.stderr)
            ctx.exit(2)

    try:
        output.mkdir(parents=True, exist_ok=resume)
        if files and not bundle.exists():
            stage_authored_source(files, output / "authored-source")
    except OSError as exc:
        raise click.UsageError(f"Cannot prepare study output {output}: {exc}") from exc

    environment = (
        None if profiles is None else {**os.environ, PROFILES_ENV: str(profiles)}
    )
    exit_code = _run_all(through_collection, resume=resume, env=environment)
    if exit_code:
        ctx.exit(exit_code)
    if dry_run:
        print(
            "Dry run complete: every initial prompt is frozen under "
            f"{output}/*/collections/*/calls/*/request.json; no provider was called."
        )
        return

    validation = [
        Step(_cli_command("capability-risk", "validate", "--run-directory", capture))
        for path in study_paths
        for _, capture in public_study_collections(path)
    ]
    ctx.exit(_run_all([*validation, *reporting], resume=resume, env=environment))
