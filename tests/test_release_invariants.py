import tomllib
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYPROJECT = PROJECT_ROOT / "pyproject.toml"


def _pyproject() -> dict:
    return tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))


def test_release_declares_the_license_and_notices() -> None:
    project = _pyproject()["project"]
    assert project["license"] == "Apache-2.0"
    assert set(project["license-files"]) == {"LICENSE", "NOTICE"}


def test_citation_file_names_the_project_version() -> None:
    citation = yaml.load(
        (PROJECT_ROOT / "CITATION.cff").read_text(encoding="utf-8"),
        Loader=yaml.BaseLoader,
    )
    assert citation["version"] == _pyproject()["project"]["version"]


def test_sdist_ships_the_lock_file_and_names_no_directory_of_local_downloads() -> None:
    data = _pyproject()
    included = set(data["tool"]["hatch"]["build"]["targets"]["sdist"]["only-include"])

    assert "uv.lock" in included
    # .gitignore keeps local downloads under these directories, so the
    # tracked paths inside them are named one by one.
    assert not {"data", "data/external", "references"} & included


def test_wheel_does_not_package_elicitation_source_cards() -> None:
    # Source cards reach prompts only through captured source bundles.
    force_include = _pyproject()["tool"]["hatch"]["build"]["targets"]["wheel"][
        "force-include"
    ]
    assert "data/elicitation_source_cards.yaml" not in force_include


def test_model_ci_runs_every_job_and_the_required_check_waits_for_all() -> None:
    workflows = PROJECT_ROOT / ".github" / "workflows"
    ci = yaml.load((workflows / "ci.yml").read_text(), Loader=yaml.BaseLoader)

    assert {"pull_request", "push"} <= set(ci["on"])
    jobs = ci["jobs"]
    gated = set(jobs) - {"ci-green"}
    assert jobs["release-artifact"]["uses"] == "./.github/workflows/release.yml"
    # No job is selected by what a change touches.
    assert not [name for name in gated if "if" in jobs[name]]
    # The required check runs even when a job fails, and names every job.
    assert jobs["ci-green"]["if"] == "${{ always() }}"
    assert set(jobs["ci-green"]["needs"]) == gated
