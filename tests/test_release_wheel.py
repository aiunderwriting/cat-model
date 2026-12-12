"""Release gates on the built distributions and their retained artifacts."""

from pathlib import Path

from catmodel.yaml_io import safe_load


def test_release_checks_both_distributions_before_publishing_checksums():
    workflow = Path(__file__).resolve().parents[1] / ".github/workflows/release.yml"
    steps = safe_load(workflow.read_bytes())["jobs"]["artifact"]["steps"]

    def running(command):
        (step,) = [step for step in steps if command in step.get("run", "")]
        return step

    sdist = running("scripts/check_sdist.py")
    wheel = running("scripts/check_incident_wheel.py")
    checksums = running("sha256sum")
    for check in (sdist, wheel):
        assert "if" not in check
        assert steps.index(check) < steps.index(checksums)
    assert "dist/*.tar.gz" in sdist["run"]
    assert "--wheel dist/*.whl" in wheel["run"]

    uploads = {
        step["with"]["name"]: step
        for step in steps
        if step.get("uses", "").startswith("actions/upload-artifact@")
    }
    acceptance = uploads["installed-wheel-acceptance"]
    assert acceptance["if"] == "always()"
    assert acceptance["with"]["path"].endswith("/incident-wheel/acceptance.json")

    retained = uploads["release-distributions"]
    assert steps.index(checksums) < steps.index(retained)
    assert checksums["if"] == retained["if"] == "github.ref_type == 'tag'"
    assert checksums["working-directory"] == "dist"
    assert "sha256sum -- *.whl *.tar.gz > SHA256SUMS" in checksums["run"]
    assert set(retained["with"]["path"].split()) == {
        "dist/*.whl",
        "dist/*.tar.gz",
        "dist/SHA256SUMS",
    }
    assert retained["with"]["if-no-files-found"] == "error"
