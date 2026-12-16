"""The example questions under docs/example-questions are what the committed
hypothetical-lab study renders."""

from pathlib import Path

import pytest
from click.testing import CliRunner

from catmodel.cli import cli
from catmodel.cli._study import authored_source_files, stage_authored_source
from catmodel.contracts.contextual_risk import ContextualRiskInstrument
from catmodel.contracts.public_frontier import PublicFrontierQuadrature
from catmodel.elicitation.contextual_risk import ContextualPrompt
from catmodel.elicitation.question_text import trajectory_text
from catmodel.evidence import source_inputs
from catmodel.evidence.source_inputs import build_source_bundle
from catmodel.json_io import strict_json_loads
from catmodel.resources import config_path, data_path
from catmodel.worktree import CodeProvenance
from scripts.render_example_questions import SCENARIO, main

EXAMPLES = Path(__file__).resolve().parents[1] / "docs" / "example-questions"
STUDY = config_path("studies", "hypothetical-frontier-lab")


def _run(*args):
    result = CliRunner().invoke(cli, [str(arg) for arg in args])
    assert result.exit_code == 0, result.output


@pytest.fixture(scope="module")
def study(tmp_path_factory) -> Path:
    """The 15-node hypothetical-lab plan, built from the committed inputs by
    the public-study command."""
    root = tmp_path_factory.mktemp("example-questions")
    bundle = root / "source-bundle"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            source_inputs,
            "resolve_code_provenance",
            lambda _: CodeProvenance("a" * 40, True, "clean", None),
        )
        build_source_bundle(
            stage_authored_source(
                authored_source_files(STUDY), root / "authored-source"
            ),
            bundle,
        )
    _run(
        "--profile",
        "example",
        "capability-forecast",
        "public-study",
        "--source-bundle",
        bundle,
        "--forecast",
        data_path("capability", "public-frontier-forecast-template.json"),
        "--context",
        STUDY / "context.json",
        "--scenario",
        "all",
        "--assumptions",
        STUDY / "public-assembly-assumptions.json",
        "--nodes",
        "15",
        "--output",
        root / "public-study",
    )
    return root / "public-study"


def test_the_committed_examples_are_what_the_study_renders(study, tmp_path):
    """docs/example-questions/README.md says how to regenerate them."""
    assert main([str(study), "--output", str(tmp_path)]) == 0
    rendered = {path.name: path.read_text() for path in tmp_path.iterdir()}
    committed = {
        path.name: path.read_text()
        for path in EXAMPLES.iterdir()
        if path.name != "README.md"
    }
    assert set(committed) == set(rendered)
    for name, text in rendered.items():
        assert committed[name] == text, (
            f"docs/example-questions/{name} differs from the rendered question"
        )


def _direct(study: Path, node: str) -> ContextualPrompt:
    instrument = ContextualRiskInstrument.from_saved(
        strict_json_loads((study / "instruments" / f"{node}-public.json").read_bytes())
    )
    return ContextualPrompt(
        instrument,
        next(row for row in instrument.nodes if row.node_id == SCENARIO),
        instrument.respondents[0],
        instrument.anchor_scores[0],
    )


def test_wrapping_preserves_the_prompt(study):
    prompt = _direct(study, "node-1-2")
    example = (EXAMPLES / "direct.txt").read_text(encoding="utf-8")
    system, user = example.removeprefix("======== system prompt ========\n").split(
        "\n\n======== user prompt ========\n"
    )
    assert system.split() == prompt.system_prompt.split()
    assert user.split() == prompt.render().split()


def test_only_the_path_and_scales_change_between_trajectories(study):
    quadrature = PublicFrontierQuadrature.from_saved(
        strict_json_loads((study / "public-frontier.json").read_bytes())
    )
    slow, fast = (
        _direct(study, node.draw_id)
        for node in (quadrature.nodes[1], quadrature.nodes[-1])
    )

    def fixed_text(prompt):
        condition = prompt.instrument.public_trajectory
        path = trajectory_text(condition)
        scales = prompt.instrument.deployment_binding.use_population
        text = prompt.render()
        assert text.count(path) == text.count(scales) == 1
        return text.replace(path, "<path>").replace(scales, "<scales>")

    assert slow.instrument.public_trajectory != fast.instrument.public_trajectory
    assert (
        slow.instrument.deployment_binding.use_population
        != fast.instrument.deployment_binding.use_population
    )
    assert fixed_text(slow) == fixed_text(fast)
