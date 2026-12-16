"""What respondents read: ordered schemas, each definition once, no internals.

Questions are rendered from a public-trajectory instrument built like the
hypothetical-lab study's: repository scenario nodes and every taxonomy parent
over them, a trajectory node carrying the forecast's method notes, digests
and weighting rationale, and evidence cards. Every kind of question is
rendered: the direct, chain and parent questions and each follow-up.
"""

import asyncio
import json
import re
from typing import cast

import pytest
from jsonschema import Draft202012Validator

from catmodel.collection.contextual_collection import (
    collect_contextual_risk,
    run_contextual_collection,
)
from catmodel.config import ExecutionSettings, ModelProfile
from catmodel.contracts.contextual_risk import (
    ContextualChainAnswer,
    ContextualRiskInstrument,
)
from catmodel.contracts.elicitation import ELICITATION_ORDER
from catmodel.contracts.governance import SourceScaleCorrespondence
from catmodel.contracts.public_frontier_condition import PublicTrajectoryCondition
from catmodel.contracts.respondent_calibration import CalibrationAnswer
from catmodel.elicitation.contextual_frequency import (
    ChainGuardrailRetryPrompt,
    ContextualChainPrompt,
    chain_guardrail_retry_prompt,
)
from catmodel.elicitation.contextual_hierarchy import ContextualParentPrompt
from catmodel.elicitation.contextual_risk import (
    ContextualPrompt,
    ContextualSeverityRetryPrompt,
    direct_severity_retry_prompt,
)
from catmodel.elicitation.eal_crosscheck import (
    EalCrosscheckPrompt,
    case_crosscheck_prompt,
)
from catmodel.elicitation.question_text import (
    ANSWER_SCHEMA_HEADING,
    ANSWERING_RULES,
    SOCIETAL_HARM_BASIS,
    entity_notice,
    qualification,
    respondent_schema,
    trajectory_text,
)
from catmodel.evidence.source_bundle import capture_source_bundle_snapshot
from catmodel.llm.models import ModelSpec
from catmodel.llm.transport import LLMProvider, ProviderResponse
from catmodel.scenarios.hierarchy_contract import admission_statement
from catmodel.setup.contextual_inputs import load_contextual_collection
from test_support.capability_sources import write_source_bundle
from test_support.collection_trace import StudyResponder, TriggerRates
from test_support.contextual_risk import (
    contextual_case,
    governed_contextual_answer,
    hierarchy_instrument,
    matched_chain_answer,
)
from test_support.question_text import answer_schema_of

LEAVES = ("output_reliance_health", "compromise_organizations")
LIMITATION = (
    "The study integrates the forecast over R by a fixed rule: Fejér nodes on "
    "a normal-score scale stretched by 1.5 over an equal mixture of the base law."
)
RATIONALE = (
    "The no-progress counterfactual. This node carries weight only under the "
    "no-progress forecast alternative."
)
CARD = {
    "card_id": "synthetic-source-1",
    "observation_through_utc": "2026-09-07",
    "availability_date_utc": "2026-09-07",
    "availability_basis": "Conservative availability bound for this curated "
    "synthetic excerpt; this is not a claimed original publication date.",
    "text": "Synthetic evidence excerpt for software tests only.",
    "sources": ["https://example.org/synthetic-source"],
}


def _public(instrument: ContextualRiskInstrument) -> ContextualRiskInstrument:
    """``instrument`` on one public trajectory node, as a public study builds it."""
    payload = instrument.model_dump(mode="json")
    payload.update(
        context_id="node-1-2-not_yet_public",
        coordinate_kind="public_trajectory",
        reference_eci=0,
        anchor_scores=[0],
        integer_min=0,
        integer_max=0,
        capability_access="internal",
    )
    payload["capability_scale"]["scale_id"] = "epoch-eci-current-fit"
    times = [f"2027-{month:02d}-01T00:00:00Z" for month in range(1, 13)]
    payload["public_trajectory"] = {
        "trajectory_sha256": "3e" * 32,
        "draw_id": "node-1-2",
        "observed_at": "2026-10-29T00:00:00Z",
        "observed_values": [168.9, 158.3],
        "earlier_frontier": {"at": "2025-10-29T00:00:00Z", "value": 150.7},
        "scale_anchors": [
            {"model": "Model One", "organization": "Lab A", "value": 130.0},
            {"model": "Model Two", "organization": "Lab B", "value": 150.0},
        ],
        "times": [*times, "2028-01-01T00:00:00Z"],
        "coordinates": [
            {
                "coordinate_id": f"public_{lab}",
                "lab_id": lab,
                "domain_id": "general",
                "access": "public",
                "scale_id": "epoch-eci-current-fit",
                "definition": f"Publicly available general ECI frontier for {lab}.",
            }
            for lab in ("lab_a", "lab_b")
        ],
        "values": [[170.25 + month, 160.5 + month] for month in range(13)],
        "interpolation": "linear",
        "target_lab": "public_frontier",
        "source_model_status": "not_yet_public",
        "source_references": [
            "https://epoch.ai/benchmarks/eci",
            "evidence_file:evidence/epoch_eci_scores.csv#sha256=" + "1d" * 32,
        ],
        "rationale": RATIONALE,
        "limitations": [LIMITATION, "Elapsed time is measured in 365.25-day years."],
    }
    for node in payload["nodes"]:
        node["source_cards"] = [CARD]
    return ContextualRiskInstrument.model_validate(payload)


@pytest.fixture(scope="module")
def instrument() -> ContextualRiskInstrument:
    return _public(hierarchy_instrument(LEAVES))


@pytest.fixture(scope="module")
def questions(instrument: ContextualRiskInstrument) -> dict[str, str]:
    """One rendered question of every kind."""
    node = next(row for row in instrument.nodes if row.node_id == LEAVES[1])
    respondent, score = instrument.respondents[0], instrument.anchor_scores[0]
    direct = ContextualPrompt(instrument, node, respondent, score)
    answer = governed_contextual_answer(node)
    contradicting = answer.model_copy(
        update={
            "large_loss_count": answer.rate,
            "very_large_loss_count": None,
        }
    )
    # One of these shares contradicts the stated loss quantiles' tail band.
    retry = direct_severity_retry_prompt(
        direct, contradicting, 1e-6
    ) or direct_severity_retry_prompt(direct, contradicting, 0.5)
    assert isinstance(retry, ContextualSeverityRetryPrompt)
    chain = ContextualChainPrompt(instrument, node, respondent, score)
    assert answer.rate is not None
    rare = matched_chain_answer(node, answer, chain.exposure.count).model_dump()
    rare["stages"][-1]["probability"] = dict.fromkeys(ELICITATION_ORDER, 1e-4)
    guardrail = chain_guardrail_retry_prompt(
        chain, ContextualChainAnswer.model_validate(rare)
    )
    assert isinstance(guardrail, ChainGuardrailRetryPrompt)
    distant = answer.model_copy(update={"direct_eal": answer.rate})
    case = contextual_case(instrument, direct, distant)
    crosscheck = case_crosscheck_prompt(instrument, case)
    assert isinstance(crosscheck, EalCrosscheckPrompt)
    parent = next(row for row in instrument.parents if LEAVES[1] in row.children)
    return {
        "direct": direct.render(),
        "direct_retry": retry.render(),
        "chain": chain.render(),
        "chain_retry": guardrail.render(),
        "crosscheck": crosscheck.render(),
        "parent": ContextualParentPrompt(
            instrument, parent, respondent, score
        ).render(),
    }


def _ordered_after(names, declared):
    """Whether ``names`` keep their order in ``declared``."""
    positions = [declared.index(name) for name in names]
    return positions == sorted(positions)


def test_answer_schemas_list_reasoning_first_and_quantiles_median_first(questions):
    for kind, text in questions.items():
        schema = answer_schema_of(text)
        assert next(iter(schema["properties"])) == "reasoning", kind
        definitions = schema["$defs"]
        assert list(definitions["Reasoning"]["properties"])[:3] == [
            "median_reason",
            "low_case",
            "high_case",
        ]
        for name, levels in (
            ("Quantiles", ELICITATION_ORDER),
            ("SeverityQuantiles", (*ELICITATION_ORDER, "p99", "p999")),
            ("ProbabilityQuantiles", ELICITATION_ORDER),
        ):
            if name in definitions:
                assert tuple(definitions[name]["properties"]) == levels, (kind, name)
                assert tuple(definitions[name]["required"]) == levels, (kind, name)
        # Every object's status variants list their fields in its own order.
        for part in (schema, *definitions.values()):
            declared = list(part.get("properties", ()))
            for variant in part.get("anyOf", ()):
                assert _ordered_after(list(variant["properties"]), declared), kind
                assert _ordered_after(variant["required"], declared), kind
        # The schema is the last section and shows no annotations.
        assert text.rindex(ANSWER_SCHEMA_HEADING) > text.rindex("## Questions")
        shown = json.dumps(schema)
        for annotation in ('"title"', '"description"', '"default"'):
            assert annotation not in shown, (kind, annotation)
    # The direct question asks the count, then the loss of one unit, the
    # large-loss counts, the components, the lab's loss and the direct EAL,
    # in its text as in its schema.
    direct = questions["direct"]
    order = [
        "status",
        "rate",
        "total_loss",
        "large_loss_count",
        "branches",
        "lab_compensation",
        "lab_annual_business_loss",
        "direct_eal",
    ]
    assert _ordered_after(order, list(answer_schema_of(direct)["properties"]))
    asked = direct.split("## Questions\n", 1)[1]
    positions = [asked.index(f"\n\n{name}") for name in order[1:]]
    assert positions == sorted(positions)


def test_rendered_schemas_use_standard_json_schema_keywords(questions):
    # Draft 2020-12 permits extensions. Close its recursive meta-schema so
    # a stray Pydantic constraint like "ge" in place of "minimum" fails too.
    validator = Draft202012Validator(
        {
            "$id": "urn:catmodel:respondent-schema",
            "$ref": Draft202012Validator.META_SCHEMA["$id"],
            "$dynamicAnchor": "meta",
            "unevaluatedProperties": False,
        }
    )
    for text in questions.values():
        validator.validate(answer_schema_of(text))
    validator.validate(respondent_schema(CalibrationAnswer.model_json_schema()))


def test_shared_definitions_appear_once_per_question(instrument, questions):
    node = next(row for row in instrument.nodes if row.node_id == LEAVES[1])
    terms = qualification(node)
    for kind, text in questions.items():
        for shared in (ANSWERING_RULES, entity_notice(instrument)):
            assert text.count(shared) == 1, kind
        assert '\\"' not in text.split(ANSWER_SCHEMA_HEADING, 1)[0], kind
        assert "{" not in text.split(ANSWER_SCHEMA_HEADING, 1)[0], kind
    for kind in ("direct", "chain", "crosscheck"):
        text = questions[kind]
        for field in ("terminal_event_unit", "counting_identity", "year_rule"):
            assert text.count(terms[field]) == 1, (kind, field)
        assert text.count(terms["loss_definition"]) == 1, kind
        # The chain's last stage is the qualified unit, not its restatement.
        assert text.count(node.population.terminal_unit) == 1, kind
    for kind in ("direct", "crosscheck", "parent"):
        assert questions[kind].count(SOCIETAL_HARM_BASIS) == 1, kind
    direct = questions["direct"]
    for definition in (
        instrument.lab_compensation_definition,
        instrument.lab_annual_business_loss_definition,
        instrument.exposure,
        instrument.lab.definition,
    ):
        assert direct.count(definition) == 1
    for component in node.components:
        assert direct.count(f"- {component.component_id} (") == 1
    assert questions["parent"].count(admission_statement()) == 1


def test_questions_show_no_internals(instrument, questions):
    condition = instrument.public_trajectory
    assert condition is not None
    for kind, text in questions.items():
        prose = text.split(ANSWER_SCHEMA_HEADING, 1)[0]
        assert not re.search(r"\b[0-9a-f]{64}\b", text), kind
        assert "3e3e3e3e" not in text and "1d1d1d1d" not in text, kind
        for field in ("manifest_sha256", "draw_id", "rank_group", "evidence_file"):
            assert field not in prose, (kind, field)
        for hidden in (
            instrument.context_id,
            instrument.source_bundle_manifest_sha256,
            condition.rationale,
            *condition.limitations,
            CARD["availability_basis"],
        ):
            assert hidden not in text, (kind, hidden)
        assert trajectory_text(condition) in text, kind


def _trajectory(instrument, **changes) -> str:
    condition = instrument.public_trajectory
    assert condition is not None
    return trajectory_text(
        PublicTrajectoryCondition.model_validate(
            condition.model_dump(mode="json") | changes
        )
    )


def _rows(text):
    return [
        line.split()
        for line in text.splitlines()
        if re.match(r"^(date|\d{4}-\d{2}-\d{2})\s+", line)
    ]


def test_trajectory_shows_the_observed_scores_and_supplied_references(instrument):
    text = _trajectory(instrument)
    rows = _rows(text)
    assert rows[:3] == [
        ["date", "lab_a", "lab_b", "frontier"],
        ["2026-10-29", "168.9", "158.3", "168.9"],
        ["2027-01-01", "170.2", "160.5", "170.2"],
    ]
    assert rows[-1] == ["2028-01-01", "182.2", "172.5", "182.2"]
    assert "https://epoch.ai/benchmarks/eci" in text
    bare = _trajectory(instrument, scale_anchors=[], earlier_frontier=None)
    assert _rows(bare) == rows
    for reference in (
        "Model One (Lab A) at 130.0",
        "Model Two (Lab B) at 150.0",
        "2025-10-29",
        "150.7",
    ):
        assert reference in text and reference not in bare

    # When the observation is also the first forecast date it appears once.
    same_day = _trajectory(
        instrument,
        observed_at="2027-01-01T00:00:00Z",
        observed_values=[170.25, 160.5],
    )
    assert _rows(same_day) == [rows[0], *rows[2:]]


CORRESPONDENCE = SourceScaleCorrespondence(
    measure="the other measure, which a gloss describes",
    points_per_doubling=5.0,
    observed="when the index was introduced",
)


def test_the_trajectory_says_what_a_point_means_where_its_source_does(instrument):
    """With the publisher's correspondence, the text quotes it and gives the
    doublings the target's rise would be, from the scores the table shows."""
    text = _trajectory(instrument, scale_correspondence=CORRESPONDENCE)
    # Rounded scores rise from 168.9 to 182.2. At five points per doubling
    # the change a reader can compute from those rows is 2.66 doublings.
    assert CORRESPONDENCE.measure in text
    assert CORRESPONDENCE.observed in text
    assert "5 points" in text and "13.3 points" in text and "2.7 such doublings" in text
    # A path that does not rise states the correspondence and no doublings.
    flat = _trajectory(
        instrument,
        scale_correspondence=CORRESPONDENCE,
        times=["2027-01-01T00:00:00Z", "2028-01-01T00:00:00Z"],
        values=[[168.9, 158.3], [168.9, 158.3]],
    )
    assert CORRESPONDENCE.measure in flat
    assert "such doublings" not in flat


def test_a_trajectory_without_a_correspondence_is_the_one_frozen_before_it(
    instrument,
):
    """A condition that records no correspondence leaves the field out of its
    record and its text, so an instrument frozen before the field existed
    keeps its digest and its questions' prompts."""
    condition = instrument.public_trajectory
    assert condition is not None and condition.scale_correspondence is None
    record = condition.model_dump(mode="json")
    assert "scale_correspondence" not in record
    assert "scale_correspondence" not in json.dumps(instrument.model_dump(mode="json"))
    assert PublicTrajectoryCondition.model_validate(record) == condition
    text = trajectory_text(condition)
    assert CORRESPONDENCE.measure not in text
    stated = PublicTrajectoryCondition.model_validate(
        record | {"scale_correspondence": CORRESPONDENCE}
    )
    assert (
        stated.model_dump(mode="json")["scale_correspondence"]
        == CORRESPONDENCE.model_dump()
    )
    changed = instrument.model_copy(update={"public_trajectory": stated})
    assert changed.digest() != instrument.digest()
    assert _rows(trajectory_text(stated)) == _rows(text)


def test_a_lead_change_within_the_year_is_given_as_a_date(instrument):
    """Two labs' straight paths cross at an instant between the dates shown;
    the text names its day and the frontier's score there."""
    text = _trajectory(
        instrument,
        times=["2027-01-01T00:00:00Z", "2028-01-01T00:00:00Z"],
        values=[[170.0, 169.0], [171.0, 173.0]],
        observed_values=[168.9, 158.3],
    )
    # The paths meet a third of the way through the year, at 170 1/3.
    assert "2027-05-02 (frontier 170.3)" in text
    # One lab holds while the other rises, then the reverse: two changes.
    twice = _trajectory(
        instrument,
        times=[
            "2027-01-01T00:00:00Z",
            "2027-07-01T00:00:00Z",
            "2028-01-01T00:00:00Z",
        ],
        values=[[170.0, 169.0], [170.0, 171.0], [174.0, 171.0]],
        observed_values=[168.9, 158.3],
    )
    assert "2027-04-01 (frontier 170.0)" in twice
    assert "2027-08-16 (frontier 171.0)" in twice


class _Provider:
    """Answers every question of the instrument through the study responder,
    taking every conditional turn: each direct answer contradicts its
    large-loss count, each chain trips the guardrail and each direct EAL
    triggers the cross-check. Each parent's answer lies ten times above what
    its leaves imply."""

    model_id = "fixture-model"
    provider_name = "openai"
    reasoning_effort = "low"

    def __init__(self, instrument):
        self.responder = StudyResponder(
            [instrument],
            TriggerRates(
                direct_retry=1.0,
                chain_guardrail_retry=1.0,
                crosscheck=1.0,
                crosscheck_retry=0.0,
                parent_gap=1.0,
            ),
        )

    async def complete(self, *, system_prompt, user_prompt, **_kwargs):
        return ProviderResponse(
            text=self.responder(system_prompt, user_prompt),
            model_id=self.model_id,
            provider_name=self.provider_name,
        )


def test_a_fake_collection_with_every_follow_up_replays_offline(tmp_path, monkeypatch):
    """At three fixed capability anchors, whose source bundle holds every
    input the questions show."""
    import catmodel.config

    source = write_source_bundle(tmp_path / "source")
    payload = hierarchy_instrument(LEAVES).model_dump(mode="json")
    payload["source_bundle_manifest_sha256"] = capture_source_bundle_snapshot(
        source
    ).manifest_sha256
    bound = ContextualRiskInstrument.model_validate(payload)
    monkeypatch.setattr(
        catmodel.config,
        "load_model_profile",
        lambda **kwargs: ModelProfile(
            models=(
                ModelSpec(
                    provider="openai",
                    model_id="fixture-model",
                    reasoning_effort="low",
                    max_output_tokens=100_000,
                ),
            )
        ),
    )
    run = tmp_path / "run"
    run_contextual_collection(
        instrument=bound,
        source_bundle=source,
        run_directory=run,
        profile="test",
        dry_run=True,
    )
    provider = _Provider(bound)
    artifact = asyncio.run(
        collect_contextual_risk(
            instrument=bound,
            run_directory=run,
            providers=[cast(LLMProvider, provider)],
            config=ExecutionSettings(
                samples_per_question=1,
                max_output_tokens_by_model={provider.model_id: 100},
                request_timeout_seconds=60,
                concurrency_by_model={provider.model_id: 4},
            ),
        )
    )
    # Every kind of follow-up was asked and answered.
    assert all(case.severity_retry is not None for case in artifact.cases)
    assert all(case.chain_guardrail is not None for case in artifact.cases)
    assert all(
        case.eal_crosscheck is not None
        and case.eal_crosscheck.reconciliation is not None
        for case in artifact.cases
    )
    # Every parent was asked once, and its pool recorded with no further call.
    assert all(row.pool is not None for row in artifact.parent_cases)
    assert any(
        row.pool is not None and row.pool.factor > 1.5 for row in artifact.parent_cases
    )
    # Raw replay re-renders every question from the instrument and stored
    # answers and re-parses every stored response.
    (run / "contextual-risk.json").write_text(artifact.model_dump_json())
    loaded, replayed, _ = load_contextual_collection(run, source)
    assert loaded == bound and replayed == artifact
