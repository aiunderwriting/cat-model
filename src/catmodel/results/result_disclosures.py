"""The study scope, scenario coverage and limitations list of a reduced result.

The reduction states which views and comparison families a result covers. This
module adds what needs the setup: the study the result describes, which
scenario populations it includes, and one ordered limitations list built from
the setup's disclosed limitations and the registered coverage gaps of its
scenarios, the run's own coverage and the model-wide items of
``docs/limitations.md``. ``applicable_limitations`` gives a reader of the
result the items of that list that apply to its study, ``grouped_limitations``
puts them in the order a reader needs, the most material first, and
``evidence_basis`` says in one phrase what kind of evidence the numbers rest
on.
"""

from collections.abc import Collection, Mapping
from typing import Any, Literal, NamedTuple

from catmodel.contracts.incident import parse_scenario_view
from catmodel.contracts.results import (
    NativeResults,
    ResultLimitation,
    ScenarioCoverage,
    StudyMonetaryBasis,
    StudyScope,
)
from catmodel.contracts.run_setup import RunSetup
from catmodel.scenarios.coverage_register import (
    COVERAGE_REGISTER_RELATIVE_PATH,
    repository_coverage_register,
)
from catmodel.simulation.small_events import SMALL_EVENT_LIMITATION

LIMITATIONS_DOCUMENT = "docs/limitations.md"
LLM_JUDGMENT_ANCHOR = (
    "1-the-risk-judgments-come-from-llms-and-cannot-be-backtested-in-general"
)
HYPOTHETICAL_LAB_ANCHOR = "2-the-study-describes-a-hypothetical-lab"
SELECTED_POPULATIONS_ANCHOR = "7-the-model-quantifies-selected-populations-only"

# Items of the ranked limitations list that every result lists. Each anchor
# must name a heading of docs/limitations.md (checked by tests/test_doc_links.py).
MODEL_LIMITATIONS = (
    (
        LLM_JUDGMENT_ANCHOR,
        "Any elicited risk judgment comes from LLM respondents, and the model's predictions cannot in general be backtested, because most scenarios have no matching incident data. The respondent calibration on known-answer count questions is the first check against outcomes; it is a diagnostic, and no result applies its fit.",
    ),
    (
        "3-tail-shapes-caps-and-spread-factors-are-judgments",
        "Tail shapes, caps, quantile extrapolation and spread factors are judgments. VaR, TVaR and the occurrence statistics depend on them far more than EAL does and are illustrative. The EAL parameter band shows how the count laws' and respondents' uncertainty moves the EAL, with the capability forecast integrated; it is not a range of annual losses and is neither a confidence nor a predictive interval.",
    ),
    (
        "5-scenarios-are-conditionally-independent",
        "Scenarios are independent given the capability trajectory and respondent, so the tail statistics may understate correlated catastrophes. EAL does not depend on this assumption.",
    ),
    (
        "6-the-capability-forecast-rests-on-few-releases",
        "Where a capability forecast conditions the result, it rests on few frontier releases and a judgmental pace shape.",
    ),
    (
        SELECTED_POPULATIONS_ANCHOR,
        "Only the setup's populations are quantified; populations outside it are unquantified, not counted as zero.",
    ),
    (
        "8-event-definitions-are-authored-judgments",
        "Event definitions (counted units, year rules and event chains) are authored judgments without matched incident data.",
    ),
    (
        "9-numerical-precision-at-default-budgets-is-modest",
        "Numerical standard errors and intervals cover simulation error only; they exclude parameter, elicitation, forecast and model uncertainty.",
    ),
    (
        "10-results-are-research-estimates-not-actuarial-work-product",
        "Results are research estimates, not actuarial work product.",
    ),
)
# The model-wide items that describe a collected study: its respondents'
# judgments and the scenario library's event definitions, which its questions
# ask about. A setup without elicited evidence has neither
# (``applicable_limitations``).
COLLECTED_STUDY_ANCHORS = frozenset(
    {
        LLM_JUDGMENT_ANCHOR,
        "8-event-definitions-are-authored-judgments",
    }
)
# The model-wide item on the independence of scenarios, which a study of one
# scenario has nothing to apply to (``applicable_limitations``).
SCENARIO_INDEPENDENCE_ANCHOR = "5-scenarios-are-conditionally-independent"
BASE_CASE_ANCHOR = "4-the-main-pipeline-challenges-only-some-of-its-assumptions"
SMALL_EVENT_ANCHOR = "9-numerical-precision-at-default-budgets-is-modest"

# The review statuses a captured collection carries
# (``ContextualRiskArtifact.evidence_status``); a setup copies the status into
# the ``review`` of each evidence record it makes from a collection. A
# ``fixture`` collection's answers are synthetic: a fixed rule wrote them and
# no respondent model was asked.
_FIXTURE_REVIEW = "fixture"
_COLLECTION_REVIEWS = frozenset({"preliminary", "reviewed"})
_ORIGIN_NAMES = {
    "observation": "observed",
    "fit": "fitted",
    "stipulation": "stipulated",
}

EvidenceBasisKind = Literal[
    "not_recorded",
    "stipulated",
    "no_elicitation",
    "elicited",
    "synthetic",
    "mixed_synthetic",
]


class EvidenceBasis(NamedTuple):
    """What kind of evidence a result's numbers rest on.

    ``label`` is the short phrase a table or figure carries, ``statement`` the
    sentences a reader sees first, and ``risk_estimate`` whether the result
    may be read as an estimate of risk at all, which only a result whose every
    answer came from a respondent model may be.
    """

    kind: EvidenceBasisKind
    label: str
    statement: str
    risk_estimate: bool


def evidence_basis(report: Mapping[str, Any]) -> EvidenceBasis:
    """Classify the evidence ``report`` records for its setup.

    The evidence records are those of
    ``analysis_spec.capture_provenance.current_assessment.evidence``. Every
    case is named, and none is a default for another:

    - ``not_recorded``: the result records no evidence, or an empty list. A
      missing record is reported as missing, never read as stipulated inputs
      or as elicited judgments.
    - ``stipulated``: every record is a stipulation.
    - ``no_elicitation``: no record is an elicited judgment, and the records
      are not all stipulations; the label names their origins.
    - ``synthetic``: some record is an elicited judgment, and every
      collection among them is a fixture.
    - ``mixed_synthetic``: fixture collections beside collections from
      respondent models. The result mixes them, so it is not a risk estimate.
    - ``elicited``: elicited judgments, none of them from a fixture.

    A collection is an elicitation record whose ``review`` is a collection's
    review status. The exhibits a setup derives from its collections are
    elicitation records too, with a sentence for a review; they follow the
    collections and are not counted.
    """
    provenance = (report.get("analysis_spec") or {}).get("capture_provenance") or {}
    evidence = (provenance.get("current_assessment") or {}).get("evidence")
    if not evidence:
        return EvidenceBasis(
            "not_recorded",
            "evidence basis not recorded",
            "**Evidence basis: not recorded.** The setup records no evidence "
            "for its inputs, so this summary cannot say whether they are "
            "stipulated, fitted or elicited. Do not read its numbers as a "
            "risk estimate.",
            False,
        )
    elicited = [row for row in evidence if row.get("origin") == "elicitation"]
    if not elicited:
        origins = sorted({str(row.get("origin")) for row in evidence})
        if origins == ["stipulation"]:
            return EvidenceBasis(
                "stipulated",
                "stipulated inputs, not a risk estimate",
                "**Evidence basis: stipulated inputs.** The setup's author "
                "stipulated every input; none is observed, fitted or "
                "elicited. The numbers show the software at work and are not "
                "a risk estimate.",
                False,
            )
        named = " and ".join(_ORIGIN_NAMES.get(origin, origin) for origin in origins)
        return EvidenceBasis(
            "no_elicitation",
            f"{named} inputs, no elicited judgment",
            f"**Evidence basis: {named} inputs.** The setup holds no elicited "
            "judgment. Its evidence records say what each input rests on; "
            "this summary does not assess them.",
            False,
        )
    reviews = [row.get("review") for row in elicited]
    fixtures = reviews.count(_FIXTURE_REVIEW)
    collected = sum(review in _COLLECTION_REVIEWS for review in reviews)
    if fixtures and not collected:
        return EvidenceBasis(
            "synthetic",
            "synthetic answers, not a risk estimate",
            "**Evidence basis: synthetic answers.** A fixture wrote every "
            "answer by a fixed rule and no respondent model was asked. The "
            "numbers show the pipeline at work and are not a risk estimate.",
            False,
        )
    if fixtures:
        return EvidenceBasis(
            "mixed_synthetic",
            "includes synthetic answers, not a risk estimate",
            f"**Evidence basis: includes synthetic answers.** {fixtures} of "
            f"the setup's {fixtures + collected} collections are fixtures, "
            "whose answers a fixed rule wrote, and the others come from "
            "respondent models. The result mixes them, so its numbers are "
            "not a risk estimate.",
            False,
        )
    statuses = sorted({review for review in reviews if review in _COLLECTION_REVIEWS})
    review = (
        f"The collections' review status is {' and '.join(statuses)}."
        if statuses
        else "The collections' review status is not recorded."
    )
    return EvidenceBasis(
        "elicited",
        "LLM-elicited judgments, not backtested",
        "**Evidence basis: LLM-elicited judgments.** Respondent language "
        "models supplied the frequency, severity and lab-loss judgments "
        "behind these numbers, and the model's predictions cannot in general "
        f"be checked against outcomes. {review} See "
        f"`{LIMITATIONS_DOCUMENT}#{LLM_JUDGMENT_ANCHOR}`.",
        True,
    )


def study_scope(package: RunSetup) -> StudyScope:
    """The setup, title, dates, scenarios, named entities and monetary bases
    of the study a result describes, from its setup."""
    scope = package.scope
    bases: list[StudyMonetaryBasis] = []
    for population in scope.populations:
        basis: StudyMonetaryBasis = {
            "currency": population.currency,
            "monetary_basis": population.monetary_basis,
        }
        if basis not in bases:
            bases.append(basis)
    # Dates as the setup writes them.
    dates = scope.model_dump(
        mode="json",
        include={
            "period_start",
            "period_end",
            "forecast_as_of",
            "data_cutoff",
            "availability_cutoff",
            "information_date",
        },
    )
    return {
        "setup_id": package.setup_id,
        "scope_id": scope.scope_id,
        "title": scope.title,
        "period_start": dates["period_start"],
        "period_end": dates["period_end"],
        "forecast_as_of": dates["forecast_as_of"],
        "data_cutoff": dates["data_cutoff"],
        "availability_cutoff": dates["availability_cutoff"],
        "information_date": dates["information_date"],
        "scenario_ids": [population.scenario_id for population in scope.populations],
        "monetary_bases": bases,
        "entities": [
            {
                "entity_id": entity.entity_id,
                "kind": entity.kind,
                "display_name": entity.display_name,
                "revision": entity.revision,
                "status": entity.status,
            }
            for entity in scope.entities
        ],
        "deployments": [
            {"deployment_id": row.deployment_id, "model_id": row.model_id}
            for row in scope.deployments
        ],
    }


def scenario_coverage(
    package: RunSetup, report: NativeResults, positive_state_ids: Collection[str]
) -> list[ScenarioCoverage]:
    """Each setup population's status in the reference arm, with reasons.

    A population is ``unavailable`` when any positive-weight state records it
    as unavailable, ``structural_zero`` when every positive-weight state proves
    it absent, and otherwise ``included``. Unavailable per-scenario views are
    listed even for included populations.
    """
    reference = report["arms"][package.execution.reference_arm]
    metrics = reference.get("metrics", {})
    states = [
        state for state in package.joint_states if state.state_id in positive_state_ids
    ]
    rows: list[ScenarioCoverage] = []
    for population in package.scope.populations:
        scenario = population.scenario_id
        absences = [
            absence
            for state in states
            for absence in state.absent_populations
            if absence.scenario_id == scenario
        ]
        unavailable = [
            absence.reason
            for absence in absences
            if absence.disposition == "unavailable"
        ]
        if unavailable:
            status, reason = "unavailable", "; ".join(dict.fromkeys(unavailable))
        elif states and len(absences) == len(states):
            status = "structural_zero"
            reason = "; ".join(dict.fromkeys(absence.reason for absence in absences))
        else:
            status, reason = "included", None
        rows.append(
            {
                "scenario_id": scenario,
                "status": status,
                "reason": reason,
                "unavailable_views": {
                    view: metric.get("reason") or "Unavailable."
                    for view, metric in metrics.items()
                    if (scoped := parse_scenario_view(view)) is not None
                    and scoped[0] == scenario
                    and metric.get("status") != "available"
                },
            }
        )
    return rows


def result_limitations(
    package: RunSetup, report: NativeResults
) -> list[ResultLimitation]:
    """The setup's limitations and its scenarios' registered coverage gaps, then
    the run's coverage gaps, then model-wide items."""
    limitations: list[ResultLimitation] = [
        {"source": "setup", "text": text} for text in package.limitations
    ]
    selected = {population.scenario_id for population in package.scope.populations}
    for gap in repository_coverage_register().for_scenarios(selected).gaps:
        names = ", ".join(sorted(selected.intersection(gap.scenario_ids)))
        limitations.append(
            {
                "source": "setup",
                "text": f"Registered coverage gap {gap.gap_id} of {names} "
                f"({gap.gap_type}; {gap.materiality} materiality; bias "
                f"{gap.bias_direction}): {gap.rationale} {gap.sensitivity_treatment}",
                "reference": COVERAGE_REGISTER_RELATIVE_PATH.as_posix(),
            }
        )
    coverage = report["coverage"]
    status = coverage["comparisons"]["status"]
    if status == "not_requested":
        limitations.append(
            {
                "source": "run",
                "text": "No sensitivity arm was requested, so this result is a base case only; report it beside at least one executed perturbation of each material assumption.",
                "reference": f"{LIMITATIONS_DOCUMENT}#{BASE_CASE_ANCHOR}",
            }
        )
    elif status == "partial":
        limitations.append(
            {
                "source": "run",
                "text": "Comparison coverage is partial; coverage.comparisons and coverage.sensitivity_families name what is missing.",
            }
        )
    unavailable = [
        row["scenario_id"]
        for row in coverage.get("scenarios", [])
        if row["status"] == "unavailable"
    ]
    if unavailable:
        limitations.append(
            {
                "source": "run",
                "text": f"These populations are unavailable, so every pooled view that would include them is unavailable and no total is reported; per-scenario views of the other populations remain: {', '.join(unavailable)}.",
            }
        )
    small = report.get("small_event_aggregation") or {}
    if (small.get("events") or {}).get("summed"):
        limitations.append(
            {
                "source": "run",
                "text": SMALL_EVENT_LIMITATION,
                "reference": f"{LIMITATIONS_DOCUMENT}#{SMALL_EVENT_ANCHOR}",
            }
        )
    for anchor, text in MODEL_LIMITATIONS:
        limitations.append(
            {
                "source": "model",
                "text": text,
                "reference": f"{LIMITATIONS_DOCUMENT}#{anchor}",
            }
        )
    return limitations


class LimitationGroup(NamedTuple):
    """One group of a result's limitations, as a reader is shown them."""

    title: str
    note: str
    rows: list[ResultLimitation]


def grouped_limitations(report: Mapping[str, Any]) -> list[LimitationGroup]:
    """The limitations that apply to ``report``'s study, the most material
    group first; a group without an item is left out.

    The results file lists a setup's limitations first, and a collected study
    has dozens: its stipulations, the outcome of its collection and the data
    and method notes of its forecast. A reader who meets the list in that
    order reaches the limitation that matters most, that the judgments come
    from LLMs and cannot in general be backtested, after all of them. So:

    1. the model-wide items, in the order of ``docs/limitations.md``;
    2. what this run did not execute or could not report;
    3. the registered coverage gaps of the setup's scenarios, each of which
       states its materiality and the direction of its bias;
    4. the setup's other disclosures, in the setup's order.

    Within a group the items keep the results file's order, and no item of
    ``applicable_limitations`` is dropped.
    """
    register = COVERAGE_REGISTER_RELATIVE_PATH.as_posix()
    rows = applicable_limitations(report)

    def gap(row: ResultLimitation) -> bool:
        return row["source"] == "setup" and row.get("reference") == register

    groups = (
        LimitationGroup(
            "Model-wide",
            "These apply to every result of the model, in the order of "
            f"`{LIMITATIONS_DOCUMENT}`, the most material first.",
            [row for row in rows if row["source"] == "model"],
        ),
        LimitationGroup(
            "This run",
            "What this run did not execute or could not report.",
            [row for row in rows if row["source"] == "run"],
        ),
        LimitationGroup(
            "Registered coverage gaps",
            "Gaps that the coverage register records for the setup's "
            "scenarios, each with its materiality and the direction of its "
            "bias.",
            [row for row in rows if gap(row)],
        ),
        LimitationGroup(
            "Setup notes",
            "The setup's own disclosures, in the order it lists them: its "
            "stipulations, the outcome of its collection and pooling, and "
            "the data and method notes of its forecast inputs.",
            [
                row
                for row in rows
                if row["source"] not in {"model", "run"} and not gap(row)
            ],
        ),
    )
    return [group for group in groups if group.rows]


def applicable_limitations(report: Mapping[str, Any]) -> list[ResultLimitation]:
    """The limitations of ``report`` that apply to its study.

    Two facts the result records about its study each leave model-wide items
    out, and every other item stays, in order:

    - the evidence its setup holds
      (``analysis_spec.capture_provenance.current_assessment``): where it
      records evidence and none of it is an elicited judgment, the setup has
      no respondents, and the items that describe a collected study
      (``COLLECTED_STUDY_ANCHORS``) are left out. A result that records no
      evidence keeps them (``evidence_basis``);
    - its scenarios (``study.scenario_ids``): a study of one scenario leaves
      out the item on the independence of scenarios
      (``SCENARIO_INDEPENDENCE_ANCHOR``), whatever its evidence.

    A report that does not record one of the two keeps the items that depend
    on it.
    """
    rows: list[ResultLimitation] = list(report.get("limitations") or [])
    left_out: set[str] = set()
    provenance = (report.get("analysis_spec") or {}).get("capture_provenance") or {}
    evidence = (provenance.get("current_assessment") or {}).get("evidence")
    if evidence and not any(row.get("origin") == "elicitation" for row in evidence):
        left_out |= COLLECTED_STUDY_ANCHORS
    scenarios = (report.get("study") or {}).get("scenario_ids")
    if scenarios is not None and len(set(scenarios)) == 1:
        left_out.add(SCENARIO_INDEPENDENCE_ANCHOR)
    references = {f"{LIMITATIONS_DOCUMENT}#{anchor}" for anchor in left_out}
    return [
        row
        for row in rows
        if row["source"] != "model" or row.get("reference") not in references
    ]
