"""Compile the incident laws of a joint state.

``compile_incident_state`` checks each law at its entity's coordinate and
against its population's qualifying threshold and report populations, and
gives the state its identity digests and the accounting basis of each view
(``CompiledIncidentState``). The simulation
(``catmodel.simulation.incident_runtime``) and the analytic means
(``catmodel.simulation.incident_moments``) both read the compiled state.
"""

from __future__ import annotations

import math
import weakref
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, fields
from types import MappingProxyType
from typing import Any

from catmodel.contracts.components import (
    AnnualLabLossLaw,
    ComponentAmountLaw,
    ContractTerms,
    component_amount_lower_support,
)
from catmodel.contracts.incident import (
    EntityPath,
    IncidentLaw,
    JointMarkOutcome,
    JointState,
    MarkKernel,
    ParameterRankLaw,
    Population,
    ReportPopulationBinding,
)
from catmodel.contracts.run_setup import RunSetup
from catmodel.economic_loss import LAB_LOSS_BASIS
from catmodel.hashing import canonical_json_sha256


@dataclass(frozen=True, slots=True)
class CompiledIncident:
    """One origin's count law, outcome and lab losses for the study year."""

    origin_id: str
    scenario_id: str
    entity_id: str
    annual_rate: float
    count_family: str
    count_variance_to_mean: float
    kernel: MarkKernel
    source_public_status: str | None = None
    source_model_id: str | None = None
    source_model_revision: str | None = None
    # Read at a fresh rank each simulated year; ``annual_rate`` is its mean.
    parameter_rank: ParameterRankLaw | None = None
    # Drawn once per simulated year whose count is at least one.
    annual_lab_losses: tuple[AnnualLabLossLaw, ...] = ()

    @classmethod
    def from_law(cls, law: IncidentLaw) -> CompiledIncident:
        """The inputs shared by the annual simulation and analytic means."""
        return cls(
            origin_id=law.origin_id,
            scenario_id=law.scenario_id,
            entity_id=law.entity_id,
            annual_rate=law.reference_annual_rate,
            count_family=law.count_family,
            count_variance_to_mean=law.count_variance_to_mean,
            kernel=law.kernel,
            source_public_status=law.source_public_status,
            source_model_id=law.source_model_id,
            source_model_revision=law.source_model_revision,
            parameter_rank=law.parameter_rank,
            annual_lab_losses=law.annual_lab_losses,
        )


@dataclass(frozen=True, slots=True)
class CompiledIncidentState:
    """One joint state compiled under one arm: what simulation and the
    analytic means read.

    ``incidents`` are the state's compiled laws, in origin order. Three
    digests identify the state: ``law_sha256`` covers the mathematical content
    (laws, paths, contracts, physical factors and absent populations), ``conditional_key`` adds the populations, entities, period,
    scales, deployments and independence assumptions the laws are conditional
    on, and ``evidence_sha256`` covers the evidence the laws cite.

    ``view_bases`` give the currency, monetary basis and accounting standing
    of each scenario scope (``scenario::<id>``) and of the pooled views
    (``pooled``); ``unavailable_views`` give the reason a scope, the pooled
    views or a lab's loss is withheld. ``source_status_bases`` and
    ``source_status_unavailable`` do the same for the source-status views.
    ``declared_view_ids`` hold the identifiers a view may name
    (``declared_view_identifiers``).
    """

    state_id: str
    epistemic_group_id: str
    # The address of the state's parameter-rank streams
    # (``JointState.rank_stream_id``), its own ID unless it declares another.
    rank_stream_id: str
    alternative_id: str
    conditional_key: str
    law_sha256: str
    evidence_sha256: str
    incidents: tuple[CompiledIncident, ...]
    frequency_audit: tuple[dict[str, object], ...]
    contracts: tuple[ContractTerms, ...]
    declared_view_ids: Mapping[str, frozenset[str]]
    view_bases: dict[str, dict[str, str]] = field(default_factory=dict)
    unavailable_views: dict[str, str] = field(default_factory=dict)
    source_status_bases: dict[str, dict[str, str]] = field(default_factory=dict)
    source_status_unavailable: dict[str, str] = field(default_factory=dict)

    def __reduce__(
        self,
    ) -> tuple[Callable[..., CompiledIncidentState], tuple[Any, ...]]:
        """Pickle the state by its field values, the read-only declared views
        as a plain dict (``_compiled_incident_state`` restores them)."""
        # Pickled for worker processes; the declared views stay read-only.
        return _compiled_incident_state, tuple(
            dict(self.declared_view_ids)
            if row.name == "declared_view_ids"
            else getattr(self, row.name)
            for row in fields(self)
        )


def _compiled_incident_state(*values: Any) -> CompiledIncidentState:
    """Rebuild a pickled state from its field values, with its declared views
    read-only again."""
    state = CompiledIncidentState(*values)
    object.__setattr__(
        state, "declared_view_ids", MappingProxyType(state.declared_view_ids)
    )
    return state


def source_status_view(view: str) -> tuple[str, str] | None:
    """Return source-model status at initiation and its supported linear measure."""
    if not view.startswith("source_status::"):
        return None
    status, _, measure = view.removeprefix("source_status::").partition("::")
    if status in {"public", "not_yet_public"} and (
        measure == "welfare"
        or (measure.startswith("lab_loss::") and measure.removeprefix("lab_loss::"))
    ):
        return status, measure
    return None


def observable_bases(
    compiled: CompiledIncidentState, views: Sequence[str]
) -> dict[str, dict[str, str]]:
    """The compiled view bases plus those of the requested lab-loss and
    source-status views."""
    bases = dict(compiled.view_bases)
    pooled = bases.get("pooled")
    if pooled is not None:
        for view in views:
            if (
                view.startswith("lab_loss::")
                and view.removeprefix("lab_loss::")
                in compiled.declared_view_ids["lab_loss"]
            ):
                bases[view] = {**pooled, "accounting_standing": LAB_LOSS_BASIS}
    for view in views:
        scoped = source_status_view(view)
        if scoped is None:
            continue
        status, measure = scoped
        basis = compiled.source_status_bases.get(status)
        if basis is None:
            continue
        if measure.startswith("lab_loss::"):
            if (
                measure.removeprefix("lab_loss::")
                not in compiled.declared_view_ids["lab_loss"]
            ):
                continue
            basis = {**basis, "accounting_standing": LAB_LOSS_BASIS}
        bases[view] = {**basis, "source_public_status": status}
    return bases


_DECLARED_VIEW_IDENTIFIERS: dict[
    int, tuple[weakref.ref[RunSetup], Mapping[str, frozenset[str]]]
] = {}


def _setup_view_identifiers(setup: RunSetup) -> Mapping[str, frozenset[str]]:
    """``declared_view_identifiers`` once per setup object.

    Every compiled state of a setup declares the same identifiers, and a
    setup cannot change once constructed, so one read of its laws serves every
    state and arm compiled from it."""
    key = id(setup)
    cached = _DECLARED_VIEW_IDENTIFIERS.get(key)
    if cached is not None and cached[0]() is setup:
        return cached[1]
    value = MappingProxyType(declared_view_identifiers(setup))

    def forget(_: object, key: int = key) -> None:
        """Drop the setup's entry once the setup is collected."""
        _DECLARED_VIEW_IDENTIFIERS.pop(key, None)

    _DECLARED_VIEW_IDENTIFIERS[key] = (weakref.ref(setup, forget), value)
    return value


def declared_view_identifiers(setup: RunSetup) -> dict[str, frozenset[str]]:
    """Bearer, contributor, attribution, lab, scenario and risk-unit IDs.

    Labs come from the scope's lab entities and scenarios from populations;
    the other categories come from laws in every joint state and alternative
    override. Laws are read as their plain encoding, so an alternative's
    stored overrides are read one arm at a time without building its models.
    """
    identifiers: dict[str, set[str]] = {
        "bearer": set(),
        "contributor": set(),
        "attribution": set(),
        "lab_loss": {
            entity.entity_id for entity in setup.scope.entities if entity.kind == "lab"
        },
        "scenario": {population.scenario_id for population in setup.scope.populations},
        "risk_unit": set(),
    }

    def declare(law: Mapping[str, Any]) -> None:
        """Add one encoded law's origin and its components' bearers,
        contributors and attributed providers."""
        identifiers["risk_unit"].add(law["origin_id"])
        for component in law["kernel"]["outcome"].get("components", ()):
            if component.get("bearer_id") is not None:
                identifiers["bearer"].add(component["bearer_id"])
            identifiers["contributor"].update(component.get("contributor_ids") or ())
            identifiers["attribution"].update(
                component.get("attribution_weights") or ()
            )

    for state in setup.joint_states:
        for law in state.laws:
            declare(law.model_dump(mode="json"))
    for alternative_id in setup.overrides.arms():
        for override in setup.overrides.inline(alternative_id):
            declare(override["law"])
    return {category: frozenset(values) for category, values in identifiers.items()}


def _component_lower_bounds(
    components: Sequence[ComponentAmountLaw],
) -> list[tuple[float, bool]]:
    """The lower support of each independent amount among ``components``,
    and whether it is an atom (``component_amount_lower_support``).

    Components that share one severity law, rank group and pre-cap multiplier
    are one draw split by shares, so they count as one amount with their
    shares summed. A law with negative reachable support is refused.
    """
    if not components:
        return []
    grouped = {}
    independent = []
    for component in components:
        if component.severity is None or component.rank_group_id is None:
            independent.append(component)
            continue
        key = (
            component.severity.model_dump_json(),
            component.rank_group_id,
            component.multiplier,
        )
        grouped.setdefault(key, []).append(component)
    # Sum shares before scaling one shared lower bound; separate products can
    # round a conserving partition below its exact qualifying floor.
    independent.extend(
        values[0].model_copy(
            update={
                "post_multiplier": math.fsum(value.post_multiplier for value in values)
            }
        )
        for values in grouped.values()
    )
    return [component_amount_lower_support(component) for component in independent]


def _terminal_member_support(
    member: JointMarkOutcome, origin_id: str
) -> tuple[float, bool]:
    """The least total loss a member can have, and whether it is an atom.

    It is the sum of the components' lower supports, or the identified gross
    total where the composition is incomplete or the overlap unresolved;
    without a total such a member's support is unidentified and refused.
    """
    bounds = _component_lower_bounds(member.components)
    if not member.composition_complete or not member.overlap_resolved:
        if member.identified_gross_total is None:
            raise ValueError(
                f"{origin_id}: qualifying terminal-total support is unidentified because member composition or overlap is unresolved"
            )
        return member.identified_gross_total, True
    return math.fsum(lower for lower, _ in bounds), all(atom for _, atom in bounds)


def _assert_terminal_threshold(
    population: Population, support: tuple[float, bool], origin_id: str
) -> None:
    """Refuse a member total whose lower ``support`` contradicts the
    population's qualifying threshold: one below it, or an atom on it where
    the comparison is strict (``gt``)."""
    if population.threshold is None:
        return
    lower, atom = support
    threshold = population.threshold
    if lower < threshold or (
        lower == threshold and population.threshold_comparator == "gt" and atom
    ):
        comparator = ">" if population.threshold_comparator == "gt" else ">="
        raise ValueError(
            f"{origin_id}: surviving terminal-total support contradicts qualification {comparator} {threshold:g}; lower support is {lower:g}"
            + (" with an atom" if atom else " without a lower atom")
        )


def _validate_terminal_threshold(
    law: IncidentLaw, compiled: CompiledIncident, population: Population
) -> None:
    """Check the qualifying threshold and each component's lower support."""
    if compiled.annual_rate == 0:
        return
    outcome = compiled.kernel.outcome
    if population.threshold is None:
        _component_lower_bounds(outcome.components)
    else:
        _assert_terminal_threshold(
            population, _terminal_member_support(outcome, law.origin_id), law.origin_id
        )


def _validate_report_populations(
    setup: RunSetup,
    state: JointState,
    law: IncidentLaw,
    compiled: CompiledIncident,
    unavailable_views: dict[str, str],
) -> tuple[dict[tuple[str, str], ReportPopulationBinding], set[str], set[str]]:
    """Check the report populations a law's components and members name.

    A loss may be reported under another scenario's population only where
    that population is the law's own, an alias of it (the same definition
    under another ID) or bound to it by a ``ReportPopulationBinding``, and
    only on the same currency, monetary basis, accounting standing and units.
    A target with its own threshold is checked against the member's support.
    A member whose identified gross does not say how it divides among several
    candidate populations leaves those scenarios' views unavailable, which is
    recorded in ``unavailable_views`` in place.

    Returns the bindings the law used, by source and target scenario, the
    candidate populations left unresolved, and every target the law asserts.
    """
    populations = {row.scenario_id: row for row in setup.scope.populations}
    source = populations[law.scenario_id]
    bindings = {
        (row.source_scenario_id, row.target_scenario_id): row
        for row in setup.scope.report_population_bindings
    }
    structural_zero = {
        row.scenario_id
        for row in state.absent_populations
        if row.disposition == "structural_zero"
    }
    consumed = {}
    unresolved_candidates: set[str] = set()
    asserted_targets: set[str] = set()

    def bind(target_id: str) -> Population:
        """A target other than the origin or an alias needs a binding and matching bases."""
        asserted_targets.add(target_id)
        target = populations[target_id]
        if target_id == law.scenario_id:
            return target
        if target_id in structural_zero:
            raise ValueError(
                "a positive-support report tag contradicts a structural-zero population"
            )
        for basis_field in ("currency", "monetary_basis", "accounting_standing"):
            if getattr(source, basis_field) != getattr(target, basis_field):
                raise ValueError(
                    f"report population {target_id!r} has incompatible {basis_field}; a report label cannot convert a scientific basis"
                )
        alias = source.model_dump(exclude={"scenario_id"}) == target.model_dump(
            exclude={"scenario_id"}
        )
        if alias:
            return target
        binding = bindings.get((law.scenario_id, target_id))
        if binding is None:
            raise ValueError(
                f"report population {target_id!r} requires an explicit same-terminal-members scientific binding"
            )
        if any(
            getattr(source, field) != getattr(target, field)
            for field in ("initiating_unit", "terminal_unit", "severity_unit")
        ):
            raise ValueError(
                "same-terminal-members report bindings cannot convert initiating, terminal or severity units"
            )
        consumed[(law.scenario_id, target_id)] = binding
        return target

    if compiled.annual_rate == 0:
        return consumed, unresolved_candidates, asserted_targets
    member = compiled.kernel.outcome
    candidates = set(member.scenario_ids)
    ambiguous_fallback = (
        not member.composition_complete
        and member.identified_gross_total is not None
        and len(candidates) > 1
    )
    if ambiguous_fallback:
        unresolved_candidates.update(candidates)
        # Unidentified allocation does not make the unique gross unknown.
        for candidate in candidates:
            unavailable_views.setdefault(
                f"scenario::{candidate}",
                "Identified unique gross does not identify its allocation among the declared candidate populations.",
            )
    targets = set() if ambiguous_fallback else candidates
    for component in member.components:
        if component.scenario_ids:
            targets.update(component.scenario_ids)
        elif not ambiguous_fallback:
            targets.update(member.scenario_ids or (law.scenario_id,))
    for target_id in targets:
        target = bind(target_id)
        if target.threshold is not None:
            _assert_terminal_threshold(
                target,
                _terminal_member_support(member, law.origin_id),
                law.origin_id,
            )
    return consumed, unresolved_candidates, asserted_targets


def _state(setup: RunSetup, state_id: str) -> JointState:
    """The setup's joint state of that ID; an unknown ID is refused."""
    try:
        return next(row for row in setup.joint_states if row.state_id == state_id)
    except StopIteration as exc:
        raise ValueError(f"unknown joint state {state_id!r}") from exc


def _law_projection(law: IncidentLaw) -> dict[str, object]:
    """The law's encoding without its evidence IDs and its components'
    report labels, which change no result: what the law digest reads."""
    payload = law.model_dump(mode="json", exclude={"evidence_ids"})
    for component in payload["kernel"]["outcome"]["components"]:
        component.pop("report_labels", None)
    return payload


@dataclass(frozen=True, slots=True)
class _CheckedState:
    """One joint state's laws compiled and checked under one arm, before its
    identity digests and view bases are worked out."""

    state: JointState
    laws: Mapping[str, IncidentLaw]
    paths: Mapping[str, EntityPath]
    populations: Mapping[str, Population]
    selected: list[Population]
    unavailable_views: dict[str, str]
    pooled_reasons: list[str]
    view_bases: dict[str, dict[str, str]]
    incidents: tuple[CompiledIncident, ...]
    consumed_bindings: dict
    unresolved_candidates: set[str]
    asserted_targets: set[str]


def check_incident_state(
    setup: RunSetup,
    state_id: str,
    alternative_id: str = "reference",
) -> None:
    """Refuse a joint state ``compile_incident_state`` would refuse, without
    compiling the rest of it.

    Every refusal comes from compiling each law along its entity's path and
    checking its qualifying support and report populations. The identity
    digests and view bases that follow refuse nothing, and a caller that only
    asks whether a law is admitted (``contextual_node.admit_node``) has no
    use for them.
    """
    _checked_state(setup, state_id, alternative_id)


def _checked_state(
    setup: RunSetup, state_id: str, alternative_id: str
) -> _CheckedState:
    """Compile each law of a joint state under one arm and check it.

    An alternative's overrides take the place of the state's laws. A
    numerical refinement may change neither the laws nor
    the state weights. Each law is checked at its entity path and against its population's threshold
    and its report populations.
    """
    state = _state(setup, state_id)
    alternatives = {row.alternative_id: row for row in setup.alternatives}
    if alternative_id != "reference" and alternative_id not in alternatives:
        raise ValueError(f"unknown study alternative {alternative_id!r}")
    laws = {row.origin_id: row for row in state.laws}
    if alternative_id != "reference":
        alternative = alternatives[alternative_id]
        base_weights = {row.state_id: row.weight for row in setup.joint_states}
        changed_weights = alternative.state_weights is not None and any(
            alternative.state_weights.get(key, 0) != weight
            for key, weight in base_weights.items()
        )
        if alternative.purpose == "numerical_refinement" and (
            alternative_id in setup.overrides.arms() or changed_weights
        ):
            raise ValueError(
                "numerical refinement cannot mutate a scientific incident law or mixture weights"
            )
        laws.update(
            {
                law.origin_id: law
                for law in setup.overrides.laws(alternative_id, state_id)
            }
        )
    paths = {row.entity_id: row for row in state.entity_paths}
    populations = {row.scenario_id: row for row in setup.scope.populations}
    selected = [populations[row.scenario_id] for row in laws.values()]
    unavailable_views = {
        f"scenario::{row.scenario_id}": row.reason
        for row in state.absent_populations
        if row.disposition == "unavailable"
    }
    pooled_reasons = []
    if unavailable_views:
        pooled_reasons.append(
            "Pooled views include unquantified populations: "
            + "; ".join(
                f"{key}: {reason}" for key, reason in sorted(unavailable_views.items())
            )
        )
    view_bases = {
        f"scenario::{population.scenario_id}": {
            "currency": population.currency,
            "monetary_basis": population.monetary_basis,
            "accounting_standing": population.accounting_standing,
            "severity_unit": population.severity_unit,
        }
        for population in setup.scope.populations
    }
    for law in laws.values():
        if law.anchor_score is None or law.reference_annual_rate == 0:
            continue
        path = paths[law.entity_id]
        # The final knot of a step path has no duration in the study year.
        knots = path.knots if path.interpolation == "linear" else path.knots[:-1]
        if any(knot.value != law.anchor_score for knot in knots):
            raise ValueError("local incident law is outside its anchor score")
    incidents = tuple(CompiledIncident.from_law(laws[key]) for key in sorted(laws))
    unavailable_lab_losses: dict[str, list[str]] = {}
    for incident in incidents:
        if incident.annual_rate > 0:
            for lab_id, reason in laws[
                incident.origin_id
            ].unavailable_lab_losses.items():
                unavailable_lab_losses.setdefault(lab_id, []).append(
                    f"{incident.scenario_id}: {reason}"
                )
    unavailable_views.update(
        {
            f"lab_loss::{lab_id}": "; ".join(dict.fromkeys(reasons))
            for lab_id, reasons in unavailable_lab_losses.items()
        }
    )
    consumed_bindings = {}
    unresolved_candidates: set[str] = set()
    asserted_targets: set[str] = set()
    for incident in incidents:
        _validate_terminal_threshold(
            laws[incident.origin_id], incident, populations[incident.scenario_id]
        )
        bindings, candidates, asserted = _validate_report_populations(
            setup, state, laws[incident.origin_id], incident, unavailable_views
        )
        consumed_bindings.update(bindings)
        unresolved_candidates.update(candidates)
        asserted_targets.update(asserted)
    return _CheckedState(
        state=state,
        laws=laws,
        paths=paths,
        populations=populations,
        selected=selected,
        unavailable_views=unavailable_views,
        pooled_reasons=pooled_reasons,
        view_bases=view_bases,
        incidents=incidents,
        consumed_bindings=consumed_bindings,
        unresolved_candidates=unresolved_candidates,
        asserted_targets=asserted_targets,
    )


def compile_incident_state(
    setup: RunSetup,
    state_id: str,
    alternative_id: str = "reference",
) -> CompiledIncidentState:
    """Compile one joint state under the reference law or one alternative.

    The state is one point of sparse joint support, compiled as authored; no
    product (independence) weights are imposed. Reduction applies the
    joint-state weights.
    """
    checked = _checked_state(setup, state_id, alternative_id)
    state, laws, paths = (
        checked.state,
        checked.laws,
        checked.paths,
    )
    populations, selected = checked.populations, checked.selected
    unavailable_views, pooled_reasons = (
        checked.unavailable_views,
        checked.pooled_reasons,
    )
    view_bases, incidents = checked.view_bases, checked.incidents
    consumed_bindings = checked.consumed_bindings
    unresolved_candidates = checked.unresolved_candidates
    asserted_targets = checked.asserted_targets
    positive_origins = {
        incident.scenario_id for incident in incidents if incident.annual_rate > 0
    }
    pure_candidates = unresolved_candidates - positive_origins - asserted_targets
    basis_populations = [
        population
        for population in setup.scope.populations
        if population.scenario_id not in pure_candidates
    ]
    pooled_basis_unavailable_reasons = []
    if (
        len({row.currency for row in basis_populations}) != 1
        or len({row.monetary_basis for row in basis_populations}) != 1
    ):
        pooled_basis_unavailable_reasons.append(
            "Pooled views require one explicit currency and monetary basis; only separately scoped scenario views are available."
        )
    if len({row.accounting_standing for row in basis_populations}) != 1:
        pooled_basis_unavailable_reasons.append(
            "Pooled views require the same accounting standing; only separately scoped scenario views are available."
        )
    if not pooled_basis_unavailable_reasons:
        representative = view_bases[f"scenario::{basis_populations[0].scenario_id}"]
        view_bases["pooled"] = {
            key: value
            for key, value in representative.items()
            if key != "severity_unit"
        }
    else:
        pooled_reasons = pooled_basis_unavailable_reasons + pooled_reasons
    if pooled_reasons:
        unavailable_views["pooled"] = " ".join(pooled_reasons)
    source_status_bases = {}
    source_status_unavailable = {}
    lab_ids = [
        entity.entity_id for entity in setup.scope.entities if entity.kind == "lab"
    ]
    unknown_status = [
        incident.origin_id
        for incident in incidents
        if incident.annual_rate > 0 and incident.source_public_status is None
    ]
    for status in ("public", "not_yet_public"):
        scoped_scenarios = {
            incident.scenario_id
            for incident in incidents
            if incident.annual_rate > 0 and incident.source_public_status == status
        }
        candidates = [
            population
            for population in basis_populations
            if population.scenario_id in scoped_scenarios
        ] or basis_populations
        scoped_bases = [
            {
                key: value
                for key, value in view_bases[
                    f"scenario::{population.scenario_id}"
                ].items()
                if key != "severity_unit"
            }
            for population in candidates
        ]
        reasons = []
        if scoped_bases and all(basis == scoped_bases[0] for basis in scoped_bases):
            source_status_bases[status] = scoped_bases[0]
        else:
            reasons.append(
                "Source-status views require a common currency, monetary basis and accounting standing."
            )
        if unknown_status:
            reasons.append(
                "Positive-rate incidents have unknown source-model public status: "
                + ", ".join(unknown_status)
            )
        for absence in state.absent_populations:
            if absence.disposition == "unavailable":
                reasons.append(f"{absence.scenario_id}: {absence.reason}")
        if reasons:
            for measure in ("welfare", *(f"lab_loss::{lab}" for lab in lab_ids)):
                source_status_unavailable[f"source_status::{status}::{measure}"] = (
                    "; ".join(reasons)
                )
        for incident in incidents:
            if incident.annual_rate > 0 and incident.source_public_status == status:
                for lab, reason in laws[
                    incident.origin_id
                ].unavailable_lab_losses.items():
                    source_status_unavailable[
                        f"source_status::{status}::lab_loss::{lab}"
                    ] = f"{incident.scenario_id}: {reason}"
    consumed_laws = [_law_projection(laws[key]) for key in sorted(laws)]
    mathematical = {
        "laws": consumed_laws,
        "entity_paths": [
            paths[key].model_dump(mode="json")
            for key in sorted({law.entity_id for law in laws.values()})
        ],
        "contracts": [row.model_dump(mode="json") for row in setup.contracts],
        "physical_factor_state": state.physical_factor_state,
        "population_absences": [
            row.model_dump(mode="json") for row in state.absent_populations
        ],
    }
    law_sha256 = canonical_json_sha256(mathematical)
    roster = {entity.entity_id: entity for entity in setup.scope.entities}
    selected_entities = {law.entity_id for law in laws.values()} | {
        law.deployment_id for law in laws.values() if law.deployment_id is not None
    }
    while True:
        closure = selected_entities | {
            related
            for key in selected_entities
            for related in roster[key].related_entity_ids
        }
        if closure == selected_entities:
            break
        selected_entities = closure
    conditional_key = canonical_json_sha256(
        {
            "law_sha256": law_sha256,
            "report_population_bindings": [
                row.model_dump(mode="json")
                for _, row in sorted(consumed_bindings.items())
            ],
            "populations": [
                populations[key].model_dump(mode="json") for key in sorted(populations)
            ],
            "entities": [
                entity.scientific_projection()
                for entity in setup.scope.entities
                if entity.entity_id in selected_entities
            ],
            "period_start": setup.scope.period_start.isoformat(),
            "period_end": setup.scope.period_end.isoformat(),
            "capability_scales": [
                row.model_dump(mode="json")
                for row in setup.scope.capability_scales
                if row.scale_id in {path.scale_id for path in state.entity_paths}
            ],
            "deployments": [
                row.model_dump(mode="json")
                for row in setup.scope.deployments
                if row.deployment_id
                in {
                    deployment
                    for population in selected
                    for deployment in population.deployment_ids
                }
                | {
                    law.deployment_id
                    for law in laws.values()
                    if law.deployment_id is not None
                }
            ],
            "independence_assumptions": setup.assumptions.independence,
        }
    )
    selected_evidence = {key for law in laws.values() for key in law.evidence_ids}
    evidence_sha256 = canonical_json_sha256(
        [
            row.model_dump(mode="json")
            for row in setup.evidence.records
            if row.evidence_id in selected_evidence
        ]
    )
    audit: tuple[dict[str, object], ...] = tuple(
        {
            "origin_id": incident.origin_id,
            "integrated_annual_rate": incident.annual_rate,
        }
        for incident in incidents
    )
    return CompiledIncidentState(
        state_id,
        state.epistemic_group_id,
        state.rank_stream_id or state_id,
        alternative_id,
        conditional_key,
        law_sha256,
        evidence_sha256,
        incidents,
        audit,
        setup.contracts,
        _setup_view_identifiers(setup),
        view_bases,
        unavailable_views,
        source_status_bases,
        source_status_unavailable,
    )
