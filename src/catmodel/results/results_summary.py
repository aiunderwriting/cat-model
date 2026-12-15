"""A readable Markdown and CSV summary of one results file.

The summary only reads ``results.json`` and the diagnostics file beside it,
which holds the exhibits; it never recomputes a statistic, and a table that
adds reported values up says so. Every number keeps its status: an unavailable
or not-requested value is a dash with its reason, never a zero, and a withheld
statistic reads ``withheld`` in place of its value and of its numerical
interval, wherever a table shows it. A withheld value is in ``summary.csv``
and the results file, with its status and reason. The 1-in-N losses, the
occurrence statistics, VaR and TVaR are labelled illustrative.

The summary opens with the result's evidence basis
(``result_disclosures.evidence_basis``): whether its numbers rest on
stipulated inputs, synthetic answers or LLM-elicited judgments. Every table
carries the basis again as a one-line caption, so a table copied or
screenshotted alone still says what it rests on, and every ``summary.csv``
row names it.
"""

import csv
import io
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from catmodel.contracts.contextual_risk import ContextualRiskInstrument
from catmodel.contracts.incident import counts_lab_loss
from catmodel.output_paths import require_new_evidence_output
from catmodel.results.plausibility import (
    LARGE_INCIDENT_STATISTICS,
    LargeIncidentTable,
    large_incident_table,
)
from catmodel.results.respondent_sampling import NOISE_Z
from catmodel.results.result_disclosures import (
    HYPOTHETICAL_LAB_ANCHOR,
    LIMITATIONS_DOCUMENT,
    LLM_JUDGMENT_ANCHOR,
    SELECTED_POPULATIONS_ANCHOR,
    evidence_basis,
    grouped_limitations,
)
from catmodel.results.results_file import load_results, require_exhibits
from catmodel.results.scenario_contributions import view_reason
from catmodel.scenarios.coverage_register import COVERAGE_REGISTER_RELATIVE_PATH
from catmodel.setup.contextual_node import LAB_LOSS_TAIL_LIMITATION

# Return periods of the aggregate (AEP) and occurrence (OEP) rows.
RETURN_PERIODS = (10, 100, 200, 250)
# summary.csv: one row per reported value or label
# (docs/setup-run-results.md#readable-summary).
CSV_FIELDS = (
    "basis",
    "section",
    "subject",
    "view",
    "statistic",
    "level",
    "value",
    "unit",
    "label",
    "status",
    "reason",
)
# The units of values that are not amounts of money.
_UNITS = {
    "annual_probability_positive": "probability",
    "probability_at_least_one_large": "probability",
    "stated_large_count": "count",
    "pooled_large_count": "count",
    "modelled_large_count": "count",
    "modelled_very_large_count": "count",
    "share_of_total": "share",
    "gross_eal_share_at_or_above_large": "share",
    "excluded_share": "share",
    "largest_respondent_share": "share",
    "respondents": "count",
    "cases_asked": "count",
    "answers_replaced": "count",
    "cases_pooled": "count",
    "cases_not_pooled": "count",
    "share_of_world_output": "share",
    "relative_change": "ratio",
    "implied_to_direct_ratio": "ratio",
    "sampling_z": "z",
    "tvar_coefficient": "coefficient",
    "years_beyond_var": "count",
    "exhausted_calls": "count",
    "attempts": "count",
    "samples": "count",
    "excluded_samples": "count",
    "lacking_samples": "count",
    "lab_loss_unavailable_cases": "count",
    "lab_loss_left_out_samples": "count",
    "lacking_share": "share",
    "pool_share": "share",
    "scenarios_answered_by_one_model": "count",
    "expected_annual_count": "count",
}
# Statistics whose result is a label rather than a value.
_LABELS = frozenset(
    {
        "control_arm",
        "eal_tail_coherence",
        "indicator",
        "view_coverage",
        "sensitivity_family_coverage",
        "scenario_coverage",
    }
)
# Each coverage table's identifier field, CSV statistic and label in the gaps.
_COVERAGE = {
    "views": ("view", "view_coverage", "View"),
    "sensitivity_families": (
        "family_id",
        "sensitivity_family_coverage",
        "Sensitivity family",
    ),
    "scenarios": ("scenario_id", "scenario_coverage", "Scenario"),
}
# The collection's follow-up calls, as the summary names them.
_FOLLOW_UPS = {
    "severity_retry": "Large-loss coherence retry",
    "chain_guardrail": "Chain guardrail retry",
    "eal_crosscheck": "Leaf EAL cross-check",
}
# The frequency-estimate arms that show the taxonomy parents' pools: the pooled
# leaf counts before any pool, the run's own and every category answer at
# weight one, by the summary.csv statistic each fills.
_POOL_ARMS = {
    "expected_annual_loss_before": "before_hierarchy",
    "expected_annual_loss_after": "final",
    "expected_annual_loss_parents_only": "hierarchy_parents_only",
}
# The pooled annual-loss views that stand in for the headline's two peer
# measures where a plan requests neither, with the measure each gives.
_AGGREGATE_MEASURES = (
    ("Gross component loss", "gross"),
    ("All transfers cancelled", "net_resource_cost"),
    ("Insured payment", "financial"),
)
_DASH = "—"
# What a table shows for a withheld statistic, in place of its value: the
# simulation cannot support the value, so the summary does not print it.
_WITHHELD = "withheld"
_COEFFICIENT_BASES = {
    "regression": "regression",
    "infinite_variance": "infinite variance",
    "no_exact_mean": "no exact mean",
}
_LAB_DEFINITIONS = (
    ContextualRiskInstrument.model_fields["lab_compensation_definition"].default,
    ContextualRiskInstrument.model_fields[
        "lab_annual_business_loss_definition"
    ].default,
)
# Each risk domain's display name. The codes are those of
# ``catmodel.scenarios.taxonomy_registry``, and each name says what
# contracts/scenarios/hierarchy-contract.yaml puts in the domain.
DOMAIN_NAMES = {
    # System compromise, fraud, AI systems hijacked or tampered with, and
    # theft of or attacks on the model and its service.
    "cyber": "Cyber and fraud",
    # Erroneous automated decisions, erroneous output a person relies on and
    # harm to a person from engaging with the model.
    "eo": "Erroneous outputs and harm to users",
    "cbrn": "CBRN weapons",
    # An agent's actions for its deployer that depart from intent, and AI
    # controlling physical equipment.
    "agent": "Agent and physical-control failures",
    # A model that escapes or subverts its developer's control.
    "loss_of_control": "Loss of developer control",
    # An attacker manipulating beliefs or decisions with the model's help.
    "influence": "Influence operations",
    # Outages and other operational failures of the provider's service.
    "svc": "Service failures",
    # Designation, enforcement and private claims over the provider's conduct.
    "regulatory": "Regulatory and legal action",
}


def _estimator(estimator: Mapping[str, Any] | None) -> str:
    """A TVaR's control-variate coefficient and its basis, or a dash."""
    if not estimator:
        return _DASH
    coefficient = _number(estimator.get("coefficient"))
    basis = _COEFFICIENT_BASES.get(str(estimator.get("coefficient_basis")))
    if coefficient is None or basis is None:
        return _DASH
    return f"{coefficient:.3g} ({basis})"


def _number(value: object) -> float | None:
    if (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    ):
        return float(value)
    return None


def _significant(number: float, digits: int) -> str:
    """``number`` rounded to ``digits`` significant figures and written out:
    440 at two figures, where the ``g`` format alone would give 4.4e+02."""
    return f"{float(f'{number:.{digits - 1}e}'):,.15g}"


def _money(value: object, status: str = "available", digits: int = 3) -> str:
    """An amount to ``digits`` significant figures. The tables use three; the
    headline uses two, which is as much as its figures can bear."""
    if status == "withheld":
        return _WITHHELD
    number = _number(value)
    if number is None or status in {"unavailable", "not_requested"}:
        return _DASH
    for scale, suffix in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(number) >= scale:
            return f"{_significant(number / scale, digits)}{suffix}"
    return _significant(number, digits)


def _share(value: object) -> str:
    number = _number(value)
    return _DASH if number is None else f"{100 * number:.1f}%"


def _names(names: Sequence[str]) -> str:
    return ", ".join(f"`{name}`" for name in names)


def _counted(count: int, one: str, many: str) -> str:
    """``count`` followed by the wording that agrees with it in number."""
    return f"{count} {one if count == 1 else many}"


def _at_least(text: str, bound: bool) -> str:
    """A cell's value, marked as a lower bound where the sum it shows leaves
    out some of its group's scenarios; a dash stays a dash."""
    return f"at least {text}" if bound and text != _DASH else text


def _large_incident_share(
    row: Mapping[str, Any] | None,
) -> tuple[float | None, str | None]:
    """A large-loss anchor row's share of expected gross loss from incidents
    at or above the large-loss level, or the reason it has none."""
    if row is None:
        return None, "The scenario has no large-loss anchor."
    if row["status"] == "inapplicable":
        return None, "No scenario has a large-loss anchor."
    if row["status"] != "available":
        return None, "; ".join(row["reasons"])
    share = _number(row["gross_eal_share_at_or_above_large"])
    if share is not None:
        return share, None
    return None, (
        "; ".join(row["gross_eal_share_withheld_reasons"])
        or "The expected gross loss is zero or unavailable."
    )


def _percent(value: object) -> str:
    number = _number(value)
    return _DASH if number is None else f"{100 * number:.3g}%"


def _signed_percent(value: object) -> str:
    number = _number(value)
    return _DASH if number is None else f"{100 * number:+.3g}%"


def _ratio(value: object) -> str:
    number = _number(value)
    return _DASH if number is None else f"{number:.3g}×"


@dataclass(frozen=True)
class _LeafEal:
    """A leaf's three EAL figures and its cross-check cases: the respondent's
    direct judgment, what its count and severity answers imply and the run's,
    with how many cases were asked and how many stayed apart."""

    node_id: str
    direct: float | None
    implied: float | None
    run: float | None
    cases: int
    asked: int
    apart: int


def _quotient(numerator: float | None, denominator: float | None) -> float | None:
    """One figure over another; None where either is unknown or the second
    is zero."""
    if numerator is None or denominator is None or denominator == 0:
        return None
    return numerator / denominator


def _distance(ratio: float | None) -> float:
    """How far a ratio lies from one, in either direction; an unknown or
    nonpositive ratio sorts last."""
    return abs(math.log(ratio)) if ratio is not None and ratio > 0 else -1.0


def _total(values: Sequence[float | None]) -> float | None:
    """The sum of the values; None where one is unknown."""
    known = [value for value in values if value is not None]
    return math.fsum(known) if len(known) == len(values) else None


def _count(value: object) -> str:
    """An expected annual count, which can be far below one."""
    number = _number(value)
    return _DASH if number is None else f"{number:.3g}"


# The large-loss anchor exhibit's analytic EAL alternatives and their headings.
_ANCHOR_ALTERNATIVES = (
    ("anchor_ignored", "Anchor ignored"),
    ("anchor_lower", "Anchor odds lower"),
    ("anchor_higher", "Anchor odds higher"),
    ("two_anchor", "Two-anchor tail"),
)


def _probability(value: object, status: str = "available") -> str:
    if status == "withheld":
        return _WITHHELD
    number = _number(value)
    if number is None or status in {"unavailable", "not_requested"}:
        return _DASH
    return f"{number:.4g}"


def _tail_estimate(value: object, interval: object, status: str) -> str:
    """The estimate and interval share a status. Suppress both together."""
    estimate = _money(value, status)
    if status != "available":
        return estimate
    if not isinstance(interval, Sequence) or len(interval) != 2:
        return f"{estimate} ({_DASH})"
    return f"{estimate} ({_money(interval[0])}–{_money(interval[1])})"


def _withholding(reason: str) -> tuple[str, str]:
    """Separate the common gate reason from the figure for one statistic.

    The results file records reasons as prose. Keep unrecognised reasons
    verbatim rather than inferring why the gate withheld a statistic.
    """
    support = re.fullmatch(
        r"Unconverged at (\d+) years per state: the sparsest of (\d+) batches has (\d+) years "
        r"at or above the VaR, and a converged statistic needs at least (\d+) in each\.",
        reason,
    )
    if support:
        years, batches, count, minimum = support.groups()
        return (
            f"Fewest years at or above VaR in {batches} batches ({years} years per state, minimum {minimum} per batch)",
            count,
        )
    width = re.fullmatch(
        r"Unconverged at (\d+) years per state: its 95% batch-means half-width is (\S+) "
        r"of the estimate, above the (\S+) tolerance\.",
        reason,
    )
    if width:
        years, actual, limit = width.groups()
        return (
            f"95% batch-means half-width exceeds {limit} ({years} years per state)",
            actual,
        )
    return reason, ""


def _sampling_z(value: object, noise: float) -> str:
    """A change's sampling z, marked within noise below ``noise``."""
    number = _number(value)
    if number is None:
        return _DASH
    return f"{number:.2f}" + (" (within noise)" if abs(number) < noise else "")


def _level(return_period: int) -> str:
    return str(round(1 - 1 / return_period, 6))


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return lines


def _group_rows(rows: Sequence[Sequence[str]]) -> list[list[str]]:
    """List views or arms together when all their displayed cells agree."""
    groups: dict[tuple[str, ...], list[str]] = {}
    for name, *cells in rows:
        groups.setdefault(tuple(cells), []).append(name)
    return [[", ".join(names), *cells] for cells, names in groups.items()]


def _date(instant: str) -> str:
    """An ISO instant, as its date when it is midnight UTC."""
    return instant.removesuffix("T00:00:00Z")


def _variant_unanswered(unanswered: Mapping[str, Any] | None) -> str:
    """What a variant study's line says of the scenarios a model does not
    answer in it: each pair with what makes it one, and whether the variant
    differs from its matched control in them."""
    if not unanswered:
        return ""

    def reason(pair: Mapping[str, Any]) -> str:
        lacking = f"{pair['lacking_samples']} of {pair['samples']} samples lack it ({_share(pair['lacking_share'])})"
        return {
            "own": f"in the variant alone, where {lacking}",
            "own_and_headline": f"in the variant, where {lacking}, and in the headline",
            "headline": f"following the headline; in the variant {lacking}",
        }[pair["basis"]]

    matched = unanswered["matched_control"]
    differences = []
    if matched["pairs_not_in_headline"]:
        differences.append(
            f"pairs that the headline answers: {matched['pairs_not_in_headline']} of {len(unanswered['pairs'])}"
        )
    if matched["donors_not_headline"]:
        differences.append(
            f"donors other than the headline's, for the pairs of both studies: {matched['donors_not_headline']} of {matched['donors']}"
        )
    return (
        " In the variant study "
        + "; ".join(
            f"`{pair['model_id']}` does not answer `{pair['scenario_id']}` ({reason(pair)})"
            for pair in unanswered["pairs"]
        )
        + ". A variant leaves a model out of every scenario it does not answer in the headline and gives a borrowing sample its headline donor at the same node where it can. "
        + (
            "The variant and its matched control differ in which models answer a scenario or in whose answers a sample borrows ("
            + "; ".join(differences)
            + "), so the variant's effect also carries that difference."
            if matched["differs"]
            else "Here every pair and every donor is the headline's, so the variant and its matched control take each scenario from the same models and each borrowed case from the same sample."
        )
    )


class SummaryLink(StrEnum):
    """Headings the summary cites in the repository documentation."""

    SUMMARY = "docs/setup-run-results.md#readable-summary"
    COMPARISONS = "docs/setup-run-results.md#contextual-comparisons"
    SCENARIOS = "methodology.md#scenario-contributions"
    POOLING = "methodology.md#pooling-and-parameter-uncertainty"
    QUADRATURE = "methodology.md#trajectory-quadrature"
    INTERVALS = "methodology.md#numerical-execution-and-outputs"
    DEPENDENCE = "methodology.md#dependence-and-capability-mixture"
    SEVERITY = "methodology.md#conditional-severity"
    TIERS = "docs/taxonomy.md#severity-tiers"
    CURVES = "docs/research-results.md#curves-and-uncertainty"
    GLOSSARY = "docs/glossary.md#terms"
    SAMPLING = "assumptions.md#num-respondent-sampling"
    UNANSWERED = "assumptions.md#pool-unanswered-scenarios"
    EXCLUSIONS = "assumptions.md#pool-excluded-samples"
    FLAGS = "assumptions.md#num-plausibility"
    BUSINESS_LOSS = "assumptions.md#acc-lab-annual-business-loss"


class _Summary:
    def __init__(self, report: Mapping[str, Any]) -> None:
        self.report = report
        self.reference = report["analysis_spec"]["reference_arm"]
        # Replay may use a different revision from the original simulation.
        reducer = report["analysis_spec"].get("reducer_provenance") or {}
        commit = reducer.get("commit") if reducer.get("tree_state") == "clean" else None
        self.repo = (
            f"https://github.com/aiunderwriting/cat-model/blob/{commit or 'main'}"
        )
        arm = report["arms"][self.reference]
        self.metrics: Mapping[str, Any] = arm.get("metrics", {})
        # The header requires the study; a section rendered alone does not.
        self.study: Mapping[str, Any] = report.get("study") or {}
        currencies = {row["currency"] for row in self.study.get("monetary_bases", ())}
        self.currency = currencies.pop() if len(currencies) == 1 else None
        self.lines: list[str] = []
        self.rows: list[dict[str, object]] = []
        self.basis = evidence_basis(report)
        # The caption of every table: the evidence basis and, where every
        # named lab is hypothetical, that too.
        labs = [row for row in self.study.get("entities", ()) if row["kind"] == "lab"]
        self.caption = (
            f"_Basis: {self.basis.label}"
            + (
                "; hypothetical lab"
                if labs and all(row["status"] == "hypothetical" for row in labs)
                else ""
            )
            + "._"
        )

    def unit(self, statistic: str, view: str | None) -> str | None:
        """A row's unit: its statistic's, or the currency of an amount."""
        if statistic in _LABELS:
            return None
        if statistic in _UNITS:
            return _UNITS[statistic]
        basis = (self.metrics.get(view) or {}).get("basis") if view else None
        return (basis or {}).get("currency") or self.currency

    def row(
        self,
        section: str,
        view: str | None,
        statistic: str,
        *,
        subject: str | None = None,
        level: object = None,
        value: object = None,
        label: str | None = None,
        status: str = "available",
        reason: str | None = None,
    ) -> None:
        """One summary.csv row: a value or a label, its status and the reason it
        is withheld, unavailable or qualified."""
        self.rows.append(
            {
                "basis": self.basis.kind,
                "section": section,
                "subject": subject,
                "view": view,
                "statistic": statistic,
                "level": level,
                "value": _number(value),
                "unit": self.unit(statistic, view),
                "label": label,
                "status": status,
                "reason": reason,
            }
        )

    def statistic(self, view: str, name: str) -> tuple[object, str, str | None]:
        """Value, status and reason of one reported statistic of a view."""
        metric = self.metrics.get(view)
        if metric is None or metric.get("status") != "available":
            status = "not_requested" if metric is None else "unavailable"
            return None, status, view_reason(metric, name)
        if "::" in name:
            functional, level = name.split("::")
            tail = metric.get("tail_metrics", {}).get(level)
            if tail is None:
                return None, "not_requested", f"Level {level} was not reduced."
            value = tail.get(functional)
        else:
            value = metric.get(name)
        status = metric.get("statistics", {}).get(name)
        if status is None:
            available = _number(value) is not None
            return value, "available" if available else "unavailable", None
        return value, status["status"], status["reason"]

    def _respondents(self) -> str | None:
        """The header's respondents line, which keeps three counts apart: the
        respondent models, the model samples (one sample of one model with
        its trajectory nodes or coordinates integrated: an epistemic group
        with weight) and the samples at single nodes that the
        excluded-samples exhibit counts. None where the result has no such
        exhibit, as for a setup without collected answers."""
        exhibit = (self.report.get("sensitivity_summary") or {}).get(
            "excluded_samples"
        ) or {}
        by_model = exhibit.get("by_model") or {}
        if not by_model:
            return None
        one, many, note = {
            "synthetic": (
                "fixture",
                "fixtures",
                " No respondent model was asked.",
            ),
            "mixed_synthetic": (
                "respondent",
                "respondents",
                " Some of them are fixtures, not respondent models.",
            ),
        }.get(self.basis.kind, ("respondent model", "respondent models", ""))
        spec = self.report["analysis_spec"]
        groups = spec.get("epistemic_groups") or {}
        model_samples = len(
            {
                groups[state]
                for state, weight in (spec.get("state_weights") or {}).items()
                if weight > 0 and state in groups
            }
        )
        return (
            f"{_counted(len(by_model), one, many)} ("
            + ", ".join(f"`{model}`" for model in by_model)
            + f") in {_counted(model_samples, 'model sample', 'model samples')}. "
            f"Across nodes, {exhibit['excluded_samples']} of {exhibit['samples']} samples were excluded.{note}"
        )

    def _run_summary(self) -> str:
        """Execution and reference views are independent of catalog coverage.

        A partial arm ran but lacks views. A partial family can include both
        executed comparisons and requirements the setup could not meet.
        """
        coverage = self.report.get("coverage", {})
        comparisons = coverage.get("comparisons", {})
        planned = comparisons.get("required_alternative_arms", [])
        arms = self.report["arms"]
        missing = set(comparisons.get("missing_arms", ()))
        missing.update(
            name
            for name in (self.reference, *planned)
            if name not in arms or arms[name].get("status") == "unavailable"
        )
        sentences = ["Run incomplete." if missing else "Run finished."]
        if self.reference in missing:
            sentences.append(f"Reference arm `{self.reference}` was not reduced.")

        absent = [arm for arm in planned if arm in missing]
        alternatives = _counted(
            len(planned), "planned alternative", "planned alternatives"
        )
        if not planned:
            sentences.append("No alternatives were planned.")
        elif absent:
            sentences.append(
                f"{len(planned) - len(absent)} of {alternatives} ran. The run lacks results for {_names(absent)}."
            )
        elif len(planned) == 1:
            sentences.append("The planned alternative ran.")
        else:
            sentences.append(f"All {alternatives} ran.")

        requested = [
            row for row in coverage.get("views", ()) if row["status"] != "not_requested"
        ]
        unavailable = [row["view"] for row in requested if row["status"] != "available"]
        views = _counted(len(requested), "requested view", "requested views")
        if not requested:
            sentences.append("No views were requested.")
        elif unavailable:
            sentences.append(
                f"The reference arm has {len(requested) - len(unavailable)} of {views}. It lacks {_names(unavailable)}."
            )
        elif len(requested) == 1:
            sentences.append("The requested view is available for the reference arm.")
        else:
            sentences.append(f"All {views} are available for the reference arm.")
        for arm, names in comparisons.get("missing_views", {}).items():
            if arm != self.reference:
                sentences.append(f"Alternative `{arm}` lacks {_names(names)}.")

        statuses = [row["status"] for row in coverage.get("sensitivity_families", ())]
        inapplicable = statuses.count("inapplicable")
        applicable = len(statuses) - inapplicable
        complete, partial = statuses.count("complete"), statuses.count("partial")
        families = _counted(applicable, "applicable family", "applicable families")
        if not statuses:
            sentences.append("Sensitivity coverage was not recorded.")
        elif not applicable:
            sentences.append("No sensitivity families applied.")
        elif not (complete or partial):
            sentences.append(f"No sensitivity comparisons ran (0 of {families}).")
        elif partial and missing:
            sentences.append(
                f"Sensitivity comparisons were complete for {complete} of {families}, "
                f"incomplete for {partial} and not run for {applicable - complete - partial}."
            )
        else:
            sentences.append(
                f"Sensitivity comparisons ran in {complete + partial} of {families} ({complete} in full, {partial} in part)."
            )
        return " ".join(sentences)

    def header(self) -> None:
        """The evidence basis, then the study the result describes, its
        respondents, what ran and its identity."""
        study = self.report["study"]
        scenarios = study["scenario_ids"]
        lines = [
            ("Setup", f"`{study['setup_id']}` (scope `{study['scope_id']}`)"),
            (
                "Study period",
                f"{_date(study['period_start'])} to {_date(study['period_end'])} (forecast as of {_date(study['forecast_as_of'])}; data cutoff {_date(study['data_cutoff'])})",
            ),
            (
                f"Scenarios ({len(scenarios)})",
                ", ".join(f"`{scenario}`" for scenario in scenarios)
                if len(scenarios) <= 8
                else "listed under the EAL by scenario",
            ),
        ]
        # Each deployment binding's model; a binding without a deployment
        # entity is named by its identifier alone. A model entity is a model
        # the study is about, never a respondent.
        runs = {row["deployment_id"]: row["model_id"] for row in study["deployments"]}
        for kind, title in (
            ("lab", "Lab"),
            ("model", "Studied model"),
            ("operator", "Operator"),
            ("deployment", "Deployment"),
        ):
            named = []
            for row in study["entities"]:
                if row["kind"] != kind:
                    continue
                details = [f"`{row['entity_id']}`"]
                if row["revision"]:
                    details.append(f"revision `{row['revision']}`")
                if kind == "deployment" and row["entity_id"] in runs:
                    details.append(f"runs `{runs.pop(row['entity_id'])}`")
                details.append(row["status"])
                named.append(f"{row['display_name']} ({', '.join(details)})")
            if kind == "deployment":
                named += [f"`{name}` (runs `{model}`)" for name, model in runs.items()]
            if named:
                lines.append(
                    (title + ("s" if len(named) > 1 else ""), "; ".join(named))
                )
        respondents = self._respondents()
        if respondents is not None:
            lines.append(("Respondents", respondents))
        lines += [
            (
                "Currency and monetary basis",
                "; ".join(
                    f"{row['currency']} ({row['monetary_basis'].rstrip('.')})"
                    for row in study["monetary_bases"]
                ),
            ),
            ("Reference arm", f"`{self.reference}`"),
            ("Analysis", f"`{self.report['analysis_sha256'][:12]}`"),
        ]
        self.lines += [
            f"# Results summary: {study['title']}",
            "",
            f"> {self.basis.statement}",
            "",
            self._run_summary(),
            "",
            *(f"- **{label}:** {text}" for label, text in lines),
            "",
        ]

    def _read_first(self) -> list[str]:
        """Scope and assumptions that matter to this headline."""
        labs = [row for row in self.study["entities"] if row["kind"] == "lab"]
        unavailable = sum(
            row["status"] == "unavailable"
            for row in self.report.get("coverage", {}).get("scenarios", ())
        )
        items = [
            "**What is counted.** Only the study year and scenarios above. "
            + (
                f"{_counted(unavailable, 'scenario is', 'scenarios are')} unavailable. "
                if unavailable
                else ""
            )
            + f"[Other populations]({self.repo}/{LIMITATIONS_DOCUMENT}#{SELECTED_POPULATIONS_ANCHOR}) remain unquantified."
        ]
        if labs and all(row["status"] == "hypothetical" for row in labs):
            items.append(
                f"**Hypothetical lab.** [Deployments, scales and safeguards]({self.repo}/{LIMITATIONS_DOCUMENT}#{HYPOTHETICAL_LAB_ANCHOR}) are assumptions."
            )
        if self.basis.kind in {"elicited", "mixed_synthetic"}:
            items.append(
                f"**Judgments at face value.** The model makes no correction for [overconfidence or shared bias]({self.repo}/{LIMITATIONS_DOCUMENT}#{LLM_JUDGMENT_ANCHOR})."
            )
        return items

    def _sample_eals(self) -> dict[str, list[tuple[float, float, str]] | str]:
        """Each pooled headline view's model-sample EALs, or why it has none.

        A model sample is one epistemic group: one sample of one respondent
        model, with its trajectory nodes or coordinates integrated. Its EAL
        comes from the reference arm's ``conditional_eal_by_epistemic_group``
        and its weight from the analysis's state weights, or for a view that
        counts the lab's loss from the arm's ``lab_loss_state_weights`` where
        it has them; nothing is recomputed. A view's entry is its samples'
        ``(EAL, weight, group)`` in increasing EAL, or a reason: the spread
        of fewer than two samples, or of samples some of which lack an EAL,
        is not shown.
        """
        spec = self.report["analysis_spec"]
        groups = spec.get("epistemic_groups") or {}
        arm = self.report["arms"][self.reference]
        by_view = arm.get("conditional_eal_by_epistemic_group") or {}

        def by_group(state_weights: Mapping[str, float]) -> dict[str, float]:
            found: dict[str, float] = {}
            for state, weight in state_weights.items():
                if weight > 0 and state in groups:
                    found[groups[state]] = found.get(groups[state], 0.0) + weight
            return found

        arm_weights = by_group(spec.get("state_weights") or {})
        lab_loss_weights = (
            by_group(arm["lab_loss_state_weights"])
            if "lab_loss_state_weights" in arm
            else arm_weights
        )
        found: dict[str, list[tuple[float, float, str]] | str] = {}
        for view, values in by_view.items():
            if not (view in {"welfare", "gross"} or view.startswith("lab_loss::")):
                continue
            weights = lab_loss_weights if counts_lab_loss(view) else arm_weights
            terms = sorted(
                (value, weights[group], group)
                for group, raw in values.items()
                if group in weights and (value := _number(raw)) is not None
            )
            if len(weights) < 2:
                found[view] = "fewer than two model samples"
            elif len(terms) != len(weights):
                found[view] = "a model sample has no EAL in this view"
            else:
                found[view] = terms
        return found

    @staticmethod
    def _sample_range(terms: list[tuple[float, float, str]] | str | None) -> str:
        """The headline's model-sample cell: the lowest and highest EAL of a
        view's samples (``_sample_eals``) and their number, or in words why
        the view shows no spread."""
        if terms is None:
            return "not reported"
        if isinstance(terms, str):
            return f"unavailable: {terms}"
        return (
            f"{_money(terms[0][0], digits=2)} to {_money(terms[-1][0], digits=2)} "
            f"({len(terms)} samples)"
        )

    def _band_range(self, view: str) -> str:
        """The headline's parameter-band cell: the independent-rank p5 and
        p95 of ``view``'s EAL, or in words why there is none."""
        band = (self.report.get("sensitivity_summary") or {}).get(
            "eal_parameter_band"
        ) or {}
        if band.get("status") != "available":
            return "unavailable"
        row = (band.get("views") or {}).get(view)
        if row is None:
            return "not reported"
        if row["status"] != "available":
            return "unavailable"
        independent = row["independent"]
        if any(
            independent["convergence"][level]["status"] != "converged"
            for level in ("0.05", "0.95")
        ):
            return _WITHHELD
        low, high = (independent["quantiles"][level] for level in ("0.05", "0.95"))
        return f"{_money(low, digits=2)} to {_money(high, digits=2)}"

    def headline(self) -> None:
        """What to read before quoting a number, then societal harm and each
        named lab's economic loss, the headline's two peer measures, each
        with the ranges the result holds for it and its status. Where the
        reference arm reports neither, the headline gives instead the pooled
        annual-loss views it does report (``_AGGREGATE_MEASURES``), and the
        two peer measures as not requested if it reports none of those."""
        labs = [row for row in self.report["study"]["entities"] if row["kind"] == "lab"]
        measures = [("Societal harm", "welfare", None)] + (
            [
                (
                    f"Lab economic loss, {row['display_name']}",
                    f"lab_loss::{row['entity_id']}",
                    None,
                )
                for row in labs
            ]
            or [
                (
                    "Lab economic loss",
                    "lab_loss",
                    "No named lab is authored in this study.",
                )
            ]
        )
        if not any(view in self.metrics for _, view, _ in measures):
            measures = [
                (title, view, None)
                for title, view in _AGGREGATE_MEASURES
                if view in self.metrics
            ] or measures
        summary = self.report.get("sensitivity_summary") or {}
        # The two range columns appear only where the result can hold them:
        # the band where it has the exhibit, the samples' spread where the
        # setup has respondents.
        banded = "eal_parameter_band" in summary
        sampled = self.basis.kind in {"elicited", "synthetic", "mixed_synthetic"}
        samples = self._sample_eals() if sampled else {}
        table = []
        for title, view, absent in measures:
            if absent is not None:
                value, status, reason = None, "not_requested", absent
            else:
                value, status, reason = self.statistic(view, "expected_annual_loss")
            amount = _money(value, status, digits=2)
            cells = [
                title,
                f"`{view}`",
                amount
                if amount in {_DASH, _WITHHELD}
                else f"{amount} {self.unit('expected_annual_loss', view)}",
            ]
            if banded:
                cells.append(self._band_range(view))
            if sampled:
                cells.append(self._sample_range(samples.get(view)))
            cells.append(
                status.replace("_", " ")
                + ("" if status == "available" else f": {reason}")
            )
            table.append(cells)
        columns = ["Measure", "View", "EAL"]
        if banded:
            columns.append("Parameter band, independent ranks, p5 to p95")
        if sampled:
            columns.append("Model-sample EALs, lowest to highest")
        self.lines += [
            "## Headline",
            "",
            *(f"- {item}" for item in self._read_first()),
            "",
            *_table((*columns, "Status"), table),
            "",
            f"[Expected annual loss (EAL)]({self.repo}/{SummaryLink.SUMMARY}) is rounded to two significant figures here. "
            "A dash means unavailable or not requested. `withheld` means the simulation could not support the estimate.",
            "",
        ]

    def scenario_contributions(self) -> None:
        """Each scenario's EAL and share of the pooled EAL and, where the
        setup has a large-loss anchor, the share of its expected gross loss
        from incidents at or above the large-loss level."""
        section = self.report.get("scenario_contributions")
        self.lines += ["## Expected annual loss by scenario", ""]
        if section is None or section.get("status") != "available":
            reason = (
                "The results file has no scenario contributions."
                if section is None
                else section["reason"]
            )
            self.lines += [f"Unavailable: {reason}", ""]
            self.row(
                "scenario",
                None,
                "expected_annual_loss",
                status="unavailable",
                reason=reason,
            )
            return
        measure = section["measure"]
        total = section["expected_annual_loss"]
        anchor = (self.report.get("sensitivity_summary") or {}).get("large_loss_anchor")
        sized = anchor is not None and "by_scenario" in anchor
        unanswered = self._unanswered_notes()
        self.lines += [
            f"[Scenario contributions]({self.repo}/{SummaryLink.SCENARIOS}) to `{measure}` EAL."
            + (
                f" Large-incident share uses gross loss from incidents of at least {self._large_loss_level(anchor)} as a fraction of gross EAL."
                if sized
                else ""
            ),
            "",
        ]
        # Decreasing EAL, then the scenarios without one.
        scenarios = sorted(
            section["scenarios"],
            key=lambda row: (
                row["expected_annual_loss"] is None,
                -(row["expected_annual_loss"] or 0.0),
            ),
        )
        header = ["Scenario", "EAL", "Share of EAL"]
        if sized:
            header.append("Large-incident share")
        table = []
        for row in scenarios:
            for statistic in ("expected_annual_loss", "share_of_total"):
                self.row(
                    "scenario",
                    row["view"],
                    statistic,
                    subject=row["scenario_id"],
                    value=row[statistic],
                    status=row["status"],
                    reason=row["reason"],
                )
            notes = (
                []
                if row["status"] == "available"
                else [f"{row['status']}: {row['reason']}"]
            )
            if row["scenario_id"] in unanswered:
                notes.append(unanswered[row["scenario_id"]])
            cells = [
                f"`{row['scenario_id']}`",
                _money(row["expected_annual_loss"], row["status"]),
                _share(row["share_of_total"]),
            ]
            if sized:
                share, reason = _large_incident_share(
                    anchor["by_scenario"].get(row["scenario_id"])
                )
                self._large_incident_row(row["scenario_id"], share, reason)
                cells.append(_share(share))
                if reason:
                    notes.append(f"large-incident share: {reason}")
            table.append([*cells, " ".join(notes)])
        unallocated = section["unallocated"]
        available = unallocated["expected_annual_loss"] is not None
        self.row(
            "scenario",
            measure,
            "expected_annual_loss",
            subject="unallocated",
            value=unallocated["expected_annual_loss"],
            status="available" if available else "unavailable",
            reason=unallocated["reason"],
        )
        table.append(
            [
                "unallocated",
                _money(unallocated["expected_annual_loss"]),
                _share(unallocated.get("share_of_total")),
                *([_DASH] if sized else []),
                unallocated["reason"] or "",
            ]
        )
        cells = [
            "total (pooled view)",
            _money(total) if total is not None else _DASH,
            "100.0%" if total else _DASH,
        ]
        notes = [section["total_reason"]] if section["total_reason"] else []
        if sized:
            share, reason = _large_incident_share(anchor["total"])
            self._large_incident_row(None, share, reason)
            cells.append(_share(share))
            if reason:
                notes.append(f"large-incident share: {reason}")
        table.append([*cells, " ".join(notes)])
        self.lines += _table((*header, "Note"), table)
        self.lines.append("")
        if anchor is not None and not sized:
            # Withheld for a reweighted result.
            self.lines += [f"Large-incident shares unavailable: {anchor['reason']}", ""]
            self._large_incident_row(None, None, anchor["reason"])

    def scenario_groups(self) -> None:
        """The scenario EALs added up by risk domain. summary.csv also
        holds the sums on the results' other grouping axes. A setup with no
        scenario of the library has no domains, and no section."""
        section = self.report.get("scenario_groups")
        if section is not None and section.get("status") == "inapplicable":
            return
        self.lines += ["## Expected annual loss by risk domain", ""]
        if section is None or section.get("status") != "available":
            reason = (
                "The results file has no scenario groups."
                if section is None
                else section["reason"]
            )
            self.lines += [f"Unavailable: {reason}", ""]
            self.row(
                "scenario_group",
                None,
                "expected_annual_loss",
                status="unavailable",
                reason=reason,
            )
            return
        measure = section["measure"]
        for axis in section["axes"]:
            for group in axis["groups"]:
                for statistic in ("expected_annual_loss", "share_of_total"):
                    self.row(
                        "scenario_group",
                        measure,
                        statistic,
                        subject=f"{axis['axis']}:{group['value']}",
                        value=group[statistic],
                        label="lower_bound"
                        if group["status"] == "lower_bound"
                        else None,
                        status="unavailable"
                        if group[statistic] is None
                        else "available",
                        reason=group["reason"],
                    )
        domains = next(
            axis["groups"] for axis in section["axes"] if axis["axis"] == "risk_domain"
        )
        self.lines += [
            f"Measure `{measure}`. A domain's EAL adds up the EALs of its scenarios.",
            "",
            *_table(
                ("Risk domain", "Scenarios", "EAL", "Share of EAL", "Note"),
                [
                    [
                        f"`{group['value']}`",
                        str(len(group["scenario_ids"])),
                        _at_least(
                            _money(group["expected_annual_loss"]),
                            group["status"] == "lower_bound",
                        ),
                        _at_least(
                            _share(group["share_of_total"]),
                            group["status"] == "lower_bound",
                        ),
                        group["reason"] or "",
                    ]
                    for group in domains
                ],
            ),
            "",
        ]
        if section["unclassified_scenarios"]:
            names = ", ".join(f"`{key}`" for key in section["unclassified_scenarios"])
            self.lines += [
                f"Not in the scenario library, so in no domain: {names}.",
                "",
            ]
        others = ", ".join(
            f"`{axis['axis']}`"
            for axis in section["axes"]
            if axis["axis"] != "risk_domain"
        )
        self.lines += [
            f"`summary.csv` also groups EAL by {others}.",
            "",
        ]

    def domain_tiers(self) -> None:
        """Each risk domain's EAL beside the expected annual numbers of
        its incidents at or above the large-loss levels under the run's laws.

        Every figure is a sum over the domain's scenarios of values the
        results hold: ``scenario_groups`` gives the EAL, and the
        ``large_loss_anchor`` exhibit each scenario's counts. A count that
        some of the domain's scenarios lack is a lower bound, like the EAL. A
        result without both, as of a setup with no scenario of the library or
        with no large-loss counts, has no such table."""
        section = self.report.get("scenario_groups") or {}
        anchor = (self.report.get("sensitivity_summary") or {}).get(
            "large_loss_anchor"
        ) or {}
        records = anchor.get("by_scenario") or {}
        levels = anchor.get("levels") or {}
        large = self._amount(levels.get("large_loss"))
        if section.get("status") != "available" or not records or large is None:
            return
        # Each severity tier's level and the field of a scenario's record that
        # holds its count at or above the level under the run's laws.
        tiers = [(large, "modelled_large_count")]
        very = self._amount(levels.get("very_large_loss"))
        if very is not None:
            tiers.append((very, "modelled_very_large_count"))
        domains = next(
            axis["groups"] for axis in section["axes"] if axis["axis"] == "risk_domain"
        )
        table = []
        for group in domains:
            code, scenarios = group["value"], group["scenario_ids"]
            cells = [
                f"{DOMAIN_NAMES[code]} (`{code}`)"
                if code in DOMAIN_NAMES
                else f"`{code}`",
                _at_least(
                    _money(group["expected_annual_loss"]),
                    group["status"] == "lower_bound",
                ),
            ]
            gaps: dict[str, list[str]] = {}
            for amount, field in tiers:
                counts = [
                    _number((records.get(key) or {}).get(field)) for key in scenarios
                ]
                known = [count for count in counts if count is not None]
                missing = len(counts) - len(known)
                total = math.fsum(known) if known else None
                bound = total is not None and missing > 0
                reason = (
                    None
                    if not missing
                    else f"The sum leaves out {missing} of the domain's {len(counts)} scenarios, which {'has' if missing == 1 else 'have'} no such count."
                    if bound
                    else "None of the domain's scenarios has such a count."
                )
                cells.append(_at_least(_count(total), bound))
                if reason:
                    gaps.setdefault(reason, []).append(amount)
                self.row(
                    "scenario_group",
                    None,
                    field,
                    subject=f"risk_domain:{code}",
                    value=total,
                    label="lower_bound" if bound else None,
                    status="unavailable" if total is None else "available",
                    reason=reason,
                )
            notes = [f"EAL: {group['reason']}"] if group["reason"] else []
            notes += [
                f"{' and '.join(amounts)}: {reason}" for reason, amounts in gaps.items()
            ]
            table.append([*cells, " ".join(notes)])
        self.lines += [
            "## Risk domains by severity tier",
            "",
            f"Totals for `{section['measure']}` and annual incident counts by [gross loss tier]({self.repo}/{SummaryLink.TIERS})."
            + (
                f" Counts at {very} depend on the tail shape beyond {large}."
                if very is not None
                else ""
            ),
            "",
            *_table(
                (
                    "Risk domain",
                    "EAL",
                    *(f"Incidents ≥ {amount} a year" for amount, _ in tiers),
                    "Note",
                ),
                table,
            ),
            "",
        ]

    def _amount(self, value: object) -> str | None:
        """An amount of gross loss with its currency, such as a large-loss
        level; None for no amount."""
        amount = _money(value)
        if amount == _DASH:
            return None
        currency = self.unit("expected_annual_loss", "gross")
        return f"{amount} {currency}" if currency else amount

    def _large_loss_level(self, anchor: Mapping[str, Any]) -> str:
        level = self._amount((anchor.get("levels") or {}).get("large_loss"))
        return level or "the large-loss level"

    def _large_incident_row(
        self, scenario: str | None, share: float | None, reason: str | None
    ) -> None:
        self.row(
            "scenario",
            "gross",
            "gross_eal_share_at_or_above_large",
            subject=scenario,
            value=share,
            status="unavailable" if share is None else "available",
            reason=reason,
        )

    def exceedance(self) -> None:
        """The annual aggregate and the largest-occurrence losses at each
        return period, both labelled illustrative."""
        views = sorted(
            view for view in self.metrics if not view.startswith("scenario::")
        )
        for title, chosen in (
            (
                "Annual aggregate loss (AEP)",
                [v for v in views if not v.startswith("oep_")],
            ),
            (
                "Largest single occurrence in a year (OEP)",
                [v for v in views if v.startswith("oep_")],
            ),
        ):
            self.lines += [f"## {title}, illustrative", ""]
            if not chosen:
                self.lines += ["No view of this kind was requested.", ""]
                continue
            if title.startswith("Annual aggregate"):
                self.lines += [
                    f"[1-in-N losses]({self.repo}/{SummaryLink.CURVES}) are single-year quantiles at 1 − 1/N. P(L > 0) is the probability of a loss.",
                    "",
                ]
            table = []
            for view in chosen:
                eal, eal_status, eal_reason = self.statistic(
                    view, "expected_annual_loss"
                )
                positive, positive_status, positive_reason = self.statistic(
                    view, "annual_probability_positive"
                )
                self.row(
                    "exceedance",
                    view,
                    "expected_annual_loss",
                    value=eal,
                    status=eal_status,
                    reason=eal_reason,
                )
                self.row(
                    "exceedance",
                    view,
                    "annual_probability_positive",
                    value=positive,
                    status=positive_status,
                    reason=positive_reason,
                )
                cells = [
                    f"`{view}`",
                    _money(eal, eal_status),
                    _probability(positive, positive_status),
                ]
                for period in RETURN_PERIODS:
                    value, status, reason = self.statistic(
                        view, f"var::{_level(period)}"
                    )
                    self.row(
                        "exceedance",
                        view,
                        "var",
                        level=_level(period),
                        value=value,
                        status=status,
                        reason=reason,
                    )
                    cells.append(_money(value, status))
                table.append(cells)
            self.lines += _table(
                ("View", "EAL", "P(L > 0)", *(f"1-in-{p}" for p in RETURN_PERIODS)),
                table,
            )
            self.lines.append("")
            if title.startswith("Annual aggregate"):
                self.eal_tail_coherence(chosen)

    def parameter_band(self) -> None:
        """The report-only EAL parameter band beside the headline EAL."""
        band = (self.report.get("sensitivity_summary") or {}).get("eal_parameter_band")
        if not band:
            return
        self.lines += ["## EAL parameter band", ""]
        if band["status"] != "available":
            self.lines += [f"Unavailable: {band['reason']}", ""]
            return
        independent = band["method"]["independent"]
        self.lines += [
            f"The [band]({self.repo}/{SummaryLink.POOLING}) reflects uncertainty in counts and respondents' judgments. "
            f"Independent ranks use {independent['samples_per_epistemic_group']:,} draws per respondent (seed {independent['seed']}). "
            f"Quantiles with 95% half-width above {_share(independent['tolerance'])} are withheld. Comonotone ranks move together.",
            "",
        ]
        if band.get("incomplete_epistemic_groups"):
            self.lines += [
                "Incomplete respondents: "
                + ", ".join(f"`{name}`" for name in band["incomplete_epistemic_groups"])
                + ". "
                + band["incomplete_epistemic_groups_note"],
                "",
            ]
        for view, row in band["views"].items():
            if "states" in row:
                incomplete = row.get("incomplete_epistemic_groups") or ()
                self.lines += [
                    f"`{view}` is computed at its own weights, from the {row['states']} states that are not left out of the views that count the lab's own loss (Excluded samples)"
                    + (
                        ". Respondents left out at some trajectory node hold fewer of them than the others, and each integrates only its own: "
                        + ", ".join(f"`{name}`" for name in incomplete)
                        if incomplete
                        else ""
                    )
                    + ".",
                    "",
                ]
        table = []
        for view, row in band["views"].items():
            if row["status"] != "available":
                self.row(
                    "eal_parameter_band",
                    view,
                    "eal_band_quantile",
                    status="unavailable",
                    reason=row["reason"],
                )
                table.append([f"`{view}`", _DASH, *(_DASH for _ in range(6))])
                continue
            cells = [f"`{view}`", _money(row["expected_annual_loss"])]
            for case in ("independent", "comonotone"):
                for level, value in row[case]["quantiles"].items():
                    if case == "independent":
                        convergence = row[case]["convergence"][level]
                        status = (
                            "available"
                            if convergence["status"] == "converged"
                            else "withheld"
                        )
                        precision = ("eal_band_half_width", convergence["half_width"])
                    else:
                        status = "available"
                        precision = (
                            "eal_band_error_bound",
                            row[case]["error_bounds"][level],
                        )
                    self.row(
                        "eal_parameter_band",
                        view,
                        "eal_band_quantile",
                        subject=case,
                        level=level,
                        value=value,
                        status=status,
                        reason=None
                        if status == "available"
                        else "Its Monte Carlo 95% half-width is above the band's tolerance.",
                    )
                    self.row(
                        "eal_parameter_band",
                        view,
                        precision[0],
                        subject=case,
                        level=level,
                        value=precision[1],
                    )
                    cells.append(_money(value, status))
            table.append(cells)
        self.lines += _table(
            (
                "View",
                "EAL",
                "Independent p5",
                "p50",
                "p95",
                "Comonotone p5",
                "p50",
                "p95",
            ),
            table,
        )
        self.lines.append("")
        view = next(
            (
                name
                for name in ("welfare", "gross")
                if band["views"].get(name, {}).get("status") == "available"
            ),
            None,
        )
        if view is None:
            return
        groups = sorted(
            band["views"][view]["by_rank_group"].items(),
            key=lambda item: -item[1]["quantiles"]["0.95"],
        )[:10]
        if not groups:
            return
        self.lines += [
            f"Rank groups with the largest p95 in `{view}`, each with one rank, exact within the stated error bounds:",
            "",
            *_table(
                ("Rank group", "Mean", "p5", "p50", "p95"),
                [
                    [
                        f"`{group}`",
                        _money(row["expected_annual_loss"]),
                        *(_money(value) for value in row["quantiles"].values()),
                    ]
                    for group, row in groups
                ],
            ),
            "",
        ]

    def respondent_dispersion(self) -> None:
        """How far the respondents' own EALs lie apart, and how much of each
        pooled EAL its largest respondent carries.

        The EALs and weights are those of ``_sample_eals``. A view is shown
        only where it has at least two samples and every one has an EAL.
        """
        table = []
        for view, terms in self._sample_eals().items():
            if isinstance(terms, str):
                continue
            total = math.fsum(weight for _, weight, _ in terms)
            pooled = math.fsum(value * weight for value, weight, _ in terms)
            # The least EAL at or below which half the respondent weight lies;
            # the tolerance keeps a tie from turning on the sum's last bit.
            reached, median = 0.0, terms[-1][0]
            for value, weight, _ in terms:
                reached += weight
                if reached >= 0.5 * total * (1 - 1e-12):
                    median = value
                    break
            lowest, highest = terms[0][0], terms[-1][0]
            share, largest = max(
                (value * weight / pooled if pooled > 0 else 0.0, group)
                for value, weight, group in terms
            )
            self.row("respondent_dispersion", view, "respondents", value=len(terms))
            for statistic, value in (
                ("lowest_respondent_eal", lowest),
                ("weighted_median_respondent_eal", median),
                ("highest_respondent_eal", highest),
            ):
                self.row("respondent_dispersion", view, statistic, value=value)
            if pooled > 0:
                self.row(
                    "respondent_dispersion",
                    view,
                    "largest_respondent_share",
                    subject=largest,
                    value=share,
                )
            table.append(
                [
                    f"`{view}`",
                    str(len(terms)),
                    _money(pooled / total),
                    _money(lowest),
                    _money(median),
                    _money(highest),
                    _ratio(highest / lowest) if lowest > 0 else _DASH,
                    f"{_share(share)} (`{largest}`)" if pooled > 0 else _DASH,
                ]
            )
        if not table:
            return
        self.lines += [
            "## Respondent dispersion",
            "",
            f"Each [respondent]({self.repo}/{SummaryLink.SUMMARY}) represents one model sample. The last column identifies the largest contributor to the pooled EAL.",
            "",
        ]
        self.lines += _table(
            (
                "View",
                "Respondents",
                "Pooled EAL",
                "Lowest",
                "Weighted median",
                "Highest",
                "Highest / lowest",
                "Largest share of pooled EAL",
            ),
            table,
        )
        self.lines.append("")
        if self._unanswered() is not None:
            self.lines += [
                "Borrowed answers can reduce the apparent spread between respondents. See Excluded samples.",
                "",
            ]

    def respondent_sampling(self) -> None:
        """Each EAL's respondent-sampling standard error and the trajectory
        quadrature indicator read against it."""
        summary = self.report.get("sensitivity_summary") or {}
        record = summary.get("respondent_sampling")
        if not record:
            return
        self.lines += ["## Respondent sampling", ""]
        if record["status"] != "available":
            self.lines += [f"Unavailable: {record['reason']}", ""]
            return
        self.lines += [
            f"[Sampling standard errors]({self.repo}/{SummaryLink.SAMPLING}) use {record['samples']} samples in {record['groups']} groups of at least {record['smallest_group']}. "
            f"Changes with |z| below {record['noise_z']:g} are within sampling noise.",
            "",
        ]
        table = []
        for view, row in record["views"].items():
            available = row["status"] == "available"
            self.row(
                "respondent_sampling",
                view,
                "sampling_standard_error",
                value=row.get("sampling_standard_error"),
                status=row["status"],
                reason=row.get("reason"),
            )
            table.append(
                [
                    f"`{view}`",
                    _money(row.get("expected_annual_loss")),
                    _money(row.get("sampling_standard_error")),
                    _share(row.get("relative_sampling_standard_error")),
                    _DASH if available else row["reason"],
                ]
            )
        self.lines += _table(
            ("View", "EAL", "Sampling SE", "SE / EAL", "Reason"), _group_rows(table)
        )
        self.lines.append("")
        quadrature = summary.get("trajectory_quadrature") or {}
        if quadrature.get("status") != "available":
            return
        noise = record["noise_z"]
        self.lines += [
            f"[Trajectory quadrature]({self.repo}/{SummaryLink.QUADRATURE}) compares `{quadrature['view']}` EAL on the same samples using {quadrature['interior_nodes']} interior nodes and an embedded rule with {quadrature['embedded_interior_nodes']}.",
            "",
        ]
        table = []
        for arm, row in quadrature["by_arm"].items():
            z = _number(row.get("sampling_z"))
            reading = (
                row["sampling_reason"]
                if row.get("sampling_reason")
                else "within sampling noise"
                if z is not None and abs(z) < noise
                else _DASH
            )
            self.row(
                "trajectory_quadrature",
                quadrature["view"],
                "indicator",
                subject=arm,
                label=row["indicator"],
                reason=row.get("indicator_reason"),
            )
            for statistic in (
                "absolute_difference",
                "sampling_standard_error",
                "sampling_z",
            ):
                available = _number(row.get(statistic)) is not None
                self.row(
                    "trajectory_quadrature",
                    quadrature["view"],
                    statistic,
                    subject=arm,
                    value=row.get(statistic),
                    status="available" if available else "unavailable",
                    reason=None if available else row.get("sampling_reason"),
                )
            table.append(
                [
                    f"`{arm}`",
                    row["indicator"],
                    _money(row["expected_annual_loss"]),
                    _money(row["embedded_rule_expected_annual_loss"]),
                    _money(row["absolute_difference"]),
                    _money(row.get("sampling_standard_error")),
                    _DASH if z is None else f"{z:.2f}",
                    reading,
                ]
            )
        self.lines += _table(
            (
                "Arm",
                "Indicator",
                "Full rule",
                "Embedded rule",
                "Difference",
                "Sampling SE",
                "z",
                "Reading",
            ),
            _group_rows(table),
        )
        self.lines.append("")

    def eal_tail_coherence(self, views: Sequence[str]) -> None:
        """Views whose analytic EAL exceeds the simulated tail beside it."""
        incoherent = [
            (view, coherence)
            for view in views
            if (coherence := self.metrics[view].get("eal_tail_coherence") or {}).get(
                "status"
            )
            == "incoherent"
        ]
        if not incoherent:
            return
        for view, coherence in incoherent:
            self.row(
                "exceedance",
                view,
                "eal_tail_coherence",
                label="incoherent",
                reason=coherence.get("reason"),
            )
        self.lines += _table(
            ("View", "EAL", "Coherence with the simulated tail"),
            [
                [
                    f"`{view}`",
                    _money(self.metrics[view].get("expected_annual_loss")),
                    coherence.get("reason") or _DASH,
                ]
                for view, coherence in incoherent
            ],
        )
        self.lines.append("")

    def tvar(self) -> None:
        """Each view's VaR and TVaR at every reduced level."""
        self.lines += [
            "## Tail value at risk, illustrative",
            "",
            f"At level α, [VaR]({self.repo}/{SummaryLink.GLOSSARY}) is the loss quantile and TVaR averages the worst 1 − α of years. "
            f"[Intervals]({self.repo}/{SummaryLink.INTERVALS}) measure numerical error. β is the control-variate coefficient.",
            "",
        ]
        table = []
        for view in sorted(v for v in self.metrics if not v.startswith("scenario::")):
            metric = self.metrics[view]
            if metric.get("status") != "available":
                continue
            for level, tail in metric.get("tail_metrics", {}).items():
                value, status, reason = self.statistic(view, f"tvar::{level}")
                var_status = self.statistic(view, f"var::{level}")[1]
                estimator = tail.get("tvar_estimator")
                count = tail.get("exceedance_count")
                table.append(
                    [
                        f"`{view}`",
                        level,
                        _tail_estimate(
                            tail.get("var"),
                            tail.get("var_numerical_interval_95"),
                            var_status,
                        ),
                        _tail_estimate(
                            value, tail.get("tvar_numerical_interval_95"), status
                        ),
                        _estimator(estimator),
                        str(count) if count is not None else _DASH,
                    ]
                )
                self.row(
                    "tvar",
                    view,
                    "tvar",
                    level=level,
                    value=value,
                    status=status,
                    reason=reason,
                )
                coefficient = (estimator or {}).get("coefficient")
                self.row(
                    "tvar",
                    view,
                    "tvar_coefficient",
                    level=level,
                    value=coefficient,
                    status="available"
                    if _number(coefficient) is not None
                    else "unavailable",
                    reason=None if _number(coefficient) is not None else reason,
                )
                self.row(
                    "tvar",
                    view,
                    "years_beyond_var",
                    level=level,
                    value=count,
                    status="available" if count is not None else "unavailable",
                )
        self.lines += (
            _table(
                (
                    "View",
                    "Level",
                    "VaR (95% interval)",
                    "TVaR (95% interval)",
                    "β (basis)",
                    "Years beyond VaR",
                ),
                table,
            )
            if table
            else ["No available view reports TVaR."]
        )
        self.lines.append("")

    def _bracket_withheld(
        self, view: str, level: str, statistic: str, values: Mapping[str, Any]
    ) -> str | None:
        """Why one VaR or TVaR of the dependence bracket is withheld, or None.

        Two gates apply, and either withholds the value. The bracket runs the
        tail gate on each of its references, executed and comonotone, and
        records one status for a level's VaR and TVaR together
        (``dependence_bracket``); ``values`` is that level of one reference.
        The view's own statistic at the level has the tail gate of the main
        reduction, and the bracket's executed column is the same statistic.
        The bracket's reason comes first.
        """
        if values.get("status") == "withheld":
            return values.get("reason") or "Withheld by the bracket's tail gate."
        _, status, reason = self.statistic(view, f"{statistic}::{level}")
        if status == "withheld":
            return reason or "The view's statistic is withheld."
        return None

    def sensitivity(self) -> None:
        summary = self.report.get("sensitivity_summary") or {}
        tornado = summary.get("tornado") or {}
        noise = (summary.get("respondent_sampling") or {}).get("noise_z", NOISE_Z)
        self.lines += ["## Sensitivity", ""]
        rows = tornado.get("rows") or []
        if rows:
            self.lines += [
                f"EAL effects in `{tornado.get('view')}`, each against its matched control or the reference:",
                "",
            ]
            self.lines += _table(
                (
                    "Arm",
                    "Compared with",
                    "Control EAL",
                    "Alternative EAL",
                    "Change",
                    "Relative change",
                    "Sampling z",
                ),
                [
                    [
                        f"`{row['arm']}`",
                        f"`{row['control_arm']}`",
                        _money(row["control_eal"]),
                        _money(row["alternative_eal"]),
                        _money(row["absolute_difference"]),
                        _share(row.get("relative_change")),
                        _sampling_z(row.get("sampling_z"), noise),
                    ]
                    for row in rows
                ],
            )
            self.lines += [
                "",
                f"Sampling z divides the change by its sampling standard error. |z| below {noise:g} indicates sampling noise. See `summary.csv` for missing values.",
            ]
            if tornado.get("extrapolation_note"):
                self.lines += ["", tornado["extrapolation_note"]]
            view = tornado.get("view")
            for row in rows:
                self.row(
                    "tornado",
                    view,
                    "control_arm",
                    subject=row["arm"],
                    label=row["control_arm"],
                )
                for statistic, field in (
                    ("control_expected_annual_loss", "control_eal"),
                    ("alternative_expected_annual_loss", "alternative_eal"),
                    ("absolute_difference", "absolute_difference"),
                    ("relative_change", "relative_change"),
                    ("sampling_standard_error", "sampling_standard_error"),
                    ("sampling_z", "sampling_z"),
                ):
                    available = _number(row.get(field)) is not None
                    self.row(
                        "tornado",
                        view,
                        statistic,
                        subject=row["arm"],
                        value=row.get(field),
                        status="available" if available else "unavailable",
                        reason=None
                        if available
                        else row.get("sampling_reason")
                        if field.startswith("sampling")
                        else "Relative change is undefined at a zero control EAL."
                        if field == "relative_change"
                        else None,
                    )
            self.lines.append("")
        else:
            status = (
                self.report.get("coverage", {}).get("comparisons", {}).get("status")
            )
            self.lines += [
                f"No executed sensitivity is ranked (comparison coverage `{status}`).",
                "",
            ]
        bracket = summary.get("dependence_bracket") or {}
        if bracket.get("status") == "available":
            executed = bracket["references"]["executed"]
            comonotone = bracket["references"]["comonotone"]
            self.lines += [
                f"Dependence bracket in `{bracket['view']}`. [Aligning bad years]({self.repo}/{SummaryLink.DEPENDENCE}) gives the comonotone upper bound for TVaR only. Both tail gates apply.",
                "",
            ]
            table = []
            for level, tail in (executed.get("tail") or {}).items():
                upper = (comonotone.get("tail") or {}).get(level, {})
                # Two gates decide each cell, and either withholds it.
                found = {
                    (case, statistic): self._bracket_withheld(
                        bracket["view"], level, statistic, values
                    )
                    for case, values in (("executed", tail), ("comonotone", upper))
                    for statistic in ("var", "tvar")
                }
                table.append(
                    [
                        level,
                        *(
                            _money(
                                values.get(statistic),
                                "available"
                                if found[case, statistic] is None
                                else "withheld",
                            )
                            for case, values in (
                                ("executed", tail),
                                ("comonotone", upper),
                            )
                            for statistic in ("var", "tvar")
                        ),
                    ]
                )
                for case, record, values in (
                    ("executed", executed, tail),
                    ("comonotone", comonotone, upper),
                ):
                    for statistic in ("var", "tvar"):
                        available = _number(values.get(statistic)) is not None
                        withheld = found[case, statistic]
                        self.row(
                            "dependence_bracket",
                            bracket["view"],
                            statistic,
                            subject=case,
                            level=level,
                            value=values.get(statistic),
                            status="unavailable"
                            if not available
                            else "available"
                            if withheld is None
                            else "withheld",
                            reason=record.get("reason") if not available else withheld,
                        )
            self.lines += _table(
                (
                    "Level",
                    "Executed VaR",
                    "Executed TVaR",
                    "Comonotone VaR",
                    "Comonotone TVaR",
                ),
                table,
            )
            self.lines.append("")
        elif bracket:
            self.lines += [
                f"Dependence bracket unavailable: {bracket.get('reason')}",
                "",
            ]

    def _unanswered(self) -> Mapping[str, Any] | None:
        """The headline study's record of the scenarios a model does not
        answer (``POOL-UNANSWERED-SCENARIOS``), or None without one."""
        record = (self.report.get("sensitivity_summary") or {}).get("excluded_samples")
        return (record or {}).get("unanswered_scenarios")

    def _unanswered_notes(self) -> dict[str, str]:
        """The scenario table's note for each scenario that some model of the
        headline study does not answer."""
        unanswered = self._unanswered()
        if unanswered is None:
            return {}
        unanswering: dict[str, list[str]] = {}
        for pair in unanswered["pairs"]:
            unanswering.setdefault(pair["scenario_id"], []).append(pair["model_id"])
        answering = {
            leaf["scenario_id"]: list(leaf["answering_models"])
            for leaf in unanswered["by_leaf"].values()
        }
        return {
            scenario: "not answered by "
            + ", ".join(f"`{model}`" for model in models)
            + ", whose samples use the answers of "
            + ", ".join(f"`{model}`" for model in answering[scenario])
            + " (Excluded samples)."
            for scenario, models in unanswering.items()
        }

    def _unanswered_scenarios(self, unanswered: Mapping[str, Any]) -> None:
        """The scenarios a model of the headline study does not answer: each
        unanswered pair with the models that answer and their shares of the
        scenario's pool, and how many scenarios one model answers."""
        single = unanswered["leaves_on_one_model"]
        self.lines += [
            f"Samples borrow answers for [unanswered scenarios]({self.repo}/{SummaryLink.UNANSWERED}). Scenarios answered by one model: {single} of the {len(unanswered['by_leaf'])} listed.",
            "",
        ]
        table = []
        for pair in unanswered["pairs"]:
            calls = pair["exhausted_direct_calls"]
            pool = unanswered["by_leaf"][pair["node_id"]]["answering_models"]
            table.append(
                [
                    f"`{pair['scenario_id']}`",
                    f"`{pair['model_id']}`",
                    f"{pair['lacking_samples']} of {pair['samples']} ({_share(pair['lacking_share'])})",
                    f"{calls['calls']}: "
                    + ", ".join(
                        f"{count} {cause}"
                        for cause, count in calls["by_cause"].items()
                        if count
                    ),
                    "; ".join(
                        f"`{model}` {_share(row['realized_share'])} ({_share(row['equal_share'])})"
                        for model, row in pool.items()
                    ),
                ]
            )
            subject = f"{pair['scenario_id']}:{pair['model_id']}"
            for statistic in ("lacking_samples", "lacking_share"):
                self.row(
                    "excluded_samples",
                    None,
                    statistic,
                    subject=subject,
                    value=pair[statistic],
                )
        self.lines += _table(
            (
                "Scenario",
                "Model not answering",
                "Samples lacking it",
                "Exhausted direct calls",
                "Answered by: share of the scenario's pool (equal share)",
            ),
            table,
        )
        self.lines.append("")
        for leaf in unanswered["by_leaf"].values():
            for model, row in leaf["answering_models"].items():
                self.row(
                    "excluded_samples",
                    None,
                    "pool_share",
                    subject=f"{leaf['scenario_id']}:{model}",
                    value=row["realized_share"],
                )
        self.row(
            "excluded_samples", None, "scenarios_answered_by_one_model", value=single
        )

    def _lab_loss_unavailable(self, record: Mapping[str, Any]) -> None:
        """The direct answers that declare the lab's own loss unavailable,
        the samples left out of the views that count the lab's loss for them
        or the guard that withholds those views, and each excluded sample
        with the leaves it lacks (``POOL-EXCLUDED-SAMPLES``)."""
        declared = record["lab_loss_unavailable"]
        if declared["cases"]:
            parts = ", ".join(
                f"{count} `{part}`"
                for part, count in declared["by_part"].items()
                if count
            )
            self.lines += [
                f"{_counted(declared['cases'], 'direct answer', 'direct answers')} declared the lab's loss unavailable ({parts}). "
                f"[Welfare weights are unchanged]({self.repo}/{SummaryLink.EXCLUSIONS}). "
                + (
                    f"Lab-loss and gross views omit {_counted(declared['left_out_samples'], 'sample', 'samples')} ("
                    + ", ".join(
                        f"`{model}` {count}"
                        for model, count in declared["left_out_by_model"].items()
                    )
                    + ")."
                    if declared["disposition"] == "samples_left_out"
                    else f"Lab-loss and gross views are unavailable because excluding those samples would breach an import guard ({declared['withheld_because']})."
                ),
                "",
            ]
            self.lines += _table(
                (
                    "Leaf",
                    "Cases declaring the lab's loss unavailable",
                    "Compensation share",
                    "Annual business loss",
                ),
                [
                    [
                        f"`{subject}`",
                        str(values["cases"]),
                        str(values["by_part"]["lab_compensation"]),
                        str(values["by_part"]["lab_annual_business_loss"]),
                    ]
                    for subject, values in declared["by_subject"].items()
                ],
            )
            self.lines.append("")
            self.row(
                "excluded_samples",
                None,
                "lab_loss_unavailable_cases",
                value=declared["cases"],
            )
            for subject, values in declared["by_subject"].items():
                self.row(
                    "excluded_samples",
                    None,
                    "lab_loss_unavailable_cases",
                    subject=subject,
                    value=values["cases"],
                )
        if declared["disposition"] == "samples_left_out":
            self.row(
                "excluded_samples",
                None,
                "lab_loss_left_out_samples",
                value=declared["left_out_samples"],
            )
            for model, count in declared["left_out_by_model"].items():
                self.row(
                    "excluded_samples",
                    None,
                    "lab_loss_left_out_samples",
                    subject=model,
                    value=count,
                )
            if declared["left_out"]:
                self.lines += _table(
                    (
                        "Node",
                        "Respondent left out of the lab-loss and gross views",
                        "Model",
                        "Context",
                        "Leaf",
                        "Answer read",
                    ),
                    [
                        [
                            f"`{row['node']}`",
                            f"`{row['respondent'][0]}`",
                            f"`{row['respondent'][1]}`",
                            f"`{read['context_id']}`",
                            f"`{read['node_id']}`",
                            "its own"
                            if read["respondent"] == row["respondent"]
                            else f"`{read['respondent'][0]}`'s",
                        ]
                        for row in declared["left_out"]
                        for read in row["reads"]
                    ],
                )
                self.lines.append("")
        excluded = [
            (row["node"], row["respondent"], leaf)
            for row in record["excluded"]
            for leaf in row["unanswered"]
        ]
        if excluded:
            self.lines += _table(
                ("Node", "Excluded respondent", "Model", "Context", "Unanswered leaf"),
                [
                    [
                        f"`{node}`",
                        f"`{respondent[0]}`",
                        f"`{respondent[1]}`",
                        f"`{leaf['context_id']}`",
                        f"`{leaf['node_id']}`",
                    ]
                    for node, respondent, leaf in excluded
                ],
            )
            self.lines.append("")

    def excluded_samples(self) -> None:
        record = (self.report.get("sensitivity_summary") or {}).get("excluded_samples")
        if not record:
            return
        calls = record["exhausted_calls"]
        causes = ", ".join(
            f"{count} {cause}" for cause, count in calls["by_cause"].items() if count
        )
        models = "; ".join(
            f"`{model}` {row['excluded']} of {row['samples']} ({_share(row['excluded_share'])})"
            for model, row in record["by_model"].items()
        )
        unanswered = self._unanswered()
        self.lines += [
            "## Excluded samples",
            "",
            f"{_counted(calls['calls'], 'call', 'calls')} exhausted all {calls['parse_attempts']} attempts"
            + (f" (last attempt by cause: {causes})" if causes else "")
            + f". [Exclusions]({self.repo}/{SummaryLink.POOLING}) affected {record['excluded_samples']} of {record['samples']} samples "
            f"({_share(record['excluded_share'])} of samples, {_share(record['excluded_share_weighted'])} of reference weight). "
            f"The study and each model have a {_share(record['max_excluded_sample_share'])} limit. {models}.",
            "",
        ]
        for statistic in ("samples", "excluded_samples", "excluded_share"):
            self.row("excluded_samples", None, statistic, value=record[statistic])
        self._lab_loss_unavailable(record)
        rows = [
            (subject, kind, values)
            for subject, kinds in calls["by_subject"].items()
            for kind, values in kinds.items()
        ]
        if rows:
            self.lines += _table(
                ("Leaf or parent", "Call", "Exhausted calls", "Attempts", "Causes"),
                [
                    [
                        f"`{subject}`",
                        f"`{kind}`",
                        str(values["calls"]),
                        str(values["attempts"]),
                        ", ".join(
                            f"{count} {cause}"
                            for cause, count in values["by_cause"].items()
                        ),
                    ]
                    for subject, kind, values in rows
                ],
            )
            self.lines.append("")
        for subject, kind, values in rows:
            for statistic, field in (
                ("exhausted_calls", "calls"),
                ("attempts", "attempts"),
            ):
                self.row(
                    "excluded_samples",
                    None,
                    statistic,
                    subject=f"{subject}:{kind}",
                    value=values[field],
                )
        renormalized = [
            (node, model, values)
            for node, models in record["renormalized_weights"].items()
            for model, values in models.items()
        ]
        if renormalized:
            self.lines += _table(
                (
                    "Node",
                    "Model",
                    "Samples kept",
                    "Weight per kept sample",
                    "Without exclusion",
                ),
                [
                    [
                        f"`{node}`",
                        f"`{model}`",
                        f"{values['kept']} of {values['samples']}",
                        f"{values['weight_per_kept_sample']:.4g}",
                        f"{values['weight_per_sample']:.4g}",
                    ]
                    for node, model, values in renormalized
                ],
            )
            self.lines.append("")
        if unanswered:
            self._unanswered_scenarios(unanswered)
        for family, label in (
            ("exposure_scale", "Exposure-scale"),
            ("safeguard_level", "Safeguard-level"),
        ):
            for variant_id, variant in (record.get(f"{family}_variants") or {}).items():
                self.lines += [
                    f"{label} variant `{variant_id}`: {variant['excluded_samples']} of {variant['samples']} samples excluded ({_share(variant['excluded_share'])}); {_counted(variant['exhausted_calls']['calls'], 'call', 'calls')} exhausted"
                    + (
                        f" and {_counted(variant['lab_loss_unavailable']['cases'], 'direct answer', 'direct answers')} declared the lab's loss unavailable ("
                        + (
                            f"{_counted(variant['lab_loss_unavailable']['left_out_samples'], 'sample', 'samples')} left out of the lab-loss and gross views"
                            if variant["lab_loss_unavailable"]["disposition"]
                            == "samples_left_out"
                            else "lab-loss and gross views withheld"
                        )
                        + ")"
                        if variant["lab_loss_unavailable"]["cases"]
                        else ""
                    )
                    + ". The variant and its matched control can exclude different samples"
                    + (
                        ", and leave different samples out of the lab-loss and gross views."
                        if variant["lab_loss_unavailable"]["cases"]
                        else "."
                    )
                    + _variant_unanswered(variant.get("unanswered_scenarios")),
                    "",
                ]
                for statistic in ("samples", "excluded_samples", "excluded_share"):
                    self.row(
                        "excluded_samples",
                        None,
                        statistic,
                        subject=f"{family}::{variant_id}",
                        value=variant[statistic],
                    )

    def large_loss_anchor(self) -> None:
        """The analytic alternatives of the large-loss anchor and the counts
        at both levels (``SEV-LARGE-LOSS-ANCHOR``)."""
        exhibit = (self.report.get("sensitivity_summary") or {}).get(
            "large_loss_anchor"
        )
        if not exhibit or (exhibit.get("total") or {}).get("status") == "inapplicable":
            return
        self.lines += ["## Large-loss anchor", ""]
        if exhibit.get("status") == "unavailable":
            self.lines += [f"Unavailable: {exhibit['reason']}", ""]
            return
        total = exhibit["total"]
        if total["status"] != "available":
            self.lines += ["Unavailable: " + "; ".join(total["reasons"]), ""]
            return
        levels = exhibit.get("levels") or {}
        currency = f"{self.currency} " if self.currency else ""
        large = f"{currency}{_money(levels.get('large_loss'))}"
        very = levels.get("very_large_loss")
        self.lines += [
            f"[Analytic EAL comparisons]({self.repo}/{SummaryLink.SEVERITY}) for scenarios with an anchor at {large}."
            + (
                f" Only the two-anchor tail uses coherent stated counts at {currency}{_money(very)}."
                if very is not None
                else ""
            ),
            "",
        ]
        alternatives = total["eal_alternatives"]
        self.lines += _table(
            ("View", "Run laws", *(heading for _, heading in _ANCHOR_ALTERNATIVES)),
            [
                [
                    f"`{view}`",
                    _money(row.get("expected_annual_loss")),
                    *(
                        f"{_money(row[key].get('expected_annual_loss'), row[key]['status'])} ({_signed_percent(row[key].get('relative_effect'))})"
                        if row[key]["status"] == "available"
                        else _DASH
                        for key, _ in _ANCHOR_ALTERNATIVES
                    ),
                ]
                for view, row in alternatives.items()
            ],
        )
        for view, row in alternatives.items():
            self.row(
                "large_loss_anchor",
                view,
                "expected_annual_loss",
                subject="run",
                value=row.get("expected_annual_loss"),
                status="available"
                if _number(row.get("expected_annual_loss")) is not None
                else "unavailable",
            )
            for key, _ in _ANCHOR_ALTERNATIVES:
                for statistic, field in (
                    ("expected_annual_loss", "expected_annual_loss"),
                    ("relative_change", "relative_effect"),
                ):
                    self.row(
                        "large_loss_anchor",
                        view,
                        statistic,
                        subject=key,
                        value=row[key].get(field),
                        status=row[key]["status"],
                    )
        counts = [
            ("large_loss::stated", total["stated_large_count"]),
            ("large_loss::pooled", total["pooled_large_count"]),
            ("large_loss::modelled", total["modelled_large_count"]),
            ("large_loss::anchor_ignored", total["extrapolated_large_count"]),
            ("very_large_loss::stated", total["stated_very_large_count"]),
            ("very_large_loss::pooled", total["pooled_very_large_count"]),
            ("very_large_loss::modelled", total["modelled_very_large_count"]),
            (
                "very_large_loss::two_anchor",
                total["two_anchor_tail"]["very_large_count"],
            ),
        ]
        values = {subject: _count(value) for subject, value in counts}
        self.lines += [
            "",
            f"Expected annual incidents of at least {large}: {values['large_loss::stated']} stated, {values['large_loss::pooled']} after pooling, {values['large_loss::modelled']} under the run's laws and {values['large_loss::anchor_ignored']} with the anchor ignored."
            + (
                f" Of at least {currency}{_money(very)}: {values['very_large_loss::stated']} stated, {values['very_large_loss::pooled']} after pooling, {values['very_large_loss::modelled']} under the run's laws and {values['very_large_loss::two_anchor']} under the two-anchor tail."
                if very is not None
                else ""
            ),
            "",
        ]
        roles = total.get("very_large_law_roles") or {}
        if roles:
            self.lines += [
                "How each case's higher count enters the two-anchor tail: "
                + ", ".join(f"{count} `{role}`" for role, count in roles.items())
                + ".",
                "",
            ]
        for subject, value in counts:
            self.row(
                "large_loss_anchor",
                None,
                "expected_annual_count",
                subject=subject,
                value=value,
                status="available" if _number(value) is not None else "unavailable",
            )

    def plausibility(self) -> None:
        """The report-only plausibility checks (``NUM-PLAUSIBILITY``): each
        welfare EAL as a share of world output and, where the results carry
        the large-loss anchor exhibit, the numbers of large incidents the run
        implies."""
        table = (self.report.get("sensitivity_summary") or {}).get("plausibility")
        incidents = self._large_incidents()
        if not table and incidents is None:
            return
        self.lines += ["## Plausibility checks", ""]
        if table:
            self._world_output_shares(table)
        if incidents is not None:
            self._large_incident_counts(incidents)

    def _world_output_shares(self, table: Mapping[str, Any]) -> None:
        """Each scenario's welfare EAL, and the total, as a share of world
        output, flagged above the exhibit's thresholds."""
        output = table["reference"]
        if table["status"] != "available":
            self.lines += [
                f"Shares of world output unavailable: {table['reason']}",
                "",
            ]
            return
        flags = table["flags"]
        self.lines += [
            f"World output is {_money(output['value'])} {output['currency']} in {output['year']} (`{output['status']}`, {output['citation']}). "
            f"[Review flags]({self.repo}/{SummaryLink.FLAGS}) mark scenarios above {_percent(flags['leaf_share'])} or a total above {_percent(flags['total_share'])} (`{flags['status']}`).",
            "",
        ]
        if table.get("reference_year_note"):
            self.lines += [table["reference_year_note"], ""]
        rows = [("Total", table["total"]), *table["by_scenario"].items()]
        self.lines += _table(
            ("Scenario", "Welfare EAL", "Share of world output", "Flag"),
            [
                [
                    name if name == "Total" else f"`{name}`",
                    _money(row.get("expected_annual_loss"), row["status"]),
                    _percent(row.get("share_of_world_output")),
                    "flagged" if row.get("flagged") else "",
                ]
                for name, row in rows
            ],
        )
        for name, row in rows:
            self.row(
                "plausibility",
                "welfare",
                "share_of_world_output",
                subject="total" if name == "Total" else name,
                value=row.get("share_of_world_output"),
                label="flagged" if row.get("flagged") else None,
                status=row["status"],
                reason=row.get("reason"),
            )
        self.lines.append("")

    def _large_incidents(self) -> LargeIncidentTable | None:
        """The plausibility checks' table of large incidents, read from the
        large-loss anchor exhibit; None for results without the exhibit,
        which only a contextual setup carries."""
        anchor = (self.report.get("sensitivity_summary") or {}).get("large_loss_anchor")
        return None if anchor is None else large_incident_table(anchor)

    def _large_incident_counts(self, table: LargeIncidentTable) -> None:
        """The expected annual numbers of incidents at or above the large-loss
        level that the respondents stated and the run implies, in total and
        by scenario, with the review flags. A value the exhibit does not
        report is a dash whose reason ``gaps`` lists."""
        anchor = self.report["sensitivity_summary"]["large_loss_anchor"]
        large = self._large_loss_level(anchor)
        flags = table.flags
        self.lines += [
            f"[Annual incident counts]({self.repo}/{SummaryLink.SUMMARY}) at or above {large}. Flags mark modelled counts of at least {flags.leaf_annual_count:g} per scenario or {flags.total_annual_count:g} in total (`{flags.status}`).",
            "",
        ]
        rows = [
            ("Total", table.total),
            *((f"`{row.scenario_id}`", row) for row in table.scenarios),
        ]
        self.lines += _table(
            (
                "Scenario",
                "Stated",
                "After pooling",
                "Run laws",
                "P(at least one)",
                "Flag",
            ),
            [
                [
                    name,
                    _count(row.values["stated_large_count"]),
                    _count(row.values["pooled_large_count"]),
                    _count(row.values["modelled_large_count"]),
                    _probability(row.values["probability_at_least_one_large"]),
                    "flagged" if row.flagged else "",
                ]
                for name, row in rows
            ],
        )
        self.lines.append("")
        for _, row in rows:
            for statistic in LARGE_INCIDENT_STATISTICS:
                value = row.values[statistic]
                self.row(
                    "plausibility",
                    None,
                    statistic,
                    subject=row.scenario_id or "total",
                    value=value,
                    label="flagged"
                    if row.flagged and statistic == "modelled_large_count"
                    else None,
                    status="unavailable" if value is None else "available",
                    reason=row.reason(statistic),
                )

    def _large_incident_gaps(self) -> list[tuple[str, str, str]]:
        """The kind, reason and name of each value the large-incident table
        shows as a dash: a row without any value by its scenario, a single
        missing value by its scenario and statistic."""
        table = self._large_incidents()
        if table is None:
            return []
        found: list[tuple[str, str, str]] = []
        for row in (table.total, *table.scenarios):
            subject = row.scenario_id or "total"
            if row.unavailable is not None:
                found.append(("Large-incident counts", row.unavailable, subject))
            found += [
                ("Large-incident statistic", reason, f"{subject} {statistic}")
                for statistic, reason in row.missing.items()
            ]
        return found

    def eal_crosscheck(self) -> None:
        """The leaf EAL cross-check: its status counts, then each leaf's
        direct EAL judgment beside the EAL its own count and severity answers
        imply and the leaf's EAL in the run. The cases are rows of
        ``summary.csv`` only."""
        frequency = (self.report.get("sensitivity_summary") or {}).get(
            "frequency_estimate"
        )
        if not frequency or "eal_crosscheck" not in frequency:
            return
        check = frequency["eal_crosscheck"]
        statuses = check["cases_by_status"]
        view = "welfare"
        run = (frequency.get("views") or {}).get(view, {}).get("by_scenario") or {}
        self.lines += [
            "## Leaf EAL cross-check",
            "",
            f"A gap above {check['crosscheck_ratio']:g} times triggers a call (`eal_gap`). Cases by trigger: "
            + ", ".join(
                f"{count} {trigger}"
                for trigger, count in check["cases_by_trigger"].items()
            )
            + ". Cases: "
            + ", ".join(f"{count} {status}" for status, count in statuses.items())
            + f". {check['eal_crosscheck_unresolved']} declined or remain apart after revision; {check['eal_crosscheck_exhausted']} cross-check calls exhausted their validation attempts.",
            "",
            f"Compare direct `{view}` judgments with EAL implied by count and severity, then with [pooled run EAL]({self.repo}/{SummaryLink.POOLING}). See `summary.csv` for individual cases.",
            "",
        ]
        leaves = [
            _LeafEal(
                node_id=node_id,
                direct=_number(leaf.get("weighted_direct_eal")),
                implied=_number(leaf.get("weighted_implied_eal")),
                run=_number(
                    (run.get(leaf.get("scenario_id", node_id)) or {}).get("final")
                ),
                cases=len(leaf["cases"]),
                asked=sum(bool(row["triggers"]) for row in leaf["cases"]),
                apart=sum(
                    bool(row["eal_crosscheck_unresolved"]) for row in leaf["cases"]
                ),
            )
            for node_id, leaf in check["by_leaf"].items()
        ]
        leaves.sort(
            key=lambda leaf: (
                -_distance(_quotient(leaf.direct, leaf.run)),
                leaf.node_id,
            )
        )
        total = _LeafEal(
            node_id="**All leaves**",
            direct=_total([leaf.direct for leaf in leaves]),
            implied=_total([leaf.implied for leaf in leaves]),
            run=_total([leaf.run for leaf in leaves]),
            cases=sum(leaf.cases for leaf in leaves),
            asked=sum(leaf.asked for leaf in leaves),
            apart=sum(leaf.apart for leaf in leaves),
        )
        self.lines += _table(
            (
                "Leaf",
                "Direct EAL",
                "Implied EAL",
                "Run EAL",
                "Direct ÷ implied",
                "Direct ÷ run",
                "Cases asked",
                "Still apart",
            ),
            [
                [
                    name,
                    _money(leaf.direct),
                    _money(leaf.implied),
                    _money(leaf.run),
                    _ratio(_quotient(leaf.direct, leaf.implied)),
                    _ratio(_quotient(leaf.direct, leaf.run)),
                    f"{leaf.asked} of {leaf.cases}",
                    str(leaf.apart),
                ]
                for name, leaf in (
                    *((f"`{leaf.node_id}`", leaf) for leaf in leaves),
                    (total.node_id, total),
                )
            ],
        )
        self.lines.append("")
        for leaf in leaves:
            for statistic, value in (
                ("weighted_direct_eal", leaf.direct),
                ("weighted_implied_eal", leaf.implied),
            ):
                self.row(
                    "eal_crosscheck",
                    view,
                    statistic,
                    subject=leaf.node_id,
                    value=value,
                    status="available" if value is not None else "unavailable",
                )
        for node_id, leaf in check["by_leaf"].items():
            for row in leaf["cases"]:
                if row["status"] == "agreed":
                    continue
                ratio = _number(row["implied_to_direct_after"])
                self.row(
                    "eal_crosscheck",
                    view,
                    "implied_to_direct_ratio",
                    subject=f"{node_id}:{row['anchor_score']:g}:{row['respondent'][0]}",
                    value=ratio,
                    label=row["status"],
                    status="available" if ratio is not None else "unavailable",
                )

    def follow_up_effects(self) -> None:
        """What each follow-up call of the collection changed: the cases it
        was asked of, the answers it replaced and the EAL with those answers
        put back, from the ``frequency_estimate`` exhibit."""
        frequency = (self.report.get("sensitivity_summary") or {}).get(
            "frequency_estimate"
        )
        if not frequency or "follow_ups" not in frequency:
            return
        view = "welfare"
        effects = (frequency.get("views") or {}).get(view, {}).get(
            "follow_up_effects"
        ) or {}
        self.lines += [
            "## Effect of follow-up calls",
            "",
            f"Each row restores the answers replaced by that [follow-up]({self.repo}/{SummaryLink.COMPARISONS}) and shows `{view}` EAL before parent pooling.",
            "",
        ]
        table = []
        # In the order collection asks them; a results file sorts its keys.
        for kind, label in _FOLLOW_UPS.items():
            counts = frequency["follow_ups"][kind]
            effect = effects.get(kind) or {
                "status": "unavailable",
                "reason": f"The exhibit has no `{view}` view.",
            }
            available = effect["status"] == "available"
            before = effect.get("expected_annual_loss_before")
            after = effect.get("expected_annual_loss_after")
            change = effect.get("relative_change")
            table.append(
                [
                    label,
                    f"{counts['cases_asked']:,}",
                    f"{counts['answers_replaced']:,}",
                    _money(before),
                    _money(after),
                    _share(change),
                ]
            )
            for statistic in ("cases_asked", "answers_replaced"):
                self.row(
                    "follow_up_effects",
                    None,
                    statistic,
                    subject=kind,
                    value=counts[statistic],
                )
            for statistic, value in (
                ("expected_annual_loss_before", before),
                ("expected_annual_loss_after", after),
                ("relative_change", change),
            ):
                self.row(
                    "follow_up_effects",
                    view,
                    statistic,
                    subject=kind,
                    value=value,
                    status="available"
                    if available and _number(value) is not None
                    else "unavailable",
                    reason=effect.get("reason")
                    if not available
                    else None
                    if _number(value) is not None
                    else "The EAL before the follow-up is zero.",
                )
        self.lines += _table(
            (
                "Follow-up call",
                "Cases asked",
                "Answers replaced",
                "EAL before",
                "EAL after",
                "Change",
            ),
            table,
        )
        self.lines += [
            "",
            "A dash marks a follow-up that replaced no answer or whose EAL is unavailable; summary.csv gives each row's reason.",
            "",
        ]

    def hierarchy_pool(self) -> None:
        """What the taxonomy parents' pools changed: the parent cases pooled
        and not pooled, and the EAL before the pools, after them and with
        every category answer at weight one, from the ``frequency_estimate``
        exhibit. An instrument that asks no parents has no such section."""
        frequency = (self.report.get("sensitivity_summary") or {}).get(
            "frequency_estimate"
        ) or {}
        hierarchy = frequency.get("hierarchy")
        if not hierarchy:
            return
        view = "welfare"
        arms = (frequency.get("views") or {}).get(view, {}).get("by_arm") or {}
        pooled = sum(row["cases_pooled"] for row in hierarchy.values())
        not_pooled = sum(row["cases_not_pooled"] for row in hierarchy.values())
        eal: dict[str, float | None] = {}
        reasons: dict[str, str | None] = {}
        for statistic, name in _POOL_ARMS.items():
            arm = arms.get(name) or {
                "status": "unavailable",
                "reason": f"The exhibit has no `{view}` view.",
            }
            available = arm["status"] == "available"
            eal[statistic] = (
                _number(arm.get("expected_annual_loss")) if available else None
            )
            reasons[statistic] = None if available else arm.get("reason")
        before = eal["expected_annual_loss_before"]
        after = eal["expected_annual_loss_after"]
        ratio = _quotient(after, before)
        change = None if ratio is None else ratio - 1
        self.lines += [
            "## Effect of the taxonomy parents' pools",
            "",
            f"[Parent pooling]({self.repo}/{SummaryLink.POOLING}) applied to {pooled:,} of {pooled + not_pooled:,} parent cases for `{view}` EAL.",
            "",
        ]
        self.lines += _table(
            (
                "Parent cases pooled",
                "Parent cases not pooled",
                "EAL before the pools",
                "EAL after the pools",
                "Change",
            ),
            [
                [
                    f"{pooled:,}",
                    f"{not_pooled:,}",
                    _money(before),
                    _money(after),
                    _share(change),
                ]
            ],
        )
        self.lines += [
            "",
            f"Giving every parent answer weight one yields EAL of {_money(eal['expected_annual_loss_parents_only'])}. The run's EAL can fall outside the two extremes. See `summary.csv` for missing values.",
            "",
        ]
        for statistic, count in (
            ("cases_pooled", pooled),
            ("cases_not_pooled", not_pooled),
        ):
            self.row("hierarchy_pool", None, statistic, value=count)
        for statistic, value in eal.items():
            self.row(
                "hierarchy_pool",
                view,
                statistic,
                value=value,
                status="available" if value is not None else "unavailable",
                reason=reasons[statistic],
            )
        self.row(
            "hierarchy_pool",
            view,
            "relative_change",
            value=change,
            status="available" if change is not None else "unavailable",
            reason=None
            if change is not None
            else reasons["expected_annual_loss_before"]
            or reasons["expected_annual_loss_after"]
            or "The EAL before the pools is zero.",
        )

    def gaps(self) -> None:
        """Group equal reasons without changing individual CSV rows."""
        self.lines += ["## Unavailable, withheld and not requested", ""]
        grouped: dict[tuple[str, str], dict[str, list[str]]] = {}

        def gap(kind: str, status: str, reason: str, name: str) -> None:
            names = grouped.setdefault((kind, status), {}).setdefault(reason, [])
            if name not in names:
                names.append(name)

        for arm, result in self.report["arms"].items():
            if result.get("reason"):
                gap("Arm", "unavailable", result["reason"], arm)

        withheld: dict[str, dict[str, list[str]]] = {}
        counts: dict[str, int] = {}
        for view, metric in sorted(self.metrics.items()):
            if metric.get("status") != "available":
                gap("View", "unavailable", view_reason(metric, ""), view)
                continue
            if view.startswith("scenario::"):
                # Scenario EAL gaps are in the scenario table.
                continue
            for name, status in sorted(metric.get("statistics", {}).items()):
                if status["status"] == "withheld":
                    counts[view] = counts.get(view, 0) + 1
                    reason, detail = _withholding(
                        status["reason"] or "No reason recorded"
                    )
                    label = name.replace("tvar::", "TVaR ").replace("var::", "VaR ")
                    if detail:
                        label += f" ({detail})"
                    withheld.setdefault(reason, {}).setdefault(view, []).append(label)
                elif status["status"] != "available":
                    gap(
                        "Statistic",
                        status["status"],
                        status["reason"],
                        f"{view} {name}",
                    )
        coverage = self.report.get("coverage", {})
        for key, (field, statistic, kind) in _COVERAGE.items():
            for row in coverage.get(key, []):
                if row["status"] in {"available", "complete", "included"}:
                    continue
                reason = row.get("reason") or ""
                if key == "sensitivity_families":
                    reason = reason.replace(
                        f"--comparison-family {row[field]} or",
                        "`--comparison-family <name>` or",
                    )
                gap(kind, row["status"], reason, row[field])
                self.row(
                    "coverage",
                    None,
                    statistic,
                    subject=row[field],
                    label=row["status"],
                    reason=row.get("reason"),
                )
        for kind, reason, name in self._large_incident_gaps():
            gap(kind, "unavailable", reason, name)

        if withheld:
            self.lines += [
                f"**{_counted(sum(counts.values()), 'statistic', 'statistics')} withheld.** "
                + ", ".join(f"`{view}` ({count})" for view, count in counts.items()),
                "",
            ]
        for reason, views in withheld.items():
            affected: dict[str, list[str]] = {}
            for view, names in views.items():
                affected.setdefault(", ".join(names), []).append(view)
            details = ". ".join(
                f"{_names(group)} — {names}" for names, group in affected.items()
            )
            self.lines.append(f"- **{reason.rstrip('.')}.** {details}.")
        if withheld:
            self.lines.append("")
        for (kind, status), reasons in grouped.items():
            if kind == "Sensitivity family":
                count = sum(map(len, reasons.values()))
                self.lines += [
                    f"**Sensitivity families {status.replace('_', ' ')} ({count})**",
                    "",
                ]
                self.lines.extend(
                    f"- {_names(names)} — {reason}" for reason, names in reasons.items()
                )
            else:
                for reason, names in reasons.items():
                    self.lines.append(
                        f"- {kind} {status.replace('_', ' ')} ({len(names)}) — {_names(names)}. {reason}"
                    )
            self.lines.append("")
        if not grouped and not withheld:
            self.lines += ["Nothing is unavailable, withheld or not requested.", ""]

    def limitations(self) -> None:
        """Keep run and setup disclosures. Cite shared text once."""
        self.lines += [
            "## Limitations",
            "",
            f"See [model-wide limitations]({self.repo}/{LIMITATIONS_DOCUMENT}) and `results.json` for the full disclosures.",
            "",
        ]
        for group in grouped_limitations(self.report):
            if group.rows[0]["source"] == "model":
                continue
            # Omit only the standard lab definitions, keeping authored replacements.
            rows = [row for row in group.rows if row["text"] not in _LAB_DEFINITIONS]
            if not rows:
                continue
            self.lines += [f"### {group.title}", ""]
            gaps: dict[tuple[int, str], list[str]] = {}
            diagnostics: dict[tuple[str, str], list[str]] = {}
            for row in rows:
                text, reference = row["text"], row.get("reference")
                if text == LAB_LOSS_TAIL_LIMITATION:
                    text = (
                        f"[Annual business loss]({self.repo}/{SummaryLink.BUSINESS_LOSS}) "
                        "may be understated at high incident-count ranks. The model assumes "
                        "conditional independence from societal severity. The effect of "
                        "that assumption has not been assessed."
                    )
                if reference == COVERAGE_REGISTER_RELATIVE_PATH.as_posix():
                    # Only the selected scenarios vary in a register entry.
                    gap = re.fullmatch(
                        r"Registered coverage gap (\S+) of (.+?) "
                        r"\(([^;]+; (high|medium|low) materiality; [^)]+)\): .+",
                        text,
                    )
                    if gap:
                        key, scenarios, details, materiality = gap.groups()
                        priority = ("high", "medium", "low").index(materiality)
                        gaps.setdefault((priority, details), []).append(
                            f"`{key}` ({scenarios})"
                        )
                        continue
                # Combine scenarios only when every reported figure agrees.
                diagnostic = re.fullmatch(
                    r"Diagnostic only: (\d+) captured (\S+) (.+)", text
                )
                if diagnostic:
                    count, scenario, detail = diagnostic.groups()
                    diagnostics.setdefault((count, detail), []).append(scenario)
                    continue
                self.lines.append(
                    f"- {text}"
                    + (f" [Details]({self.repo}/{reference})" if reference else "")
                )
            if gaps:
                self.lines += [
                    f"The [coverage register]({self.repo}/{COVERAGE_REGISTER_RELATIVE_PATH}) gives each gap's rationale and sensitivity treatment. Affected scenarios appear in parentheses.",
                    "",
                ]
                for (_, details), entries in sorted(gaps.items()):
                    heading = details.replace("_", " ").replace(";", ",").capitalize()
                    self.lines.append(f"- **{heading}**")
                    self.lines.extend(f"  - {entry}" for entry in entries)
            for (count, detail), scenarios in diagnostics.items():
                self.lines.append(
                    f"- Diagnostic only. For each of {_names(scenarios)}, {count} captured {detail}"
                )
            self.lines.append("")


def _captioned(lines: Sequence[str], caption: str) -> list[str]:
    """``lines`` with ``caption`` as a paragraph of its own above every table."""
    captioned: list[str] = []
    for index, line in enumerate(lines):
        following = lines[index + 1] if index + 1 < len(lines) else ""
        if line.startswith("| ") and following.startswith("| ---"):
            captioned += [caption, ""]
        captioned.append(line)
    return captioned


def results_summary(report: Mapping[str, Any]) -> tuple[str, list[dict[str, object]]]:
    """Return the Markdown summary and its long-format CSV rows.

    ``report`` is a whole report, with its exhibits; a report read from
    ``results.json`` alone is refused, because its summary would leave the
    exhibits out without saying so."""
    require_exhibits(report)
    summary = _Summary(report)
    summary.header()
    summary.headline()
    summary.scenario_contributions()
    summary.scenario_groups()
    summary.domain_tiers()
    summary.exceedance()
    summary.parameter_band()
    summary.respondent_dispersion()
    summary.respondent_sampling()
    summary.tvar()
    summary.sensitivity()
    summary.large_loss_anchor()
    summary.eal_crosscheck()
    summary.follow_up_effects()
    summary.hierarchy_pool()
    summary.excluded_samples()
    summary.plausibility()
    summary.gaps()
    summary.limitations()
    lines = _captioned(summary.lines, summary.caption)
    return "\n".join(lines).rstrip() + "\n", summary.rows


def write_results_summary(*, results_path: Path, output: Path) -> Path:
    """Write ``summary.md`` and ``summary.csv`` for one results file, which
    must be a current results.json whose content matches its analysis
    identity, with its diagnostics file beside it (``load_results``)."""
    require_new_evidence_output(output)
    markdown, rows = results_summary(load_results(results_path, diagnostics=True))
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=CSV_FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    output.mkdir(parents=True)
    (output / "summary.md").write_text(markdown, encoding="utf-8")
    (output / "summary.csv").write_text(buffer.getvalue(), encoding="utf-8")
    return output / "summary.md"
