# Adding a scenario

Start with an unestimated [taxonomy leaf](taxonomy.md#which-categories-have-estimates). If you need to create a leaf or change its boundary, [revise the split](../methodology.md#adding-or-changing-a-split) first.

## Checklist

1. In the [hierarchy contract](../contracts/scenarios/hierarchy-contract.yaml), remove the leaf's `unestimated_disposition` and update `display_summary` and `display_prose`. Each estimated leaf must belong to exactly one scenario.
2. Copy a scenario of the same origin to `scenarios/<origin>/<id>.yaml` and fill in [the scenario fields](#the-scenario-file).
3. Add a generation and a `scope_expansion` transition to [the lineage register](../registries/scenario_lineage.yaml). Use the `scenario_roster_sha256` the validator prints. Set `current_taxonomy_version` and the scenario's `lineage.introduced_in` to the new generation ([example](#the-lineage-entries)).
4. Record [coverage gaps](#coverage-gaps). Results list them among the scenario's limitations.
5. Under `scenarios` in [the source cards file](../data/elicitation_source_cards.yaml), map the scenario ID to its card IDs in display order, or `[]` for none. Category questions also quote these cards. Follow the file header for new `cards` and reference each at least once.
6. Regenerate the [catalog](../scenarios/scenario_catalog.json), [explorer](taxonomy-explorer.html) and documented counts, then review the diff.

```sh
uv run --frozen python scripts/validate_scenario_library.py --fix
uv run --frozen python scripts/validate_scenario_library.py
```

`--fix` updates only the marked numbers in Markdown. Review the [scenario list](taxonomy.md#reading-the-taxonomy-by-risk-domain), [unestimated leaves](taxonomy.md#which-categories-have-estimates), [tree](../methodology.md#tree), [coverage assessment](taxonomy-coverage.md), [tail classes](../methodology.md#tail-classes), [severity policy](../scenarios/severity_governance_policies.yaml) and register entries [`HIER-REMAINDER`](../assumptions.md#hier-remainder) and [`SEV-GPD-SHAPE`](../assumptions.md#sev-gpd-shape).

Run the [repository checks](../TESTING.md#repository-checks). Update tests that name affected scenarios and explain the changes in the pull request. Including a new scenario in a study requires collecting answers for it.

### Coverage gaps

Add the scenario to the relevant rows of [`coverage_gaps.yaml`](../registries/coverage_gaps.yaml), including any other known gaps.

| Row | When to include it |
| --- | --- |
| `unestimated_loss_layer` | Exactly once. Estimate the importance of incidents below the threshold in `materiality`. Use the shared low-materiality row if few incidents fall below it. |
| `evidence_population_quality` | Always. Choose or create a `gap_id` ending in `_evidence_population` that describes the evidence. |
| `ungoverned_exposure_denominator` | Any [exposure base](#exposure-bases) uses `basis: normalisation`. |
| `threat_model_absent` | Until the scenario has a [threat model](threat-models.md). |

## The scenario file

The loader reports unknown fields and validation errors by file and field.

| Field | What to author |
| --- | --- |
| `id`, `name`, `node_ids` | A unique ID, display name and the leaves covered. Multiple leaves must share an origin, AI role and risk domain. The tree supplies the domain. |
| `lineage.introduced_in` | Generation that added the scenario |
| `description` | Short summary without repeating the population definition |
| `frequency_semantics` | `counting_identity`, `terminal_event_unit` and `year_rule`. Use `{{admission}}` once in the terminal unit. Keep monetary amounts out of this field, the attribution rule and the event chain. |
| `attribution_nexus` | `kind` and the `terminal_qualification` linking the incident to the provider |
| `severity_occurrence_scope` | Gross loss of one incident. Include exactly one `{{loss_component:<cell_id>}}` marker per tracked cell. |
| `severity_governance` | `policy: governed_tail_shape`, `tail_class`, a one-line `tail_class_rationale` and `cap_posture` unless the class sets the endpoint. Add exclusions in `severity_scope_exclusions` and sources in `evidence_refs` (URL, citation or repository file and heading). |
| `estimand_composition` | Choose [`standard` or `private_claims`](../scenarios/composition_rosters.yaml) with optional `loss_forms` overrides, or supply `status`, `rationale`, `evidence` and `cells`. A tracked cell has both `loss_type` and `attachment_basis`. |
| `event_chain` | An `opportunity`, exposure bases for `public` and `internal` access and one to four distinct `stages` before the terminal unit |
| `facets` | Reporting classifications. For assistance to an attacker use `deployment_control_mode: any_copy`. |
| `occurrence_unit_id` | Name of the counted unit |
| `empirical_grounding` | Evidence for this population and its limits, as displayed in the catalog |

The hierarchy supplies the admission threshold and severity floor. The tail policy supplies the shape, any class endpoint and the sensitivity range.

### Exposure bases

Name the unit in the singular and give its `count` and a one-sentence `derivation` for respondents. A `fixed` count comes from the scenario. A `derived` count multiplies `consumer_weekly_users`, `paying_business_customers` or `lab_staff` by `factor`. For example, “1,000 lab staff” uses the derivation “divided by 1,000”.

Set `basis` according to how you know the count.

- `data` means a cited source measures the count or its share of a scale.
- `judgment` means the author estimates the population that gives rise to opportunities.
- `normalisation` means the base only measures lab size. The opportunity rate must account for exposure. The [limitations page](limitations.md#7-the-model-quantifies-selected-populations-only) counts scenarios with this basis.

## The lineage entries

Generations run from `r1` to `r2` and so on. Replace `<current>` with the existing `current_taxonomy_version` and `<next>` with the next unused generation.

```yaml
current_taxonomy_version: "<next>"

generations:
  # Earlier generations stay.
  - version: "<next>"
    established: "<date>"
    scenario_roster_sha256: "<digest the validator prints>"
    description: >-
      The <current> roster and <id>, which estimates <leaf>.

transitions:
  - transition_id: "add_<id>"
    kind: "scope_expansion"
    executed_in: "<next>"
    successor_ids: ["<id>"]
    evidence_staling: "none"
    rationale: >-
      No scenario estimated <leaf>. Other scenarios keep their existing populations.
```

Quote dates and supply every field shown. Only `scope_expansion` omits `predecessor_ids`. The other kinds (`split`, `merge`, `carve_out` and `refinement`) require them. Set `evidence_staling` to `none`, `denominator` or `all`.

Validation checks the digest, generations and scenario IDs. Check manually that every roster change has a transition. [`taxonomy_identity.py`](../src/catmodel/scenarios/taxonomy_identity.py) defines the entries and `retired_scenarios`.

## Changing a scenario

| Change | Action |
| --- | --- |
| Population, counted unit or event chain, including exposure unit, count rule or derivation | Recollect answers. Earlier captures fail validation. |
| Description, counted unit, loss scope, attribution rule or chain | Review any existing threat model against the new definition. Record the digest printed by validation after the content matches. |
| Audit-only fields, such as an exposure base's `basis`, `rationale` and `source`, a cell's `rationale`, `empirical_grounding` or `facets` | Earlier answers remain usable if the questions are unchanged. |
| Rename, split, merge or retirement | Register a generation, update `transitions` or `retired_scenarios`, and revise coverage gaps and source-card IDs. |
