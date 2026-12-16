# Incident loss ownership and financial views

Suppose a customer spends USD 200,000 responding to one incident. The lab reimburses USD 50,000 and pays a USD 20,000 fine. Assume no other costs.

| View | Loss | Why |
| --- | ---: | --- |
| Gross | USD 220,000 | The customer's cost plus the fine. Reimbursement pays for part of an existing loss. |
| Societal harm | USD 200,000 | The response used real resources. The fine and reimbursement transfer money between parties. |
| Lab loss | USD 70,000 | The lab paid the reimbursement and the fine. |

**The views overlap.** Compare them side by side. Adding them counts some losses twice.

## Loss and view definitions

The model uses the same incidents and simulated years for each view. Each incident has one outcome, which can include several loss components. A component ID identifies one distinct loss, even if several providers contributed. Matching names, distributions or row numbers cannot establish that two losses are the same.

| View | What counts |
| --- | --- |
| `gross` | All distinct components once before recovery, including fines and transfers, plus [annual lab business loss](#lab-economic-loss) |
| `welfare` | Resource costs, monetary injury valuations and appropriated assets such as stolen funds. Ordinary transfers cancel. |
| `net_resource_cost` | Resource costs and monetary injury valuations only |
| `lab_loss::<lab_id>` | A named lab's costs and liabilities before recoveries |
| `provider_contribution` | Each component in full for each contributing provider. Contributions overlap. |
| `scenario::<id>::<measure>` | One scenario's `gross`, `welfare` or `net_resource_cost`. The measure is required. |
| `financial` | Payments after applying [liability, coverage and policy terms](#financial-routing) |
| `oep_gross` | The year's largest single initiating incident by gross loss |
| `oep_financial` | The largest payment for one policy occurrence, summed across contracts sharing its ID, after occurrence terms and before annual terms |

### Which costs belong together?

- **Match the population.** Component shares divide the capped total. Additive components sit outside it. A total for stolen funds alone excludes response costs, and paid claims cover only a subset of injuries. Missing composition can leave gross known while other views are unavailable.
- **Count business interruption once.** USD 100 in lost revenue less USD 60 in avoided costs plus USD 10 in extra response resources costs the business USD 50. Exclude any capitalized value of the same cash flows. If another business fully replaces the lost production within the measured population, only the USD 10 remains in societal harm.
- **Separate contribution from attribution.** `contributor_ids` counts the entire component against each contributing provider. `attribution_weights` divide it into shares summing to one. Neither establishes legal liability or recovery. A different ownership assumption requires its own compatible distributions and results.

## Lab economic loss

A [lab study](../methodology.md#the-equation) assigns the lab its own costs, including defense and fines, plus a [compensation share](../assumptions.md#acc-lab-bearer) of everyone else's. For each scenario and source status, the simulation also draws one [business loss](../assumptions.md#acc-lab-annual-business-loss) in any year with at least one incident.

```text
lab loss = Σ_incidents min(lab's own costs + compensation, cap)
         + 1{count ≥ 1} × min(annual business loss, cap)
```

The [cap](../assumptions.md#sev-lab-cap) is USD 1 trillion or the tail-class endpoint if lower. It applies separately to each incident and to the annual business loss, so a year's total can exceed it. Any excess borne by creditors, counterparties or victims leaves societal harm unchanged.

Lost revenue and franchise value largely reflect transfers to competitors and customers. Annual business loss enters only the lab and gross views, including their breakdowns. It affects neither incident admission nor `oep_gross`. [Missing lab-loss estimates](../methodology.md#missing-lab-losses) affect those same lab and gross views.

In [authored setups](../src/catmodel/contracts/components.py), `lab_loss_weights` gives each lab's full share of a component. A missing or null map means unknown. An omitted lab in a supplied map has zero weight. The incident kernel stores each lab’s `episode_cap` in `lab_losses` with an aggregate amount of zero. An authored `AggregateLabLossLaw` can add a fixed or random amount per incident before applying the cap. A consolidated group needs one explicit allocation. Pooled amounts must share a currency and valuation basis.

## Financial routing

Only [hand-authored setups](setup-run-results.md#frozen-workflow) can include insurance contracts.

- **Eligibility.** A policy membership links a contract and component. The insured must have a legal obligation for that component. The payment fraction cannot exceed the obligation.
- **Total.** The model sums contracts without coordination (`SUM_UNCOORDINATED_CONTRACT_EXPOSURE`). Payments can exceed gross loss.
- **Timing.** Contracts cover eventual losses from incidents originating in the study year, with no separate [trigger or reporting limit](../assumptions.md#fin-trigger).
- **Terms.** Retentions and limits are [fixed amounts](../assumptions.md#fin-nominal-terms) in the population's currency and valuation basis. The model omits claim inflation before settlement. Expenses outside a limit can leave payments unbounded.

A change to occurrence grouping requires a new simulation. The model does not support treaty identity, hours clauses, reinstatements or inuring order.
