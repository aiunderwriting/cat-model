# Reading the AI loss taxonomy

Use the [scenario list](#reading-the-taxonomy-by-risk-domain) to find a definition. To follow a decision through the tree, open the [interactive explorer](taxonomy-explorer.html) locally. GitHub shows its source. The explorer's sector, harm and intervention filters overlap, so their totals cannot be added.

## What gets classified

An incident is one root cause, campaign, defect or matter. To qualify, its gross losses must reach USD 100,000 across all parties before recovery. The process responsible for the largest share of the loss determines its leaf. Count the whole incident there once, including claims, fines and response costs. [The classification rules](../methodology.md#loss-taxonomy) cover ties and exceptions.

Suppose a breach at a digital-asset custodian leads to USD 20 million in stolen customer assets, USD 12 million in response and operating costs, a USD 2 million fine and a class action. The attacker moved the funds after gaining access, so this is one `compromise_organizations` incident. The fine adds to [gross loss](incident-accounting.md#loss-and-view-definitions) and carries zero weight in `welfare`.

## How to read the tree

Each split asks one question. Follow the answers from the root to a leaf. The [hierarchy contract](../contracts/scenarios/hierarchy-contract.yaml) defines each node and explains each split in `split_rationale`. See the [review criteria](../methodology.md#adding-or-changing-a-split) before changing one.

| What started it | Short description |
| --- | --- |
| Deliberate misuse | A person attacks with material help from AI, commandeers or tampers with someone else's AI, or attacks the AI as an asset. |
| AI failure | AI deployed for its intended purpose errs, acts against its deployer's intent, fails as a service or acts against its developer's control. |
| Provider conduct | An authority or private claimant challenges the provider's own development, data, product, marketing or disclosure conduct. |
| Other origin | The complete history has no named origin. |

### Deliberate misuse

- **Compromise or fraud?** Handing over credentials can lead to system compromise. A victim deceived into transferring value is a fraud victim. Compromise splits by the intended target, with a separate leaf for self-propagating code.
- **Whose model acted?** Commandeering another principal's AI through its inputs is input hijack. Using a model to help with one's own attack falls under assistance if it passes the [materiality test](../methodology.md#loss-taxonomy).
- **Was the AI the target?** An attack on the provider's own model or service belongs to the asset branch, even when the attacker had model help.

### AI failure

- Classify by the authority the AI exercised. An agent, a bounded decision system, a physical controller and advice a person acts on have different roles. Automation alone doesn't decide the role.
- An unavailable service or stale or malformed response is a service failure. Classify plausible but wrong output by how people used it.
- Harm from engaging with the model itself has its own leaf, regardless of topic.

### Provider conduct

A claim about a discrete incident follows that incident. For claims about the provider's own conduct, use the defining allegation. Contract claims over personal data fall under privacy. Those over nonpersonal data fall under other allegations. Government suits count as enforcement. Ordinary commercial contract disputes fall outside scope.

## Which categories have estimates

The tree has <!-- scenario-count:nodes -->51<!-- /scenario-count --> nodes (<!-- scenario-count:splits -->14<!-- /scenario-count --> splits and <!-- scenario-count:leaves -->37<!-- /scenario-count --> leaves). The <!-- scenario-count:cells -->32<!-- /scenario-count --> scenarios currently estimate <!-- scenario-count:leaves.estimated -->32<!-- /scenario-count --> leaves, one each. The contract also permits a scenario to cover a disjoint union of leaves.

- **Unestimated.** The tree names <!-- scenario-count:leaves.unestimated -->4<!-- /scenario-count --> populations without estimates. These are other assisted processes, other service failures (including accidental disclosure), other AI failures and other provider conduct.
- **Unsupported.** “Other origin” covers complete histories with no named origin. No scenario can claim it.

Each scenario's [event chain](../methodology.md#event-populations-and-frequency) starts with opportunities and ends with qualifying incidents. A campaign could lead to either compromise or fraud, so opportunity counts can overlap. Only the final incidents add across leaves.

The [gap register](../registries/coverage_gaps.yaml) supplies scenario limitations in results. The [lineage register](../registries/scenario_lineage.yaml) tracks [changes to the roster](adding-a-scenario.md).

## Reading the taxonomy by risk domain

Results sum expected annual loss by <!-- scenario-count:risk_domains -->8<!-- /scenario-count --> risk domains. Each domain groups whole scenarios for reporting. A narrower threat such as ransomware can span several scenarios and has no separate total.

| Risk domain | Code | Count | Scenario definitions |
| --- | --- | ---: | --- |
| Cyber and fraud | `cyber` | <!-- scenario-count:cells.cyber -->10<!-- /scenario-count --> | Compromise of [critical infrastructure](../scenarios/misuse/compromise_critical_infrastructure.yaml), [other organizations](../scenarios/misuse/compromise_organizations.yaml) and [individuals](../scenarios/misuse/compromise_individuals.yaml) or by [self-propagating code](../scenarios/misuse/compromise_self_propagating.yaml).<br>Fraud against [individuals](../scenarios/misuse/fraud_individuals.yaml) and [organizations](../scenarios/misuse/fraud_organizations.yaml).<br>[Input hijack](../scenarios/misuse/input_hijack.yaml), [tampering](../scenarios/misuse/component_tampering.yaml), [model artifact theft or leak](../scenarios/misuse/model_asset_compromise.yaml), [attack on the AI service](../scenarios/misuse/ai_service_attack.yaml) |
| CBRN weapons | `cbrn` | <!-- scenario-count:cells.cbrn -->4<!-- /scenario-count --> | [Expert biological programs](../scenarios/misuse/cbrn_biological_expert.yaml), [novice biological programs](../scenarios/misuse/cbrn_biological_novice.yaml), [chemical](../scenarios/misuse/cbrn_chemical.yaml), [radiological or nuclear](../scenarios/misuse/cbrn_radiological_nuclear.yaml) |
| Influence operations | `influence` | <!-- scenario-count:cells.influence -->1<!-- /scenario-count --> | [Influence](../scenarios/misuse/influence_manipulation.yaml) |
| Agent and physical-control failures | `agent` | <!-- scenario-count:cells.agent -->2<!-- /scenario-count --> | [Agent actions for a deployer](../scenarios/failure/agent_actions_for_deployer.yaml) and [physical equipment control](../scenarios/failure/physical_equipment_control.yaml) |
| Erroneous outputs and harm to users | `eo` | <!-- scenario-count:cells.eo -->7<!-- /scenario-count --> | [Bounded decision errors](../scenarios/failure/bounded_decision_errors.yaml) and [harm from engagement](../scenarios/failure/engagement_harm.yaml).<br>Reliance on [health](../scenarios/failure/output_reliance_health.yaml), [legal](../scenarios/failure/output_reliance_legal.yaml), [financial](../scenarios/failure/output_reliance_financial.yaml), [software](../scenarios/failure/output_reliance_software.yaml) and [other](../scenarios/failure/output_reliance_other.yaml) output |
| Service failures | `svc` | <!-- scenario-count:cells.svc -->1<!-- /scenario-count --> | [Service outage or degradation](../scenarios/failure/service_outage_degradation.yaml) |
| Loss of developer control | `loss_of_control` | <!-- scenario-count:cells.loss_of_control -->1<!-- /scenario-count --> | [Loss of developer control](../scenarios/failure/developer_control_loss.yaml) |
| Regulatory and legal action | `regulatory` | <!-- scenario-count:cells.regulatory -->6<!-- /scenario-count --> | [Government designation or restriction](../scenarios/conduct/government_designation.yaml) and [enforcement](../scenarios/conduct/enforcement_matter.yaml).<br>Private claims over [copyright and IP](../scenarios/conduct/private_claims_copyright_ip.yaml), [privacy](../scenarios/conduct/private_claims_privacy.yaml), [product and consumer harm](../scenarios/conduct/private_claims_product_consumer.yaml) and [other allegations](../scenarios/conduct/private_claims_other.yaml) |

Leaves inherit `risk_domain` from the tree. Of the [leaves without estimates](#which-categories-have-estimates), other service failures belong to `svc` and other provider conduct to `regulatory`. The rest have no domain.

## Severity tiers

Tiers describe the size of an incident within its leaf. Sum gross losses across all parties before recovery in policy-start USD.

| Tier | Gross loss | Contract field | Use |
| --- | --- | --- | --- |
| Admitted | At least USD 100,000 | `admission` | Every leaf counts only admitted incidents. |
| Large | At least USD 1 billion | `large_loss_levels.large_loss` | The expected annual count can anchor the [severity tail](../methodology.md#large-loss-anchor) above p99. |
| Very large | At least USD 100 billion | `large_loss_levels.very_large_loss` | The stated count enters only the two-anchor comparison. |

The `large_loss_anchor` analysis compares stated and modeled counts. The [summary](setup-run-results.md#readable-summary) groups counts by risk domain. See how the levels compare with [published thresholds](taxonomy-coverage.md#names-used-elsewhere).

## Open boundary cases

These cases illustrate ambiguous or surprising classifications. The [boundary fixture](../tests/fixtures/taxonomy_boundary_cases.yaml) records resolved cases.

1. A model that sabotages its developer's research and is caught internally is a loss-of-control incident only if it defeated a monitor or control in place. Otherwise it is an agent or reliance incident, so the leaf depends on the lab's monitoring ([definition](../scenarios/failure/developer_control_loss.yaml)).
2. An attacker's own autonomous agent that runs an intrusion end to end lands in the same compromise leaf as an attack that used AI-written phishing. System compromise splits by target, and autonomy is not a split.
3. A weapons program that steals model weights and then uses them meets two rules. The program "owns its supporting intrusion", while theft of model artifacts is the asset branch, and no rule says which governs (conventions 2 and 7).
4. Self-exfiltration followed by months of self-funded replication is one loss-of-control incident, with one severity draw, dated to its first loss ([counted units](../methodology.md#counted-units)).
5. When agents built on several labs' models interact, whether the result is one incident or several is undefined (convention 1). Each lab whose model meets a scenario's conditions counts it whole.
6. An accidental release from legitimate research that a correctly working model assisted has no named origin. It falls to "other origin", which has no estimate (convention 8).

## Coverage against broader risk inventories

The [coverage assessment](taxonomy-coverage.md) maps the tree to MIT, AIUC-1, NIST and OWASP inventories and identifies unquantified harms.
