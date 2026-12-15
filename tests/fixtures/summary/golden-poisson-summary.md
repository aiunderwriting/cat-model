# Results summary: Hand-checkable compound Poisson golden example

> **Evidence basis: stipulated inputs.** The setup's author stipulated every input; none is observed, fitted or elicited. The numbers show the software at work and are not a risk estimate.

Run finished. No alternatives were planned. All 4 requested views are available for the reference arm. No sensitivity comparisons ran (0 of 18 applicable families).

- **Setup:** `golden-poisson` (scope `golden-poisson`)
- **Study period:** 2027-01-01 to 2028-01-01 (forecast as of 2027-01-01; data cutoff 2027-01-01)
- **Scenarios (1):** `golden`
- **Studied model:** Example model (`model`, revision `r1`, hypothetical)
- **Currency and monetary basis:** USD (USD at study start before recovery)
- **Reference arm:** `reference`
- **Analysis:** `<analysis>`

## Headline

- **What is counted.** Only the study year and scenarios above. [Other populations](https://github.com/aiunderwriting/cat-model/blob/main/docs/limitations.md#7-the-model-quantifies-selected-populations-only) remain unquantified.

_Basis: stipulated inputs, not a risk estimate._

| Measure | View | EAL | Parameter band, independent ranks, p5 to p95 | Status |
| --- | --- | --- | --- | --- |
| Gross component loss | `gross` | 14 USD | 14 to 14 | available |
| Insured payment | `financial` | 5 USD | not reported | available |

[Expected annual loss (EAL)](https://github.com/aiunderwriting/cat-model/blob/main/docs/setup-run-results.md#readable-summary) is rounded to two significant figures here. A dash means unavailable or not requested. `withheld` means the simulation could not support the estimate.

## Expected annual loss by scenario

[Scenario contributions](https://github.com/aiunderwriting/cat-model/blob/main/methodology.md#scenario-contributions) to `gross` EAL.

_Basis: stipulated inputs, not a risk estimate._

| Scenario | EAL | Share of EAL | Note |
| --- | --- | --- | --- |
| `golden` | — | — | not_requested: The view was not requested. |
| unallocated | — | — | Needs the pooled EAL and every scenario's EAL. |
| total (pooled view) | 14 | 100.0% |  |

## Annual aggregate loss (AEP), illustrative

[1-in-N losses](https://github.com/aiunderwriting/cat-model/blob/main/docs/research-results.md#curves-and-uncertainty) are single-year quantiles at 1 − 1/N. P(L > 0) is the probability of a loss.

_Basis: stipulated inputs, not a risk estimate._

| View | EAL | P(L > 0) | 1-in-10 | 1-in-100 | 1-in-200 | 1-in-250 |
| --- | --- | --- | --- | --- | --- | --- |
| `financial` | 5.03 | 0.0954 | withheld | 50 | withheld | withheld |
| `gross` | 14 | 0.3961 | withheld | withheld | withheld | withheld |

## Largest single occurrence in a year (OEP), illustrative

_Basis: stipulated inputs, not a risk estimate._

| View | EAL | P(L > 0) | 1-in-10 | 1-in-100 | 1-in-200 | 1-in-250 |
| --- | --- | --- | --- | --- | --- | --- |
| `oep_financial` | 4.77 | 0.0954 | withheld | 50 | 50 | 50 |
| `oep_gross` | 12.5 | 0.3961 | withheld | 100 | 100 | 100 |

## EAL parameter band

The [band](https://github.com/aiunderwriting/cat-model/blob/main/methodology.md#pooling-and-parameter-uncertainty) reflects uncertainty in counts and respondents' judgments. Independent ranks use 131,072 draws per respondent (seed 20261029). Quantiles with 95% half-width above 10.0% are withheld. Comonotone ranks move together.

_Basis: stipulated inputs, not a risk estimate._

| View | EAL | Independent p5 | p50 | p95 | Comonotone p5 | p50 | p95 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `gross` | 14 | 14 | 14 | 14 | 14 | 14 | 14 |

## Respondent sampling

Unavailable: No state of the setup is a respondent sample.

## Tail value at risk, illustrative

At level α, [VaR](https://github.com/aiunderwriting/cat-model/blob/main/docs/glossary.md#terms) is the loss quantile and TVaR averages the worst 1 − α of years. [Intervals](https://github.com/aiunderwriting/cat-model/blob/main/methodology.md#numerical-execution-and-outputs) measure numerical error. β is the control-variate coefficient.

_Basis: stipulated inputs, not a risk estimate._

| View | Level | VaR (95% interval) | TVaR (95% interval) | β (basis) | Years beyond VaR |
| --- | --- | --- | --- | --- | --- |
| `financial` | 0.9 | withheld | 50.3 (48.1–52.4) | 0 (no exact mean) | 1908 |
| `financial` | 0.95 | 50 (50–50) | 55.1 (53.8–56.5) | 0 (no exact mean) | 98 |
| `financial` | 0.98 | 50 (50–50) | 62.9 (59.6–66.2) | 0 (no exact mean) | 98 |
| `financial` | 0.99 | 50 (50–50) | 75.7 (69.2–82.3) | 0 (no exact mean) | 98 |
| `financial` | 0.995 | withheld | 101 (94.6–108) | 0 (no exact mean) | 98 |
| `financial` | 0.996 | withheld | withheld | 0 (no exact mean) | 5 |
| `financial` | 0.999 | withheld | withheld | 0 (no exact mean) | 5 |
| `gross` | 0.9 | withheld | 105 (104–106) | 0.741 (regression) | 1926 |
| `gross` | 0.95 | 100 (100–100) | 118 (116–120) | 0.137 (regression) | 688 |
| `gross` | 0.98 | 110 (110–110) | 137 (133–142) | 0.1 (regression) | 209 |
| `gross` | 0.99 | withheld | withheld | 0.0854 (regression) | 118 |
| `gross` | 0.995 | withheld | withheld | 0.0752 (regression) | 99 |
| `gross` | 0.996 | withheld | withheld | 0.0114 (regression) | 43 |
| `gross` | 0.999 | withheld | withheld | 0.0071 (regression) | 13 |
| `oep_financial` | 0.9 | withheld | 47.7 (46–49.4) | 0 (no exact mean) | 1908 |
| `oep_financial` | 0.95 | 50 (50–50) | 50 (50–50) | 0 (no exact mean) | 0 |
| `oep_financial` | 0.98 | 50 (50–50) | 50 (50–50) | 0 (no exact mean) | 0 |
| `oep_financial` | 0.99 | 50 (50–50) | 50 (50–50) | 0 (no exact mean) | 0 |
| `oep_financial` | 0.995 | 50 (50–50) | 50 (50–50) | 0 (no exact mean) | 0 |
| `oep_financial` | 0.996 | 50 (50–50) | 50 (50–50) | 0 (no exact mean) | 0 |
| `oep_financial` | 0.999 | 50 (50–50) | 50 (50–50) | 0 (no exact mean) | 0 |
| `oep_gross` | 0.9 | withheld | 95.9 (92.8–99) | 0 (no exact mean) | 1908 |
| `oep_gross` | 0.95 | 100 (100–100) | 100 (100–100) | 0 (no exact mean) | 0 |
| `oep_gross` | 0.98 | 100 (100–100) | 100 (100–100) | 0 (no exact mean) | 0 |
| `oep_gross` | 0.99 | 100 (100–100) | 100 (100–100) | 0 (no exact mean) | 0 |
| `oep_gross` | 0.995 | 100 (100–100) | 100 (100–100) | 0 (no exact mean) | 0 |
| `oep_gross` | 0.996 | 100 (100–100) | 100 (100–100) | 0 (no exact mean) | 0 |
| `oep_gross` | 0.999 | 100 (100–100) | 100 (100–100) | 0 (no exact mean) | 0 |

## Sensitivity

No executed sensitivity is ranked (comparison coverage `not_requested`).

Dependence bracket unavailable: The reference capture lacks an available view for every scenario; no partial portfolio dependence reference is substituted.

## Plausibility checks

World output is 135T USD in 2027 (`OK`, IMF World Economic Outlook database, October 2026 edition (GDP at current prices in US dollars, World), read from the database on 2026-11-11: USD 111.906 trillion in 2024, 118.485 trillion in 2025, 128.004 trillion in 2026 and 135.093 trillion in 2027. The 2027 value is the IMF's projection, not an outturn. USD 130 to 140 trillion is a reporting sensitivity, not a forecast interval.). [Review flags](https://github.com/aiunderwriting/cat-model/blob/main/assumptions.md#num-plausibility) mark scenarios above 0.1% or a total above 1% (`INITIAL_ESTIMATE`).

_Basis: stipulated inputs, not a risk estimate._

| Scenario | Welfare EAL | Share of world output | Flag |
| --- | --- | --- | --- |
| Total | — | — |  |
| `golden` | — | — |  |

## Unavailable, withheld and not requested

**17 statistics withheld.** `financial` (6), `gross` (9), `oep_financial` (1), `oep_gross` (1)

- **Fewest years at or above VaR in 16 batches (20000 years per state, minimum 10 per batch).** `financial` — TVaR 0.996 (3), TVaR 0.999 (3), VaR 0.996 (3), VaR 0.999 (3). `gross` — TVaR 0.99 (8), TVaR 0.995 (4), TVaR 0.996 (3), TVaR 0.999 (1), VaR 0.99 (8), VaR 0.995 (4), VaR 0.996 (3), VaR 0.999 (1).
- **95% batch-means half-width exceeds 10% (20000 years per state).** `financial` — VaR 0.9 (unbounded), VaR 0.995 (±26.6%). `gross` — VaR 0.9 (±60.5%). `oep_financial` — VaR 0.9 (unbounded). `oep_gross` — VaR 0.9 (±214.5%).

- View not requested (2) — `welfare`, `net_resource_cost`. The execution plan does not request this view.

**Sensitivity families not requested (18)**

- `epistemic_tail_width`, `tail_shape`, `large_loss_anchor`, `very_large_loss_anchor`, `large_loss_anchor_ignored`, `uncapped_severity`, `severity_cap`, `severity_endpoint_stress`, `lab_loss_cap`, `lab_loss_provider_only`, `model_pooling_leave_one_out`, `epistemic_spread_calibration`, `common_frequency_bias`, `count_family`, `model_pooling`, `exposure_scale`, `safeguard_level`, `public_forecast` — The execution plan froze no requirement for this family.

## Limitations

See [model-wide limitations](https://github.com/aiunderwriting/cat-model/blob/main/docs/limitations.md) and `results.json` for the full disclosures.

### This run

- No sensitivity arm was requested, so this result is a base case only; report it beside at least one executed perturbation of each material assumption. [Details](https://github.com/aiunderwriting/cat-model/blob/main/docs/limitations.md#4-the-main-pipeline-challenges-only-some-of-its-assumptions)

### Setup notes

- Hand-checkable software example; every number is stipulated, none is an empirical estimate.
