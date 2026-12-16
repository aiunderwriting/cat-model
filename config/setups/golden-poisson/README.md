# Golden Poisson example

With 0.5 incidents per year and an average loss of USD 28 per incident, **gross expected annual loss (EAL) is USD 14**. The policy pays only on losses of USD 100, for an expected USD 5 per year. All inputs are [stipulated](evidence/stipulated-inputs.json) to test the software.

## Inputs

| Input | Value |
| --- | --- |
| Annual incident count `N` | Poisson with rate λ = 0.5 |
| Gross loss per incident `X` | 10 with probability 0.8 or 100 with probability 0.2, independent of `N` and of other incidents |
| Policy | Retention 20 and limit 50 per incident, no annual terms |
| Payment `Y = min(max(X − 20, 0), 50)` | 0 for a loss of 10 and 50 for a loss of 100 |
| Simulation | 20,000 years, seed 20261029, one fixed state |

[`setup.json`](setup.json) gives each incident one outcome. Its single component draws from a mixture of two fixed amounts, each represented by five identical severity quantiles. [`plan.json`](plan.json) requests annual totals (`gross` and `financial`) and the year's largest incident loss and payment (`oep_gross` and `oep_financial`).

## Run it

After [installation](../../../README.md#quickstart), run from the repository root. Replay adds the 95th and 98th percentiles to the default results.

```sh
out=$(mktemp -d)
uv run --frozen catmodel setup build \
  --spec config/setups/golden-poisson/setup.json \
  --plan config/setups/golden-poisson/plan.json \
  --evidence config/setups/golden-poisson/evidence \
  --setup-id golden-poisson --output "$out/setup"
uv run --frozen catmodel run --setup "$out/setup" --output "$out/run"
uv run --frozen catmodel results replay --setup "$out/setup" \
  --capture "$out/run/capture" --level 0.95 --level 0.98 \
  --output "$out/replay"
uv run --frozen catmodel results summary \
  --results "$out/replay/results.json" --output "$out/summary"
```

Compare `$out/replay/results.json` with the calculations below. The [saved summary](../../../tests/fixtures/summary/golden-poisson-summary.md) shows the replay at the default levels plus 0.95 and 0.98.

## Hand derivation

All amounts are in USD. These calculations use unrounded probabilities. Simulated values, including the mean payout, vary around the theoretical values.

### Expected annual loss, variance and loss probability

For annual gross loss `L`, the compound Poisson formulas give

```text
E[X]   = 0.8 × 10 + 0.2 × 100 = 28
E[L]   = λ E[X] = 0.5 × 28 = 14
Var(L) = λ E[X²] = 0.5 × (0.8 × 100 + 0.2 × 10,000) = 1,040
P(L > 0) = P(N ≥ 1) = 1 − exp(−0.5) ≈ 0.393469
```

The simulated mean has standard error `√(1,040 / 20,000) ≈ 0.228`.

### Annual aggregate distribution (AEP)

Poisson thinning gives independent counts `A ~ Poisson(0.4)` of losses of 10 and `B ~ Poisson(0.1)` of losses of 100. Annual loss is `L = 10A + 100B`.

```text
P(A = a, B = b) = exp(−0.5) × (0.4^a / a!) × (0.1^b / b!)
g(k) = P(L = 10k) = Σ_{a + 10b = k} P(A = a, B = b)
```

Sum all pairs of nonnegative counts that give the same loss. For example, 100 can come from one large incident or ten small ones.

| `k` | `g(k)` | `F(10k) = P(L ≤ 10k)` |
| ---: | ---: | ---: |
| 0 | 0.6065307 | 0.6065307 |
| 1 | 0.2426123 | 0.8491429 |
| 2 | 0.0485225 | 0.8976654 |
| 3 | 0.0064697 | 0.9041350 |
| 9 | ≈ 0 | 0.9048374 |
| 10 | 0.0606531 | 0.9654905 |
| 11 | 0.0242612 | 0.9897517 |
| 12 | 0.0048522 | 0.9946040 |

Exceedance uses strict inequality. The distribution gives `P(L > 10) ≈ 0.150857`, `P(L > 20) ≈ 0.102335` and `P(L > 100) ≈ 0.034510`.

### VaR and TVaR

Value at risk (VaR) is the smallest loss `v` with `F(v) ≥ α`. Tail value at risk (TVaR) averages the worst `1 − α` of probability, taking just enough of the mass at `v` to fill the tail. Use `x₊ = max(x, 0)`.

```text
E[(L − v)₊] = 14 − v + Σ_{10k < v} (v − 10k) × g(k)
TVaR        = v + E[(L − v)₊] / (1 − α)
```

| Level α | VaR | Check | Expected excess `E[(L − v)₊]` | TVaR |
| ---: | ---: | --- | ---: | ---: |
| 0.95 | 100 | `F(90) < 0.95 ≤ F(100)` | 0.86439213 | 117.2878 |
| 0.98 | 110 | `F(100) < 0.98 ≤ F(110)` | 0.51929697 | 135.9648 |

The [TVaR estimator](../../../methodology.md#var-and-tvar) uses the difference between 14 and the simulated mean to reduce sampling error. It estimates the coefficient `b = Cov((L − v)₊, L) / Var(L)` from the draws. The theoretical coefficients round to 0.130 and 0.093. For payouts and occurrence maxima the engine uses the sample tail mean (`b = 0`).

### Annual largest occurrence (OEP)

The largest incident loss `M` is at most `x` when no incident exceeds `x`. For `x ≥ 0`, `P(M ≤ x) = exp(−λ P(X > x))`.

| Maximum | Probability |
| ---: | --- |
| 0 | `exp(−0.5) ≈ 0.606531` |
| 10 | `exp(−0.1) − exp(−0.5) ≈ 0.298307` |
| 100 | `1 − exp(−0.1) ≈ 0.095163` |

The mean maximum is 12.4993. `P(M > 10) = P(M > 50) ≈ 0.095163` and `P(M > 100) = 0`. VaR and TVaR are 100 at both levels.

### Payout after the retention and limit

The annual payout is `Y_total = 50B`. Its mean is `50 × 0.1 = 5` and its variance is `50² × 0.1 = 250`.

- The chances of exceeding 0, 50 and 100 are 0.095163, 0.004679 and 0.000155 respectively.
- VaR is 50 at both levels because `P(B = 0) ≈ 0.904837` and `P(B ≤ 1) ≈ 0.995321`.
- The expected excess over 50 is `5 − 50 × P(B ≥ 1) ≈ 0.241871`. The TVaR formula gives 54.8374 at 0.95 and 62.0935 at 0.98.

The largest single payment is 50 with probability `1 − exp(−0.1)` and 0 otherwise. Its mean is 4.7581.

## Tolerances and statuses

**Both added levels pass.** All four views have available VaR and TVaR at 0.95 and 0.98. The [tail gate](../../../assumptions.md#num-tail-gate) uses 16 batches of 1,250 years. Expected 95% half-widths for TVaR fall inside the 10% tolerance.

| Level | Gross | Payout |
| ---: | ---: | ---: |
| 0.95 | ±1.7% | ±2.0% |
| 0.98 | ±3.4% | ±4.4% |

**The [quickstart](../../../README.md#quickstart) retains 17 withheld statistics from the original 60.** At 0.9, the quantile can change from one batch to another because `F(20) ≈ 0.8977` and `F(30) ≈ 0.9041`. At the highest levels, some batches have fewer than 10 years at or above VaR. `summary.csv` gives each reason.

The [regression test](../../../tests/test_golden_poisson.py) independently computes the distributions. It checks analytic gross EAL to floating-point precision, zero exceedance probabilities exactly and simulated VaR against the stated loss amounts. Other estimates must lie within five standard errors of their theoretical values.

For `n = 20,000` and `R = (L − v)₊ − b(L − E[L])`, the TVaR standard error is `sd(R) / ((1 − α)√n)`. The gross coefficient's standard error is `√(E[(R − E[R])²(L − E[L])²] / n) / Var(L)`, about 0.008 at both levels.

Gross VaR and TVaR also require the simulated mean to be within five batch standard errors of 14. Under this law the standardized difference is approximately Student t with 15 degrees of freedom. The probability of falling outside ±5 is about 1.6 × 10⁻⁴.
