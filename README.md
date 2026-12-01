# Product Experimentation with SQL & Causal Inference (A/B Testing · SRM · CUPED)

> **Verified result** — checkout redesign A/B test, 10,000 users, seed 42:
> - **Conversion: control 13.70% (687 / 5,015) vs treatment 15.93% (794 / 4,985) → lift +2.23 pp (+223 bps)**
> - **z = 3.14, p = 0.0017, 95% CI [+0.84, +3.62] pp** — statistically significant and above the +100 bps practical threshold → **decision: SHIP_TREATMENT**
> - **Assignment valid:** SRM χ² = 0.09, p = 0.7642 — no sample ratio mismatch
> - **Guardrail flat:** checkout error rate 1.12% (control) vs 1.10% (treatment) — no regression
> - **CUPED:** θ = 0.0115, variance reduction **0.21%** (small: pre-experiment orders barely predict conversion in this sample)
> - **2 pytest tests passing** (SRM detects a 55/45 split and clears a 5010/4990 split; CUPED reduces variance)

**Author:** Wembley Emmanuel Ibarra Tepato ([github.com/Wembley003](https://github.com/Wembley003))
**Focus:** Checkout A/B Testing, Sample Ratio Mismatch ($\chi^2$ SRM), Two-Proportion Z-Test, CUPED Variance Reduction, and Guardrail Metrics. This is the one project in the portfolio that is not about credit risk: it is about deciding, with numbers, whether a product change ships.

## The problem it solves

A checkout redesign promises more conversions. Before shipping it to everyone, three questions must be answered in order: (1) was the assignment actually random — if not, every number downstream is garbage; (2) is the lift real and big enough to matter, not just statistically detectable; (3) did anything else break — the error rate is the guardrail. This pipeline answers all three: SRM audit first, then a two-proportion z-test against both a significance level (α = 0.05) and a business threshold (+100 bps), then the guardrail check, with CUPED as a variance-reduction refinement.

## Results (seed 42)

### Metrics by variant (SQL aggregates)

| Variant | Users | Conversions | Conversion rate | Checkout error rate (guardrail) |
|---|---:|---:|---:|---:|
| CONTROL | 5,015 | 687 | 13.70% | 1.12% |
| TREATMENT | 4,985 | 794 | 15.93% | 1.10% |

### Inference

| Check | Result |
|---|---|
| SRM (χ² goodness-of-fit, 50/50 expected) | χ² = 0.09, p = 0.7642 → assignment valid, no mismatch |
| Absolute lift | +2.23 pp (+223 bps) |
| Two-proportion z-test | z = 3.14, p = 0.0017 |
| 95% confidence interval (lift) | [+0.84, +3.62] pp |
| Statistically significant (α = 0.05) | Yes |
| Practically significant (≥ +100 bps) | Yes |
| Guardrail (error rate) | Flat (1.12% → 1.10%): no regression |
| **Decision** | **SHIP_TREATMENT** |

### CUPED (variance reduction with pre-experiment data)

Using pre-experiment orders as the covariate (θ = Cov(Y, X) / Var(X) = 0.0115), CUPED reduces the estimator's variance by **0.21%** in this sample — a real but small gain, because pre-experiment order counts barely predict conversion here. Stating the small number matters: CUPED helps when the covariate predicts the outcome, and here it almost does not.

## Key methodology

1. **Sample Ratio Mismatch (SRM) Audit**: Runs a $\chi^2$ goodness-of-fit check on assignment buckets prior to metric inference.
2. **Statistical vs. Practical Significance**: Evaluates primary conversion lift against both $\alpha = 0.05$ and a minimum practical business threshold ($+100\text{ bps}$) alongside a checkout error guardrail.
3. **CUPED Variance Reduction**: Leverages pre-experiment covariates ($\theta = \text{Cov}(Y, X)/\text{Var}(X)$) to shrink estimator variance and increase statistical power.

```bash
pip install -r requirements.txt
python -m src.ab_experimentation   # prints SRM, z-test and CUPED
pytest -v   # 2 tests, all passing
```

## Limitations

- The experiment is **simulated** (10,000 users, seed 42, wired lift of 0.018 in the generator): the value is the inference pipeline, not the numbers of any real product.
- CUPED's gain is small here (0.21%) — the method is implemented correctly; the covariate is simply weak in this sample.
- One guardrail metric (checkout error rate) is tracked; a production rollout would add latency, revenue and refund guardrails.

## Author

Wembley Emmanuel Ibarra Tepato — November 2026. Balance Risk Specialist, Bancomext.

## License

MIT.

---

## Contact

Do you need to decide whether a product change ships — with a valid assignment check, a significance test against a business threshold, and guardrails? I offer data analysis and experimentation support for product and growth teams: <wembleibarra@gmail.com> · [LinkedIn](https://www.linkedin.com/in/wembley-ibarra) · [github.com/Wembley003](https://github.com/Wembley003)
