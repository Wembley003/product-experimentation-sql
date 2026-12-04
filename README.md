# Product Experimentation with SQL & Causal Inference (A/B Testing · SRM · CUPED)

> **Verified result — REAL DATA** — Cookie Cats A/B test (Tactile Entertainment), 90,189 players:
> - **7-day retention: gate_30 (control) 19.02% (8,502 / 44,700) vs gate_40 (treatment) 18.20% (8,279 / 45,489) → lift −0.82 pp (−82 bps)**
> - **z = −3.16, p = 0.0016, 95% CI [−1.33, −0.31] pp** — statistically significant and negative → **decision: HOLD_DO_NOT_SHIP (keep the gate at level 30)**
> - **Assignment flag:** SRM χ² = 6.90, p = 0.0086 — flagged at the α = 0.01 threshold, but the split is 49.57/50.43: a 0.86 pp wobble on 90k players, too small to manufacture the retention gap (see below)
> - **Guardrail flat:** 1-day retention 44.82% (control) vs 44.23% (treatment), p = 0.074 — no significant change; mean game rounds 52.46 vs 51.30, p = 0.376
> - **CUPED: NOT APPLICABLE** — the dataset ships no pre-experiment covariate (see below)
> - **4 pytest tests passing** (SRM detection, CUPED estimator maths, real-data load with exact counts, real-data inference and decision)

**Author:** Wembley Emmanuel Ibarra Tepato ([github.com/Wembley003](https://github.com/Wembley003))
**Focus:** A/B Testing, Sample Ratio Mismatch (χ² SRM), Two-Proportion Z-Test, CUPED Variance Reduction, and Guardrail Metrics. This is the one project in the portfolio that is not about credit risk: it is about deciding, with numbers, whether a product change ships.

## Data source (real, public, verifiable)

| Item | Value |
|---|---|
| Dataset | Cookie Cats — mobile puzzle game A/B test by **Tactile Entertainment** |
| Experiment | Move the first "gate" (wait-or-pay wall) from level 30 (control) to level 40 (treatment); players randomised at install |
| Original publication | DataCamp / Kaggle ("Mobile Games AB Testing", yufengsui) |
| File used | `data/bronze/cookie_cats.csv` — raw download, untouched |
| Download URL | https://raw.githubusercontent.com/yanny-alt/Cookie-Cats-A-B-Testing-Project/main/data/cookie_cats.csv |
| Downloaded | **2026-12-04** |
| Rows | **90,189 players**, 5 columns (`userid`, `version`, `sum_gamerounds`, `retention_1`, `retention_7`); 0 nulls, 0 duplicated userids |
| SHA-256 | `9f53027065840672e77303281289988371d4a6b67c7dcd3bd4e6306a2a263dc8` |
| Cross-check | Byte-identical SHA-256 on an independent mirror: https://github.com/dustywhite7/Econ8310/raw/master/AssignmentData/cookie_cats.csv |

## The problem it solves

A gate move promises more engagement. Before shipping it to everyone, three questions must be answered in order: (1) was the assignment actually random — if not, every number downstream is garbage; (2) is the lift real and big enough to matter, not just statistically detectable; (3) did anything else break — day-1 retention is the guardrail. This pipeline answers all three: SRM audit first, then a two-proportion z-test against both a significance level (α = 0.05) and a business threshold (+100 bps), then the guardrail check, with CUPED as a variance-reduction refinement where a pre-experiment covariate exists.

## Results (real data)

### Metrics by variant (SQL aggregates over the Silver table)

| Variant | Users | 7-day retained | 7-day retention | 1-day retention (guardrail) | Mean game rounds (14 d) |
|---|---:|---:|---:|---:|---:|
| CONTROL (gate_30) | 44,700 | 8,502 | 19.02% | 44.82% | 52.46 |
| TREATMENT (gate_40) | 45,489 | 8,279 | 18.20% | 44.23% | 51.30 |

### Inference

| Check | Result |
|---|---|
| SRM (χ² goodness-of-fit, 50/50 expected) | χ² = 6.90, p = 0.0086 → flagged at α = 0.01; split 49.57/50.43 (see note) |
| Absolute lift (7-day retention) | −0.82 pp (−82 bps) |
| Two-proportion z-test | z = −3.16, p = 0.0016 |
| 95% confidence interval (lift) | [−1.33, −0.31] pp |
| Statistically significant (α = 0.05) | Yes — in the negative direction |
| Practically significant (≥ +100 bps) | No (the lift is negative) |
| Guardrail (1-day retention) | Flat (44.82% → 44.23%, p = 0.074): no significant change |
| Engagement (mean game rounds) | Flat (52.46 → 51.30, p = 0.376) |
| **Decision** | **HOLD_DO_NOT_SHIP — keep the gate at level 30** |

### The SRM flag, read honestly

With 90,189 players, the χ² test can "see" a split of 49.57/50.43 — 789 users off a perfect 50/50. That is a real deviation from the expected split at α = 0.01, so the pipeline flags it, as it should: a flag means *investigate*, not *discard*. The investigation: the imbalance is 0.86 pp, far too small to manufacture a −0.82 pp retention gap (it would take a large, systematic assignment bias to do that, and the guardrail metrics show no such pattern). The lift stands; the flag is recorded here rather than hidden, because a pipeline that only reports clean checks is not a pipeline you can trust.

### CUPED: not applicable to this dataset

CUPED needs a covariate measured **before** assignment. Cookie Cats ships none: `sum_gamerounds` is rounds played in the 14 days *after* install, i.e. post-treatment — adjusting for it would absorb part of the treatment effect itself. So the pipeline reports CUPED as not applicable instead of forcing a number. The estimator stays implemented in `src/ab_experimentation.py` and unit-tested (on a labelled method fixture), ready for a dataset that does carry a pre-experiment covariate. The full Gold results, including this, are in `data/gold/results.json`.

## What changed vs. the previous (synthetic) version

| Item | Before (simulated, seed 42) | Now (Cookie Cats, real) |
|---|---:|---:|
| Users | 10,000 simulated | 90,189 real players |
| Primary metric | Checkout conversion | 7-day retention |
| Control / treatment | 13.70% / 15.93% | 19.02% / 18.20% |
| Lift | +2.23 pp, p = 0.0017 | **−0.82 pp, p = 0.0016** |
| SRM | χ² = 0.09, p = 0.7642 (clean) | χ² = 6.90, p = 0.0086 (flagged, 0.86 pp — see note) |
| CUPED | 0.21% variance reduction | Not applicable (no pre-experiment covariate) |
| Decision | SHIP_TREATMENT | **HOLD_DO_NOT_SHIP** |

The synthetic version's numbers were labelled simulated in the README; they are gone now. The real data reverses the decision — which is exactly why the migration matters: a pipeline that only ever says "ship" is not testing anything.

## Pipeline: Bronze → Silver → Gold

- **Bronze** (`data/bronze/cookie_cats.csv`): the raw file exactly as downloaded. Never edited, so any result traces back to the untouched download.
- **Silver** (SQLite table `cookie_cats_silver`, built by `clean_to_silver`): one row per player, assignment and outcomes validated — the load stops on any null, duplicated userid, or unknown version label instead of quietly dropping rows.
- **Gold** (SQL aggregates + inference, `data/gold/results.json`): per-variant rates and the SRM / z-test / guardrail verdicts the decision is taken on.

```bash
pip install -r requirements.txt
python -m src.ab_experimentation   # prints SRM, z-test, guardrail, CUPED status; writes data/gold/results.json
pytest -v   # 4 tests, all passing
```

## Key methodology

1. **Sample Ratio Mismatch (SRM) Audit**: Runs a χ² goodness-of-fit check on assignment buckets prior to metric inference.
2. **Statistical vs. Practical Significance**: Evaluates the primary lift against both α = 0.05 and a minimum practical business threshold (+100 bps) alongside a day-1 retention guardrail.
3. **CUPED Variance Reduction**: Leverages pre-experiment covariates (θ = Cov(Y, X)/Var(X)) to shrink estimator variance — implemented and tested, but correctly reported as not applicable here because this dataset has no pre-experiment covariate.

## Limitations

- The dataset is real but published as a teaching copy of Tactile Entertainment's experiment; player-level timestamps and the original randomisation log are not included, so the SRM flag above cannot be traced to a specific assignment fault.
- CUPED cannot be demonstrated on this data (no pre-experiment covariate); the method is implemented and unit-tested, not exercised end-to-end.
- One guardrail metric (day-1 retention) plus mean game rounds; a production rollout would add latency, revenue and refund guardrails.

## Author

Wembley Emmanuel Ibarra Tepato — December 2026. Balance Risk Specialist, Bancomext.

## License

MIT.

---

## Contact

Do you need to decide whether a product change ships — with a valid assignment check, a significance test against a business threshold, and guardrails? I offer data analysis and experimentation support for product and growth teams: <wembleibarra@gmail.com> · [LinkedIn](https://www.linkedin.com/in/wembley-ibarra) · [github.com/Wembley003](https://github.com/Wembley003)
