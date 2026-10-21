# Product Experimentation with SQL & Causal Inference (A/B Testing · SRM · CUPED)

**Author:** Wembley Emmanuel Ibarra Tepato ([github.com/Wembley003](https://github.com/Wembley003))  
**Focus:** Checkout A/B Testing, Sample Ratio Mismatch ($\chi^2$ SRM), Two-Proportion Z-Test, CUPED Variance Reduction, and Guardrail Metrics.

## Key Methodology
1. **Sample Ratio Mismatch (SRM) Audit**: Runs a $\chi^2$ goodness-of-fit check on assignment buckets prior to metric inference.
2. **Statistical vs. Practical Significance**: Evaluates primary conversion lift against both $lpha = 0.05$ and a minimum practical business threshold ($+100	ext{ bps}$) alongside a checkout error guardrail.
3. **CUPED Variance Reduction**: Leverages pre-experiment covariates ($	heta = 	ext{Cov}(Y, X)/	ext{Var}(X)$) to shrink estimator variance and increase statistical power.

```bash
pip install -r requirements.txt
python -m src.ab_experimentation
pytest -v
```
