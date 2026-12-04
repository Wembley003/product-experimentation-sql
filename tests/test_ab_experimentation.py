import numpy as np
import pandas as pd

from src.ab_experimentation import (
    BRONZE_PATH,
    ProductExperimentationAnalyzer,
    run_experiment,
)


def test_srm_detection_and_valid_split():
    exp = ProductExperimentationAnalyzer()
    assert exp.check_sample_ratio_mismatch(5010, 4990)["srm_detected_invalid_test"] is False
    assert exp.check_sample_ratio_mismatch(5500, 4500)["srm_detected_invalid_test"] is True


def test_cuped_reduces_variance():
    # Method check only: a small labelled fixture (correlated covariate and
    # outcome) that verifies the CUPED estimator's maths. It is NOT
    # experiment data — the real dataset carries no pre-experiment
    # covariate, so CUPED is not applied to it (see README).
    rng = np.random.default_rng(7)
    x = rng.normal(0, 1, 5000)
    y = (rng.random(5000) < 1 / (1 + np.exp(-(0.5 * x)))).astype(float)
    df = pd.DataFrame({"converted": y, "pre_exp_orders": x})
    cuped = ProductExperimentationAnalyzer.apply_cuped_adjustment(df)
    assert cuped["cuped_variance"] < cuped["raw_variance"]
    assert cuped["variance_reduction_pct"] > 0.0


def test_real_cookie_cats_data_loads_clean():
    exp = ProductExperimentationAnalyzer()
    bronze = exp.load_bronze(BRONZE_PATH)
    assert len(bronze) == 90189
    assert bronze.isna().sum().sum() == 0
    assert bronze.duplicated("userid").sum() == 0
    assert set(bronze["version"].unique()) == {"gate_30", "gate_40"}
    silver = exp.clean_to_silver(bronze)
    assert len(silver) == 90189
    agg = exp.aggregate_metrics_sql().set_index("variant")
    # Exact counts verified against the raw file on 2026-12-04.
    assert int(agg.loc["CONTROL", "users"]) == 44700
    assert int(agg.loc["TREATMENT", "users"]) == 45489
    assert int(agg.loc["CONTROL", "conversions"]) == 8502
    assert int(agg.loc["TREATMENT", "conversions"]) == 8279


def test_real_cookie_cats_inference_and_decision():
    results = run_experiment()
    assert results["n_users"] == 90189
    z = results["Z_Test_retention_7"]
    # Moving the gate from 30 to 40 HURTS 7-day retention: -0.82 pp,
    # significant (p ~ 0.0016) — the opposite of the old synthetic SHIP.
    assert abs(z["absolute_lift"] - (-0.0082)) < 0.0005
    assert abs(z["z_statistic"] - (-3.1644)) < 0.01
    assert abs(z["p_value"] - 0.001554) < 0.0005
    assert z["statistically_significant"] is True
    assert z["practically_significant"] is False
    # Guardrail (day-1 retention) is flat: no significant change.
    guard = results["Guardrail_retention_1"]
    assert abs(guard["absolute_lift"] - (-0.0059)) < 0.0005
    assert guard["statistically_significant"] is False
    # No pre-experiment covariate exists, so CUPED must stay inapplicable.
    assert results["CUPED"]["applicable"] is False
    assert results["decision"] == "HOLD_DO_NOT_SHIP"
