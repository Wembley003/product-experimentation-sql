"""
Product Experimentation & Causal Inference Pipeline (SQL + Python).
Includes Sample Ratio Mismatch (SRM) Chi-Square check, Two-Proportion Z-Test,
CUPED Variance Reduction, and Guardrail Metric enforcement.
Author: Wembley Emmanuel Ibarra Tepato
"""
import sqlite3
import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict


class ProductExperimentationAnalyzer:
    def __init__(self, random_seed: int = 42):
        self.rng = np.random.default_rng(random_seed)
        self.conn = sqlite3.connect(":memory:")

    def simulate_checkout_experiment(self, n_users: int = 10000) -> pd.DataFrame:
        variants = self.rng.choice(["CONTROL", "TREATMENT"], size=n_users, p=[0.50, 0.50])
        pre_exp_orders = self.rng.poisson(lam=2.0, size=n_users)
        # Base conversion correlated with pre-experiment activity
        base_prob = np.clip(0.11 + 0.015 * pre_exp_orders, 0.02, 0.55)
        lift = np.where(variants == "TREATMENT", 0.018, 0.0)
        converted = (self.rng.random(n_users) < (base_prob + lift)).astype(int)
        latency_error = (self.rng.random(n_users) < np.where(variants == "TREATMENT", 0.011, 0.010)).astype(int)

        df = pd.DataFrame({
            "user_id": np.arange(1, n_users + 1),
            "variant": variants,
            "pre_exp_orders": pre_exp_orders,
            "converted": converted,
            "checkout_error_guardrail": latency_error,
        })
        df.to_sql("checkout_ab_users", self.conn, index=False, if_exists="replace")
        return df

    def aggregate_metrics_sql(self) -> pd.DataFrame:
        query = """
        SELECT
            variant,
            COUNT(DISTINCT user_id) AS users,
            SUM(converted) AS conversions,
            ROUND(1.0 * SUM(converted) / COUNT(DISTINCT user_id), 6) AS conversion_rate,
            ROUND(1.0 * SUM(checkout_error_guardrail) / COUNT(DISTINCT user_id), 6) AS guardrail_error_rate
        FROM checkout_ab_users
        GROUP BY variant
        ORDER BY variant;
        """
        return pd.read_sql_query(query, self.conn)

    @staticmethod
    def check_sample_ratio_mismatch(n_control: int, n_treatment: int, expected_split: float = 0.50) -> Dict[str, object]:
        total = n_control + n_treatment
        expected = [total * expected_split, total * (1.0 - expected_split)]
        chi2_stat, p_val = stats.chisquare([n_control, n_treatment], f_exp=expected)
        return {
            "chi2_statistic": round(float(chi2_stat), 4),
            "p_value": round(float(p_val), 4),
            "srm_detected_invalid_test": bool(p_val < 0.01),
        }

    @staticmethod
    def two_proportion_z_test(
        conv_c: int, n_c: int, conv_t: int, n_t: int, min_practical_lift: float = 0.01
    ) -> Dict[str, object]:
        p_c = conv_c / n_c
        p_t = conv_t / n_t
        lift = p_t - p_c
        p_pool = (conv_c + conv_t) / (n_c + n_t)
        se_pool = np.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n_c + 1.0 / n_t))
        z_stat = lift / se_pool
        p_val = 2.0 * (1.0 - stats.norm.cdf(abs(z_stat)))

        se_unpooled = np.sqrt(p_c * (1.0 - p_c) / n_c + p_t * (1.0 - p_t) / n_t)
        ci_low = lift - 1.96 * se_unpooled
        ci_high = lift + 1.96 * se_unpooled

        stat_sig = p_val < 0.05
        pract_sig = lift >= min_practical_lift
        decision = "SHIP_TREATMENT" if (stat_sig and pract_sig) else "HOLD_OR_ITERATE"

        return {
            "control_rate": round(p_c, 4),
            "treatment_rate": round(p_t, 4),
            "absolute_lift": round(lift, 4),
            "z_statistic": round(float(z_stat), 4),
            "p_value": round(float(p_val), 6),
            "ci_95_low": round(float(ci_low), 4),
            "ci_95_high": round(float(ci_high), 4),
            "statistically_significant": bool(stat_sig),
            "practically_significant": bool(pract_sig),
            "recommendation": decision,
        }

    @staticmethod
    def apply_cuped_adjustment(df: pd.DataFrame, metric_col: str = "converted", cov_col: str = "pre_exp_orders") -> Dict[str, float]:
        """
        Applies CUPED (Controlled-experiment Using Pre-Experiment Data):
        Y_cuped = Y - theta * (X - E[X]), where theta = Cov(Y, X) / Var(X).
        """
        x = df[cov_col].to_numpy(dtype=float)
        y = df[metric_col].to_numpy(dtype=float)
        theta = np.cov(y, x, ddof=1)[0, 1] / np.var(x, ddof=1)
        y_cuped = y - theta * (x - np.mean(x))

        var_raw = float(np.var(y, ddof=1))
        var_cuped = float(np.var(y_cuped, ddof=1))
        variance_reduction_pct = (1.0 - var_cuped / var_raw) * 100.0
        return {
            "theta": round(float(theta), 4),
            "raw_variance": round(var_raw, 6),
            "cuped_variance": round(var_cuped, 6),
            "variance_reduction_pct": round(variance_reduction_pct, 2),
        }


if __name__ == "__main__":
    exp = ProductExperimentationAnalyzer(random_seed=42)
    df = exp.simulate_checkout_experiment(10000)
    agg = exp.aggregate_metrics_sql().set_index("variant")
    srm = exp.check_sample_ratio_mismatch(int(agg.loc["CONTROL", "users"]), int(agg.loc["TREATMENT", "users"]))
    z_res = exp.two_proportion_z_test(
        int(agg.loc["CONTROL", "conversions"]),
        int(agg.loc["CONTROL", "users"]),
        int(agg.loc["TREATMENT", "conversions"]),
        int(agg.loc["TREATMENT", "users"]),
    )
    cuped_res = exp.apply_cuped_adjustment(df)
    print({"SRM": srm, "Z_Test": z_res, "CUPED": cuped_res})
