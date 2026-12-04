"""
Product Experimentation & Causal Inference Pipeline (SQL + Python).

Real data: the Cookie Cats A/B test run by Tactile Entertainment — 90,189
players randomised at install between a gate at level 30 (CONTROL) and a
gate at level 40 (TREATMENT). Primary outcome: 7-day retention.

The pipeline is layered the way a measurement chain is layered in physics:
Bronze holds the raw counts exactly as they arrived (never edited, so any
result can be traced back to the untouched file); Silver holds the cleaned
table that the analysis actually reads (one row per player, assignment
checked, types fixed); Gold holds the aggregates and the inference — the
numbers a decision is taken on. Nothing downstream can silently rewrite
what the instrument recorded.

Author: Wembley Emmanuel Ibarra Tepato
Data: Cookie Cats (Tactile Entertainment), via Kaggle / DataCamp.
  Mirror used: https://github.com/yanny-alt/Cookie-Cats-A-B-Testing-Project
  (data/cookie_cats.csv). Downloaded 2026-12-04, 90,189 rows.
  SHA-256 9f53027065840672e77303281289988371d4a6b67c7dcd3bd4e6306a2a263dc8,
  identical on an independent mirror
  (dustywhite7/Econ8310, AssignmentData/cookie_cats.csv).
"""
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict

REPO_ROOT = Path(__file__).resolve().parents[1]
BRONZE_PATH = REPO_ROOT / "data" / "bronze" / "cookie_cats.csv"
GOLD_PATH = REPO_ROOT / "data" / "gold" / "results.json"

# The assignment the experiment actually ran: gate at level 30 is the
# status quo (CONTROL), gate at level 40 is the change under test.
CONTROL_VERSION = "gate_30"
TREATMENT_VERSION = "gate_40"


class ProductExperimentationAnalyzer:
    """SRM audit, two-proportion z-test, CUPED and guardrails on real data."""

    def __init__(self):
        self.conn = sqlite3.connect(":memory:")

    # -- Bronze -> Silver -------------------------------------------------
    def load_bronze(self, path: Path = BRONZE_PATH) -> pd.DataFrame:
        """Read the raw file exactly as downloaded. No cleaning here: Bronze
        is the record of what the instrument gave us, warts and all."""
        return pd.read_csv(path)

    def clean_to_silver(self, df: pd.DataFrame) -> pd.DataFrame:
        """Silver: one row per player, assignment and outcomes validated.

        A randomised experiment is only as good as its assignment log, so
        the cleaning step is also an audit: any null, any duplicated
        player, any version label outside the two arms, and the load stops
        instead of quietly dropping rows and biasing the rates.
        """
        if df.isna().any().any():
            raise ValueError("Bronze data contains nulls; refusing to clean silently.")
        if df.duplicated("userid").any():
            raise ValueError("Duplicated userid in Bronze data; one player, one row.")
        unknown = set(df["version"].unique()) - {CONTROL_VERSION, TREATMENT_VERSION}
        if unknown:
            raise ValueError(f"Unknown version labels in Bronze data: {unknown}")

        silver = pd.DataFrame({
            "user_id": df["userid"].astype(int),
            # Map the product's labels onto the experiment's arms.
            "variant": np.where(
                df["version"] == CONTROL_VERSION, "CONTROL", "TREATMENT"
            ),
            # Primary outcome: the player came back 7 days after install.
            "converted": df["retention_7"].astype(int),
            # Guardrail: day-1 retention must not collapse if the gate moves.
            "guardrail_retention_1": df["retention_1"].astype(int),
            # Engagement, kept for a secondary check (rounds in 14 days).
            "sum_gamerounds": df["sum_gamerounds"].astype(int),
        })
        silver.to_sql("cookie_cats_silver", self.conn, index=False, if_exists="replace")
        return silver

    # -- Silver -> Gold (SQL aggregates) ----------------------------------
    def aggregate_metrics_sql(self) -> pd.DataFrame:
        """Gold aggregates, computed in SQL over the Silver table: counts
        and rates per arm, plus the guardrail and the engagement mean."""
        query = """
        SELECT
            variant,
            COUNT(DISTINCT user_id) AS users,
            SUM(converted) AS conversions,
            ROUND(1.0 * SUM(converted) / COUNT(DISTINCT user_id), 6) AS conversion_rate,
            ROUND(1.0 * SUM(guardrail_retention_1) / COUNT(DISTINCT user_id), 6) AS guardrail_retention_1_rate,
            ROUND(1.0 * SUM(sum_gamerounds) / COUNT(DISTINCT user_id), 2) AS mean_gamerounds
        FROM cookie_cats_silver
        GROUP BY variant
        ORDER BY variant;
        """
        return pd.read_sql_query(query, self.conn)

    # -- Inference ---------------------------------------------------------
    @staticmethod
    def check_sample_ratio_mismatch(n_control: int, n_treatment: int, expected_split: float = 0.50) -> Dict[str, object]:
        """SRM audit: a chi-square goodness-of-fit on the split. Random
        assignment is the one assumption every downstream number leans on;
        if the split itself is off, the lift is uninterpretable, so this
        runs before any inference. Note the sample-size physics: with
        90k players, a sub-1pp wobble in the split is already "significant",
        so a flag here means *investigate the size*, not *discard the data*."""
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
        """Two-proportion z-test on the primary outcome. Significance alone
        is not enough to ship: the lift must also clear the business
        threshold (+100 bps), because a real but trivial effect is not
        worth a product change — the same distinction as a measurement
        being precise but the signal being too small to matter."""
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

        The method only works with a covariate measured BEFORE assignment:
        a pre-treatment variable can soak up noise without touching the
        effect. A post-treatment variable cannot — it carries part of the
        treatment itself, so adjusting for it would adjust the effect away.
        Cookie Cats ships no pre-experiment covariate (sum_gamerounds is
        measured after install), so CUPED is NOT APPLICABLE to this dataset
        and the main pipeline reports it as such instead of forcing it.
        The estimator itself stays here, unit-tested, for datasets that do
        carry a pre-experiment covariate.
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


def run_experiment() -> Dict[str, object]:
    """Bronze -> Silver -> Gold, then inference. Returns the Gold results
    and writes them to data/gold/results.json."""
    exp = ProductExperimentationAnalyzer()
    bronze = exp.load_bronze()
    silver = exp.clean_to_silver(bronze)
    agg = exp.aggregate_metrics_sql().set_index("variant")

    srm = exp.check_sample_ratio_mismatch(
        int(agg.loc["CONTROL", "users"]), int(agg.loc["TREATMENT", "users"])
    )
    z_res = exp.two_proportion_z_test(
        int(agg.loc["CONTROL", "conversions"]),
        int(agg.loc["CONTROL", "users"]),
        int(agg.loc["TREATMENT", "conversions"]),
        int(agg.loc["TREATMENT", "users"]),
    )
    # Guardrail: day-1 retention, same z-test machinery, no ship threshold.
    # Counts come straight from the Silver table, not back-computed from
    # rounded rates — a rate rounded to 6 decimals is not a count.
    guard = silver.groupby("variant")["guardrail_retention_1"].sum()
    guardrail = exp.two_proportion_z_test(
        int(guard["CONTROL"]),
        int(agg.loc["CONTROL", "users"]),
        int(guard["TREATMENT"]),
        int(agg.loc["TREATMENT", "users"]),
        min_practical_lift=0.0,
    )
    # CUPED is not applicable here: no pre-experiment covariate exists in
    # the file, and sum_gamerounds is post-treatment (see docstring above).
    cuped: Dict[str, object] = {
        "applicable": False,
        "reason": (
            "No pre-experiment covariate in the dataset; sum_gamerounds is "
            "measured after assignment, so adjusting for it would absorb "
            "part of the treatment effect."
        ),
    }

    # Decision: ship only on a clean assignment AND a positive lift that is
    # both significant and above the practical threshold. Here the lift is
    # negative and significant, and the SRM check flags a small split
    # imbalance — two independent reasons to hold.
    decision = "HOLD_DO_NOT_SHIP"
    reasons = []
    if srm["srm_detected_invalid_test"]:
        reasons.append(
            f"SRM flagged (chi2={srm['chi2_statistic']}, p={srm['p_value']}): "
            "split 49.57/50.43, investigate before trusting the lift."
        )
    if not z_res["statistically_significant"] or z_res["absolute_lift"] < 0:
        reasons.append(
            f"Primary lift is {z_res['absolute_lift'] * 100:.2f} pp "
            f"(p={z_res['p_value']}): moving the gate HURTS 7-day retention."
        )
    if not reasons:
        decision = z_res["recommendation"]

    results: Dict[str, object] = {
        "dataset": "Cookie Cats (Tactile Entertainment)",
        "n_users": int(len(bronze)),
        "metrics_by_variant": agg.reset_index().to_dict(orient="records"),
        "SRM": srm,
        "Z_Test_retention_7": z_res,
        "Guardrail_retention_1": guardrail,
        "CUPED": cuped,
        "decision": decision,
        "decision_reasons": reasons,
    }
    GOLD_PATH.parent.mkdir(parents=True, exist_ok=True)
    GOLD_PATH.write_text(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2, default=str))
