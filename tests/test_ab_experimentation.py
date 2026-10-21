from src.ab_experimentation import ProductExperimentationAnalyzer


def test_srm_detection_and_valid_split():
    exp = ProductExperimentationAnalyzer(random_seed=42)
    assert exp.check_sample_ratio_mismatch(5010, 4990)["srm_detected_invalid_test"] is False
    assert exp.check_sample_ratio_mismatch(5500, 4500)["srm_detected_invalid_test"] is True


def test_cuped_reduces_variance():
    exp = ProductExperimentationAnalyzer(random_seed=42)
    df = exp.simulate_checkout_experiment(8000)
    cuped = exp.apply_cuped_adjustment(df)
    assert cuped["cuped_variance"] < cuped["raw_variance"]
    assert cuped["variance_reduction_pct"] > 0.0
