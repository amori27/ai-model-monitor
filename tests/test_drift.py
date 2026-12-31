import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.drift_detector import DriftDetector


@pytest.fixture
def detector():
    return DriftDetector(significance_level=0.05)


@pytest.fixture
def reference_data():
    rng = np.random.RandomState(42)
    return rng.normal(0, 1, 1000)


class TestKSTest:
    def test_no_drift_identical(self, detector, reference_data):
        result = detector.kstest(reference_data, reference_data)
        assert result.statistic == 0.0
        assert not result.drifted

    def test_drift_detected(self, detector, reference_data):
        rng = np.random.RandomState(1)
        shifted = rng.normal(5, 1, 1000)
        result = detector.kstest(reference_data, shifted)
        assert result.drifted
        assert result.statistic > 0.5

    def test_result_has_method(self, detector, reference_data):
        result = detector.kstest(reference_data, reference_data)
        assert result.method == "ks_test"

    def test_p_value_between_zero_and_one(self, detector, reference_data):
        rng = np.random.RandomState(2)
        prod = rng.normal(1, 1, 500)
        result = detector.kstest(reference_data, prod)
        assert 0.0 <= result.p_value <= 1.0

    def test_slight_shift_in_small_sample(self, detector):
        rng = np.random.RandomState(10)
        ref = rng.normal(0, 1, 50)
        prod = rng.normal(0.1, 1, 50)
        result = detector.kstest(ref, prod)
        assert not result.drifted


class TestPSI:
    def test_no_drift_identical(self, detector, reference_data):
        result = detector.psi(reference_data, reference_data)
        assert result.statistic < 0.01
        assert not result.drifted

    def test_drift_detected(self, detector, reference_data):
        rng = np.random.RandomState(1)
        shifted = rng.normal(5, 1, 1000)
        result = detector.psi(reference_data, shifted)
        assert result.drifted
        assert result.statistic > 0.2

    def test_result_method(self, detector, reference_data):
        result = detector.psi(reference_data, reference_data)
        assert result.method == "psi"

    def test_psi_positive(self, detector, reference_data):
        rng = np.random.RandomState(3)
        prod = rng.normal(2, 1, 1000)
        result = detector.psi(reference_data, prod)
        assert result.statistic > 0

    def test_custom_bins(self, detector, reference_data):
        result = detector.psi(reference_data, reference_data, bins=20)
        assert result.statistic < 0.01


class TestChiSquared:
    def test_no_drift_identical(self, detector, reference_data):
        result = detector.chi_squared(reference_data, reference_data)
        assert not result.drifted

    def test_drift_detected(self, detector, reference_data):
        rng = np.random.RandomState(1)
        shifted = rng.normal(5, 1, 1000)
        result = detector.chi_squared(reference_data, shifted)
        assert result.drifted

    def test_result_method(self, detector, reference_data):
        result = detector.chi_squared(reference_data, reference_data)
        assert result.method == "chi_squared"

    def test_statistic_non_negative(self, detector, reference_data):
        rng = np.random.RandomState(5)
        prod = rng.normal(1, 2, 800)
        result = detector.chi_squared(reference_data, prod)
        assert result.statistic >= 0

    def test_p_value_range(self, detector, reference_data):
        result = detector.chi_squared(reference_data, reference_data)
        assert 0.0 <= result.p_value <= 1.0


class TestDetectAll:
    def test_returns_all_methods(self, detector, reference_data):
        rng = np.random.RandomState(1)
        prod = rng.normal(2, 1, 500)
        results = detector.detect_all(reference_data, prod)
        assert set(results.keys()) == {"ks_test", "psi", "chi_squared"}

    def test_all_results_are_drift_result(self, detector, reference_data):
        results = detector.detect_all(reference_data, reference_data)
        for r in results.values():
            assert hasattr(r, "statistic")
            assert hasattr(r, "p_value")
            assert hasattr(r, "drifted")
