from dataclasses import dataclass
import numpy as np
from scipy import stats
from typing import Optional


@dataclass
class DriftResult:
    statistic: float
    p_value: float
    drifted: bool
    method: str


class DriftDetector:
    """Data drift detection using statistical tests."""

    def __init__(self, significance_level: float = 0.05):
        self.significance_level = significance_level

    def kstest(
        self, reference: np.ndarray, production: np.ndarray
    ) -> DriftResult:
        statistic, p_value = stats.ks_2samp(reference, production)
        return DriftResult(
            statistic=float(statistic),
            p_value=float(p_value),
            drifted=p_value < self.significance_level,
            method="ks_test",
        )

    def psi(
        self,
        reference: np.ndarray,
        production: np.ndarray,
        bins: int = 10,
    ) -> DriftResult:
        ref_hist, bin_edges = np.histogram(reference, bins=bins)
        prod_hist, _ = np.histogram(production, bins=bin_edges)

        ref_pct = np.clip(ref_hist / len(reference), 1e-4, None)
        prod_pct = np.clip(prod_hist / len(production), 1e-4, None)

        psi_value = float(np.sum((prod_pct - ref_pct) * np.log(prod_pct / ref_pct)))
        return DriftResult(
            statistic=psi_value,
            p_value=0.0,
            drifted=psi_value > 0.2,
            method="psi",
        )

    def chi_squared(
        self,
        reference: np.ndarray,
        production: np.ndarray,
        bins: int = 10,
    ) -> DriftResult:
        quantiles = np.linspace(0, 100, bins + 1)
        bin_edges = np.percentile(reference, quantiles)
        bin_edges[0] = -np.inf
        bin_edges[-1] = np.inf

        ref_hist, _ = np.histogram(reference, bins=bin_edges)
        prod_hist, _ = np.histogram(production, bins=bin_edges)

        ref_prop = ref_hist / len(reference)
        expected = ref_prop * len(production)

        mask = expected > 0
        o = prod_hist[mask].astype(float)
        e = expected[mask]

        chi2 = float(np.sum((o - e) ** 2 / e))
        df = max(mask.sum() - 1, 1)
        p_value = float(1.0 - stats.chi2.cdf(chi2, df))

        return DriftResult(
            statistic=chi2,
            p_value=p_value,
            drifted=p_value < self.significance_level,
            method="chi_squared",
        )

    def detect_all(
        self, reference: np.ndarray, production: np.ndarray
    ) -> dict[str, DriftResult]:
        return {
            "ks_test": self.kstest(reference, production),
            "psi": self.psi(reference, production),
            "chi_squared": self.chi_squared(reference, production),
        }
