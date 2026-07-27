import numpy as np
from typing import Optional

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    plt = None


class Visualizer:
    """Generate drift and performance charts."""

    @staticmethod
    def plot_drift(
        reference: np.ndarray,
        production: np.ndarray,
        title: str = "Data Drift",
        save_path: Optional[str] = None,
    ) -> None:
        if plt is None:
            raise ImportError("matplotlib is required for visualization")
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        axes[0].hist(reference, bins=30, alpha=0.7, label="Reference", density=True)
        axes[0].hist(production, bins=30, alpha=0.7, label="Production", density=True)
        axes[0].set_title("Distribution Comparison")
        axes[0].legend()

        sorted_ref = np.sort(reference)
        sorted_prod = np.sort(production)
        ref_cdf = np.arange(1, len(sorted_ref) + 1) / len(sorted_ref)
        prod_cdf = np.arange(1, len(sorted_prod) + 1) / len(sorted_prod)
        axes[1].plot(sorted_ref, ref_cdf, label="Reference")
        axes[1].plot(sorted_prod, prod_cdf, label="Production")
        axes[1].set_title("CDF Comparison")
        axes[1].legend()

        fig.suptitle(title)
        plt.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=150)
        plt.close(fig)

    @staticmethod
    def plot_performance(
        timestamps: list[str],
        values: dict[str, list[float]],
        title: str = "Model Performance",
        save_path: Optional[str] = None,
    ) -> None:
        if plt is None:
            raise ImportError("matplotlib is required for visualization")
        fig, ax = plt.subplots(figsize=(10, 5))
        for metric, vals in values.items():
            ax.plot(timestamps[: len(vals)], vals, marker="o", label=metric)
        ax.set_title(title)
        ax.set_xlabel("Time")
        ax.set_ylabel("Value")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=150)
        plt.close(fig)

    @staticmethod
    def plot_alerts(
        alert_counts: dict[str, int],
        title: str = "Alerts by Metric",
        save_path: Optional[str] = None,
    ) -> None:
        if plt is None:
            raise ImportError("matplotlib is required for visualization")
        fig, ax = plt.subplots(figsize=(8, 5))
        metrics = list(alert_counts.keys())
        counts = list(alert_counts.values())
        ax.bar(metrics, counts, color="salmon")
        ax.set_title(title)
        ax.set_ylabel("Alert Count")
        plt.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=150)
        plt.close(fig)
