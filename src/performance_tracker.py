from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional
import json


@dataclass
class MetricsRecord:
    model_name: str
    timestamp: datetime
    metrics: dict[str, float]


class PerformanceTracker:
    """Track model performance metrics over time."""

    def __init__(self):
        self.records: list[MetricsRecord] = []

    def record(self, model_name: str, **metrics: float) -> MetricsRecord:
        entry = MetricsRecord(
            model_name=model_name,
            timestamp=datetime.now(),
            metrics=metrics,
        )
        self.records.append(entry)
        return entry

    def get_history(
        self, model_name: str, metric: Optional[str] = None
    ) -> list[dict]:
        results = []
        for r in self.records:
            if r.model_name == model_name:
                if metric:
                    if metric in r.metrics:
                        results.append(
                            {
                                "timestamp": r.timestamp.isoformat(),
                                "metric": metric,
                                "value": r.metrics[metric],
                            }
                        )
                else:
                    results.append(
                        {
                            "timestamp": r.timestamp.isoformat(),
                            "metrics": dict(r.metrics),
                        }
                    )
        return results

    def get_latest(self, model_name: str) -> Optional[MetricsRecord]:
        for r in reversed(self.records):
            if r.model_name == model_name:
                return r
        return None

    def compare_models(
        self, model_a: str, model_b: str, metric: str
    ) -> dict:
        latest_a = self.get_latest(model_a)
        latest_b = self.get_latest(model_b)
        if not latest_a or not latest_b:
            return {"error": "Model not found"}
        val_a = latest_a.metrics.get(metric, 0)
        val_b = latest_b.metrics.get(metric, 0)
        return {
            model_a: val_a,
            model_b: val_b,
            "winner": model_a if val_a > val_b else model_b,
        }

    def summary(self, model_name: str) -> dict:
        values = {}
        for r in self.records:
            if r.model_name == model_name:
                for k, v in r.metrics.items():
                    values.setdefault(k, []).append(v)
        result = {}
        for metric, vals in values.items():
            result[metric] = {
                "count": len(vals),
                "mean": sum(vals) / len(vals),
                "min": min(vals),
                "max": max(vals),
                "latest": vals[-1],
            }
        return result
