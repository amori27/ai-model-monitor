from dataclasses import dataclass, field
from typing import Callable, Optional
from datetime import datetime


@dataclass
class ThresholdRule:
    metric: str
    min_value: Optional[float] = None
    max_value: Optional[float] = None


@dataclass
class Alert:
    rule: ThresholdRule
    value: float
    message: str
    timestamp: datetime


class AlertManager:
    """Threshold-based alerting system for model metrics."""

    def __init__(self):
        self.rules: list[ThresholdRule] = []
        self.alerts: list[Alert] = []
        self.callbacks: list[Callable[[Alert], None]] = []

    def add_threshold_rule(
        self,
        metric: str,
        min_value: Optional[float] = None,
        max_value: Optional[float] = None,
    ) -> ThresholdRule:
        rule = ThresholdRule(metric=metric, min_value=min_value, max_value=max_value)
        self.rules.append(rule)
        return rule

    def on_alert(self, callback: Callable[[Alert], None]) -> None:
        self.callbacks.append(callback)

    def check(self, metrics: dict[str, float]) -> list[Alert]:
        triggered = []
        for rule in self.rules:
            value = metrics.get(rule.metric)
            if value is None:
                continue
            alert = None
            if rule.min_value is not None and value < rule.min_value:
                alert = Alert(
                    rule=rule,
                    value=value,
                    message=f"{rule.metric}={value} below min {rule.min_value}",
                    timestamp=datetime.now(),
                )
            elif rule.max_value is not None and value > rule.max_value:
                alert = Alert(
                    rule=rule,
                    value=value,
                    message=f"{rule.metric}={value} above max {rule.max_value}",
                    timestamp=datetime.now(),
                )
            if alert:
                self.alerts.append(alert)
                triggered.append(alert)
                for cb in self.callbacks:
                    cb(alert)
        return triggered

    def get_alerts(self) -> list[Alert]:
        return list(self.alerts)

    def clear_alerts(self) -> None:
        self.alerts.clear()
