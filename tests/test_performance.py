import sys
import os
import pytest
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.performance_tracker import PerformanceTracker
from src.alerting import AlertManager, Alert


@pytest.fixture
def tracker():
    return PerformanceTracker()


@pytest.fixture
def alert_manager():
    return AlertManager()


class TestPerformanceTrackerRecord:
    def test_record_single(self, tracker):
        entry = tracker.record("m1", accuracy=0.9)
        assert entry.model_name == "m1"
        assert entry.metrics["accuracy"] == 0.9

    def test_record_multiple_metrics(self, tracker):
        entry = tracker.record("m1", accuracy=0.9, precision=0.85, recall=0.8)
        assert len(entry.metrics) == 3

    def test_records_accumulate(self, tracker):
        tracker.record("m1", accuracy=0.9)
        tracker.record("m1", accuracy=0.92)
        assert len(tracker.records) == 2


class TestPerformanceTrackerHistory:
    def test_get_history(self, tracker):
        tracker.record("m1", accuracy=0.9)
        tracker.record("m1", accuracy=0.92)
        history = tracker.get_history("m1")
        assert len(history) == 2

    def test_get_history_specific_metric(self, tracker):
        tracker.record("m1", accuracy=0.9, precision=0.8)
        history = tracker.get_history("m1", metric="accuracy")
        assert len(history) == 1
        assert history[0]["metric"] == "accuracy"
        assert history[0]["value"] == 0.9

    def test_get_history_different_models(self, tracker):
        tracker.record("m1", accuracy=0.9)
        tracker.record("m2", accuracy=0.85)
        history = tracker.get_history("m1")
        assert len(history) == 1

    def test_get_history_empty(self, tracker):
        history = tracker.get_history("nonexistent")
        assert history == []


class TestPerformanceTrackerLatest:
    def test_get_latest(self, tracker):
        tracker.record("m1", accuracy=0.9)
        tracker.record("m1", accuracy=0.95)
        latest = tracker.get_latest("m1")
        assert latest.metrics["accuracy"] == 0.95

    def test_get_latest_none(self, tracker):
        assert tracker.get_latest("nonexistent") is None


class TestPerformanceTrackerCompare:
    def test_compare_models(self, tracker):
        tracker.record("m1", accuracy=0.9)
        tracker.record("m2", accuracy=0.95)
        result = tracker.compare_models("m1", "m2", "accuracy")
        assert result["winner"] == "m2"

    def test_compare_same_score(self, tracker):
        tracker.record("m1", accuracy=0.9)
        tracker.record("m2", accuracy=0.9)
        result = tracker.compare_models("m1", "m2", "accuracy")
        assert result["winner"] == "m2"

    def test_compare_missing_model(self, tracker):
        result = tracker.compare_models("m1", "m2", "accuracy")
        assert "error" in result


class TestPerformanceTrackerSummary:
    def test_summary(self, tracker):
        tracker.record("m1", accuracy=0.8)
        tracker.record("m1", accuracy=0.9)
        tracker.record("m1", accuracy=1.0)
        s = tracker.summary("m1")
        assert s["accuracy"]["count"] == 3
        assert s["accuracy"]["mean"] == pytest.approx(0.9)
        assert s["accuracy"]["min"] == 0.8
        assert s["accuracy"]["max"] == 1.0
        assert s["accuracy"]["latest"] == 1.0

    def test_summary_empty(self, tracker):
        assert tracker.summary("nonexistent") == {}


class TestAlertManager:
    def test_add_rule(self, alert_manager):
        rule = alert_manager.add_threshold_rule("accuracy", min_value=0.8)
        assert rule.metric == "accuracy"
        assert rule.min_value == 0.8

    def test_alert_triggered(self, alert_manager):
        alert_manager.add_threshold_rule("accuracy", min_value=0.8)
        alerts = alert_manager.check({"accuracy": 0.7})
        assert len(alerts) == 1
        assert alerts[0].value == 0.7

    def test_no_alert_within_range(self, alert_manager):
        alert_manager.add_threshold_rule("accuracy", min_value=0.8, max_value=1.0)
        alerts = alert_manager.check({"accuracy": 0.9})
        assert len(alerts) == 0

    def test_max_threshold(self, alert_manager):
        alert_manager.add_threshold_rule("loss", max_value=0.5)
        alerts = alert_manager.check({"loss": 0.8})
        assert len(alerts) == 1

    def test_callback(self, alert_manager):
        received = []
        alert_manager.on_alert(lambda a: received.append(a))
        alert_manager.add_threshold_rule("acc", min_value=0.9)
        alert_manager.check({"acc": 0.5})
        assert len(received) == 1

    def test_multiple_rules(self, alert_manager):
        alert_manager.add_threshold_rule("a", min_value=0.5)
        alert_manager.add_threshold_rule("b", max_value=10)
        alerts = alert_manager.check({"a": 0.1, "b": 20})
        assert len(alerts) == 2

    def test_get_alerts(self, alert_manager):
        alert_manager.add_threshold_rule("x", min_value=0)
        alert_manager.check({"x": -1})
        assert len(alert_manager.get_alerts()) == 1

    def test_clear_alerts(self, alert_manager):
        alert_manager.add_threshold_rule("x", min_value=0)
        alert_manager.check({"x": -1})
        alert_manager.clear_alerts()
        assert len(alert_manager.get_alerts()) == 0

    def test_missing_metric_no_alert(self, alert_manager):
        alert_manager.add_threshold_rule("acc", min_value=0.8)
        alerts = alert_manager.check({"loss": 0.3})
        assert len(alerts) == 0

    def test_alert_message(self, alert_manager):
        alert_manager.add_threshold_rule("acc", min_value=0.8)
        alerts = alert_manager.check({"acc": 0.5})
        assert "below min" in alerts[0].message
