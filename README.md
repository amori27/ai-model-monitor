# ai-model-monitor

![CI](https://github.com/amori27/ai-model-monitor/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

A lightweight AI model monitoring and drift detection toolkit for ML pipelines.

## Features

- **Data Drift Detection** - Kolmogorov-Smirnov test, Population Stability Index (PSI), Chi-squared test
- **Performance Tracking** - Track accuracy, precision, recall, F1 over time
- **Alerting System** - Threshold-based alerts with callback support
- **Visualization** - Drift and performance charts via matplotlib

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

```python
from src.drift_detector import DriftDetector
from src.performance_tracker import PerformanceTracker
from src.alerting import AlertManager

# Detect drift between reference and production data
detector = DriftDetector()
result = detector.kstest(reference_data, production_data)
print(f"KS statistic: {result.statistic}, p-value: {result.p_value}")

# Track model performance
tracker = PerformanceTracker()
tracker.record("model_v1", accuracy=0.95, precision=0.93, recall=0.91)
history = tracker.get_history("model_v1")

# Set up alerts
alert_mgr = AlertManager()
alert_mgr.add_threshold_rule("accuracy", min_value=0.85)
alert_mgr.check({"accuracy": 0.82})
```

## Drift Detection Methods

| Method | Description | Best For |
|--------|-------------|----------|
| KS Test | Distribution comparison | Continuous data |
| PSI | Population shift | Production monitoring |
| Chi-squared | Categorical comparison | Discrete features |

## License

MIT
