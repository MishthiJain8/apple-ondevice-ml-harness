from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np


class ReportEncoder(json.JSONEncoder):
    def default(self, obj: Any) -> Any:
        if is_dataclass(obj):
            return asdict(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        return super().default(obj)


def write_json_report(report: dict, path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, cls=ReportEncoder), encoding="utf-8")


def readiness_score(report: dict) -> dict:
    performance = asdict(report["performance"]) if is_dataclass(report["performance"]) else report["performance"]
    latency = asdict(report["latency"]) if is_dataclass(report["latency"]) else report["latency"]

    accuracy = performance["accuracy"]
    macro_f1 = performance["macro_f1"]
    stability = report["privacy"]["avg_prediction_stability"]
    robustness = report["robustness"]["accuracy_under_noise"]
    fairness_penalty = report["fairness"]["max_accuracy_gap"]
    latency_ms = latency["avg_latency_ms"]

    latency_score = max(0.0, min(1.0, 1.0 - latency_ms / 50.0))
    score = (
        accuracy * 0.25
        + macro_f1 * 0.20
        + stability * 0.20
        + robustness * 0.15
        + latency_score * 0.10
        + (1.0 - fairness_penalty) * 0.10
    )

    return {
        "score": round(float(score), 4),
        "interpretation": "ready" if score >= 0.85 else "needs review" if score >= 0.70 else "not ready",
    }
