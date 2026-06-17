from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class PerformanceMetrics:
    accuracy: float
    macro_f1: float
    classification_report: dict


@dataclass(frozen=True)
class LatencyMetrics:
    avg_latency_ms: float
    p95_latency_ms: float
    throughput_per_second: float


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> PerformanceMetrics:
    labels = sorted(set(y_true.tolist()) | set(y_pred.tolist()))
    report: dict[str, dict[str, float]] = {}
    f1_values: list[float] = []

    for label in labels:
        true_positive = int(np.sum((y_true == label) & (y_pred == label)))
        false_positive = int(np.sum((y_true != label) & (y_pred == label)))
        false_negative = int(np.sum((y_true == label) & (y_pred != label)))

        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        f1_values.append(f1)
        report[str(label)] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1),
            "support": int(np.sum(y_true == label)),
        }

    return PerformanceMetrics(
        accuracy=float(np.mean(y_true == y_pred)),
        macro_f1=float(np.mean(f1_values)) if f1_values else 0.0,
        classification_report=report,
    )


def latency_metrics(predict_fn: Callable[[np.ndarray], np.ndarray], x: np.ndarray, runs: int) -> LatencyMetrics:
    timings: list[float] = []

    for row in x[: min(len(x), runs)]:
        sample = row.reshape(1, -1)
        start = time.perf_counter()
        predict_fn(sample)
        timings.append((time.perf_counter() - start) * 1000)

    if not timings:
        return LatencyMetrics(avg_latency_ms=0.0, p95_latency_ms=0.0, throughput_per_second=0.0)

    avg = float(np.mean(timings))
    p95 = float(np.percentile(timings, 95))
    throughput = float(1000.0 / avg) if avg > 0 else 0.0
    return LatencyMetrics(avg_latency_ms=avg, p95_latency_ms=p95, throughput_per_second=throughput)


def fairness_gap(y_true: np.ndarray, y_pred: np.ndarray, groups: np.ndarray) -> dict:
    group_scores: dict[str, float] = {}
    for group in sorted(set(groups.tolist())):
        mask = groups == group
        group_scores[str(group)] = float(np.mean(y_true[mask] == y_pred[mask]))

    values = list(group_scores.values())
    gap = max(values) - min(values) if values else 0.0
    return {"group_accuracy": group_scores, "max_accuracy_gap": float(gap)}
