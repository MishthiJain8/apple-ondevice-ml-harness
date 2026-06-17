from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from .metrics import classification_metrics, fairness_gap, latency_metrics
from .privacy import add_gaussian_noise, prediction_stability
from .report import readiness_score


@dataclass(frozen=True)
class EvaluationConfig:
    latency_runs: int = 100
    noise_std: float = 0.08
    privacy_trials: int = 8
    seed: int = 42


class ModelEvaluator:
    def __init__(self, model: Any, config: EvaluationConfig | None = None) -> None:
        self.model = model
        self.config = config or EvaluationConfig()

    def evaluate(self, x_test: np.ndarray, y_test: np.ndarray, groups: np.ndarray) -> dict:
        memory_before = _rss_mb()

        y_pred = self.model.predict(x_test)
        performance = classification_metrics(y_test, y_pred)
        latency = latency_metrics(self.model.predict, x_test, runs=self.config.latency_runs)
        fairness = fairness_gap(y_test, y_pred, groups)
        privacy = prediction_stability(
            self.model.predict,
            x_test,
            noise_std=self.config.noise_std,
            trials=self.config.privacy_trials,
            seed=self.config.seed,
        )

        noisy_x = add_gaussian_noise(x_test, noise_std=self.config.noise_std, seed=self.config.seed)
        noisy_pred = self.model.predict(noisy_x)
        noisy_metrics = classification_metrics(y_test, noisy_pred)

        memory_after = _rss_mb()

        report = {
            "config": asdict(self.config),
            "performance": performance,
            "latency": latency,
            "fairness": fairness,
            "privacy": privacy,
            "robustness": {
                "noise_std": self.config.noise_std,
                "accuracy_under_noise": noisy_metrics.accuracy,
                "macro_f1_under_noise": noisy_metrics.macro_f1,
            },
            "memory": {
                "rss_before_mb": round(memory_before, 3),
                "rss_after_mb": round(memory_after, 3),
                "delta_mb": round(memory_after - memory_before, 3),
            },
        }
        report["deployment_readiness"] = readiness_score(report)
        return report


def _rss_mb() -> float:
    try:
        import psutil

        return psutil.Process().memory_info().rss / (1024 * 1024)
    except Exception:
        return 0.0
