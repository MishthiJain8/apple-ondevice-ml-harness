from __future__ import annotations

from typing import Callable

import numpy as np


def add_gaussian_noise(x: np.ndarray, noise_std: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return x + rng.normal(loc=0.0, scale=noise_std, size=x.shape)


def prediction_stability(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    noise_std: float,
    trials: int,
    seed: int,
) -> dict:
    baseline = predict_fn(x)
    stability_scores: list[float] = []

    for offset in range(trials):
        perturbed = add_gaussian_noise(x, noise_std=noise_std, seed=seed + offset)
        trial_pred = predict_fn(perturbed)
        stability_scores.append(float(np.mean(trial_pred == baseline)))

    return {
        "noise_std": noise_std,
        "trials": trials,
        "avg_prediction_stability": float(np.mean(stability_scores)) if stability_scores else 0.0,
    }

