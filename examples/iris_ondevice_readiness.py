from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))

from harness import EvaluationConfig, ModelEvaluator
from harness.report import write_json_report


class KNearestCentroidClassifier:
    def fit(self, x: np.ndarray, y: np.ndarray) -> "KNearestCentroidClassifier":
        self.labels = np.array(sorted(set(y.tolist())))
        self.mean = x.mean(axis=0)
        self.std = x.std(axis=0) + 1e-8
        scaled_x = (x - self.mean) / self.std
        self.centroids = np.array([scaled_x[y == label].mean(axis=0) for label in self.labels])
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        scaled_x = (x - self.mean) / self.std
        distances = np.linalg.norm(scaled_x[:, None, :] - self.centroids[None, :, :], axis=2)
        return self.labels[np.argmin(distances, axis=1)]


def load_demo_iris() -> tuple[np.ndarray, np.ndarray]:
    # Embedded Iris subset keeps the starter project runnable without network or sklearn.
    x = np.array(
        [
            [5.1, 3.5, 1.4, 0.2], [4.9, 3.0, 1.4, 0.2], [4.7, 3.2, 1.3, 0.2],
            [4.6, 3.1, 1.5, 0.2], [5.0, 3.6, 1.4, 0.2], [5.4, 3.9, 1.7, 0.4],
            [5.0, 3.4, 1.5, 0.2], [4.4, 2.9, 1.4, 0.2], [4.8, 3.4, 1.6, 0.2],
            [5.7, 2.8, 4.1, 1.3], [6.3, 3.3, 4.7, 1.6], [4.9, 2.4, 3.3, 1.0],
            [6.6, 2.9, 4.6, 1.3], [5.2, 2.7, 3.9, 1.4], [5.0, 2.0, 3.5, 1.0],
            [5.9, 3.0, 4.2, 1.5], [6.0, 2.2, 4.0, 1.0], [6.1, 2.9, 4.7, 1.4],
            [6.3, 3.3, 6.0, 2.5], [5.8, 2.7, 5.1, 1.9], [7.1, 3.0, 5.9, 2.1],
            [6.3, 2.9, 5.6, 1.8], [6.5, 3.0, 5.8, 2.2], [7.6, 3.0, 6.6, 2.1],
            [4.9, 2.5, 4.5, 1.7], [7.3, 2.9, 6.3, 1.8], [6.7, 2.5, 5.8, 1.8],
        ],
        dtype=float,
    )
    y = np.array([0] * 9 + [1] * 9 + [2] * 9)
    return x, y


def train_test_split(x: np.ndarray, y: np.ndarray, test_every: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    test_mask = np.arange(len(x)) % test_every == 0
    return x[~test_mask], x[test_mask], y[~test_mask], y[test_mask]


def synthetic_groups(x: np.ndarray) -> np.ndarray:
    """Create demo user groups from feature ranges for fairness-gap testing."""
    return np.where(x[:, 0] > np.median(x[:, 0]), "group_high_feature_0", "group_low_feature_0")


def main() -> None:
    x, y = load_demo_iris()
    x_train, x_test, y_train, y_test = train_test_split(x, y)

    model = KNearestCentroidClassifier()
    model.fit(x_train, y_train)

    groups = synthetic_groups(x_test)
    evaluator = ModelEvaluator(model, EvaluationConfig(latency_runs=100, noise_std=0.06))
    report = evaluator.evaluate(x_test, y_test, groups)

    output_path = Path("reports/iris_readiness_report.json")
    write_json_report(report, output_path)

    print(f"Readiness score: {report['deployment_readiness']['score']}")
    print(f"Interpretation: {report['deployment_readiness']['interpretation']}")
    print(f"Wrote report to {output_path}")


if __name__ == "__main__":
    main()
