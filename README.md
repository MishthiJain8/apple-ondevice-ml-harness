# Privacy-Preserving On-Device ML Evaluation Harness

Apple-aligned project for evaluating whether a machine-learning model is ready for private, on-device deployment.

The harness benchmarks:
- accuracy and class-level performance
- latency and throughput
- memory footprint
- robustness under noisy inputs
- fairness gaps across synthetic user groups
- privacy sensitivity through prediction stability under input perturbation

It also includes a SwiftUI demo skeleton for running a Core ML model locally on device.

## Why this project matters

Modern ML products should be accurate, fast, robust, and privacy-respecting. This project turns those goals into measurable checks and a simple deployment-readiness score.

## Structure

```text
.
├── harness/
│   ├── evaluator.py
│   ├── metrics.py
│   ├── privacy.py
│   └── report.py
├── examples/
│   └── iris_ondevice_readiness.py
├── swift-demo/
│   └── OnDeviceMLDemo/
│       ├── ContentView.swift
│       ├── ModelRunner.swift
│       └── OnDeviceMLDemoApp.swift
├── requirements.txt
└── RESUME_BULLETS.md
```

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python examples/iris_ondevice_readiness.py
```

The example writes a JSON report to:

```text
reports/iris_readiness_report.json
```

## Optional Core ML export

Install Core ML tools:

```bash
pip install coremltools
```

Then extend the example to convert the trained classifier into `.mlmodel` format and drop it into the SwiftUI app.

## Apple internship positioning

This project maps well to Apple AIML language:
- on-device machine learning
- privacy-aware evaluation
- model robustness and fairness
- latency and memory benchmarking
- interactive Swift/Core ML prototype
- reproducible experiments and analysis

# apple-ondevice-ml-harness
