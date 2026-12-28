#!/usr/bin/env python
"""
Calibration of the hybrid jolt detector on synthetic series.

For each growth regime (exponential, logistic, jolt), series length and noise
level, this script generates seeded series with mcjolt.generator, runs the
detector exactly as run_mc.py does with --use-hybrid-detector (Savitzky-Golay
derivatives, then detect_jolt_hybrid at its default thresholds), and records
how often the detector reports a jolt. For the exponential and logistic
regimes that share is the false-positive rate.

It changes no threshold and reads no real data. The output is a statement of
what the detector does today.

Usage:
    python calibrate.py [--n-draws 200] [--output results/calibration.json]
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import scipy

from mcjolt.estimator import detect_jolt_hybrid, estimate_derivatives
from mcjolt.generator import generate_series

SCHEMA_VERSION = 1
BASE_SEED = 42  # the SEED of run_mc.py
N_DRAWS = 200
LENGTHS = (12, 24, 48)
NOISE_LEVELS = (0.01, 0.05, 0.1)

# The regime parameters of run_mc.create_regime_params(), repeated here because
# importing run_mc pulls in pandas, matplotlib and seaborn.
REGIME_PARAMS: Dict[str, Dict[str, float]] = {
    "exponential": {"growth_rate": 2.0},
    "logistic": {"growth_rate": 10.0, "capacity": 1.0, "midpoint": 0.5},
    "jolt": {"base_rate": 2.0, "jolt_magnitude": 10.0, "jolt_time": 0.5, "jolt_width": 0.02},
}

# Does the detection rate rise with the size of the jolt? 100 points is the
# default series length of run_mc.py.
SWEEP_MAGNITUDES = (0.5, 2.0, 5.0, 10.0)
SWEEP_LENGTHS = (24, 48, 100)
SWEEP_NOISE = 0.01

DEFAULT_OUTPUT = Path(__file__).resolve().parent / "results" / "calibration.json"


def detect(kind: str, params: Dict[str, float], n_points: int, noise_std: float, seed: int) -> bool:
    """Generate one seeded series and say whether the hybrid detector reports a jolt."""
    t, y = generate_series(kind, params, n_points=n_points, noise_std=noise_std, device="cpu", seed=seed)
    derivs = estimate_derivatives(t, y, method="savgol")
    detected, _ = detect_jolt_hybrid(
        third_deriv=derivs["third_deriv"],
        second_deriv=derivs["second_deriv"],
        first_deriv=derivs["first_deriv"],
    )
    return bool(detected)


def count_detections(kind: str, params: Dict[str, float], n_points: int, noise_std: float, n_draws: int) -> int:
    """Detections over n_draws series seeded BASE_SEED, BASE_SEED + 1, ..."""
    return sum(detect(kind, params, n_points, noise_std, BASE_SEED + i) for i in range(n_draws))


def build_report(n_draws: int = N_DRAWS) -> Dict:
    """Compute the calibration report. Same inputs and library versions give the same report."""
    if n_draws < 1:
        raise ValueError("n_draws must be at least 1")

    grid: List[Dict] = []
    for regime, params in REGIME_PARAMS.items():
        for n_points in LENGTHS:
            for noise_std in NOISE_LEVELS:
                detections = count_detections(regime, params, n_points, noise_std, n_draws)
                grid.append({
                    "regime": regime,
                    "n_points": n_points,
                    "noise_std": noise_std,
                    "n_draws": n_draws,
                    "detections": detections,
                    "detection_rate": detections / n_draws,
                    "is_false_positive_rate": regime != "jolt",
                })

    sweep: List[Dict] = []
    for n_points in SWEEP_LENGTHS:
        for magnitude in SWEEP_MAGNITUDES:
            params = {**REGIME_PARAMS["jolt"], "jolt_magnitude": magnitude}
            detections = count_detections("jolt", params, n_points, SWEEP_NOISE, n_draws)
            sweep.append({
                "jolt_magnitude": magnitude,
                "n_points": n_points,
                "noise_std": SWEEP_NOISE,
                "n_draws": n_draws,
                "detections": detections,
                "detection_rate": detections / n_draws,
            })

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_by": "simulations/monte_carlo_jolt/calibrate.py",
        "data": "synthetic series from mcjolt.generator; no real data",
        "detector": {
            "derivatives": "estimate_derivatives(method='savgol'), default window and polyorder",
            "decision": "detect_jolt_hybrid, default weights and thresholds",
            "final_threshold": 0.6,
            "peak_norm_factor": 15.0,
            "duration_norm_multiplier": 2.0,
            "min_duration": 2,
        },
        "base_seed": BASE_SEED,
        "n_draws": n_draws,
        "regime_params": REGIME_PARAMS,
        "library_versions": {"numpy": np.__version__, "scipy": scipy.__version__},
        "grid": grid,
        "jolt_magnitude_sweep": sweep,
    }


def write_report(report: Dict, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate the hybrid jolt detector on synthetic series")
    parser.add_argument("--n-draws", type=int, default=N_DRAWS, help="Seeded series per cell. Default: 200")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Where to write the JSON report")
    args = parser.parse_args()

    report = build_report(n_draws=args.n_draws)
    path = write_report(report, args.output)

    print(f"{'regime':<12} {'points':>6} {'noise':>6} {'rate':>7}")
    for row in report["grid"]:
        print(f"{row['regime']:<12} {row['n_points']:>6} {row['noise_std']:>6} {row['detection_rate']:>7.3f}")
    print(f"Report written to {path}")


if __name__ == "__main__":
    main()
