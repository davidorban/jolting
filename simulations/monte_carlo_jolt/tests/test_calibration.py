"""Calibration: how often the detector says "jolt", per regime, length and noise.

The committed results/calibration.json is the recorded baseline. These tests
recompute the rates from seeded series and compare them with that file.
Regenerate it with `python calibrate.py` and commit it with a logged reason.
"""

import json
from pathlib import Path

import pytest

import calibrate

REPORT_PATH = Path(__file__).resolve().parents[1] / "results" / "calibration.json"
CELLS = [(n, noise) for n in (12, 24, 48) for noise in (0.01, 0.05, 0.1)]


@pytest.fixture(scope="module")
def fresh():
    return calibrate.build_report(n_draws=200)


@pytest.fixture(scope="module")
def recorded():
    assert REPORT_PATH.exists(), f"{REPORT_PATH} is missing; run `python calibrate.py`"
    return json.loads(REPORT_PATH.read_text())


def rate(report, regime, n_points, noise_std):
    rows = [
        row
        for row in report["grid"]
        if row["regime"] == regime and row["n_points"] == n_points and row["noise_std"] == noise_std
    ]
    assert len(rows) == 1, f"expected one row for {regime}, {n_points} points, noise {noise_std}; found {len(rows)}"
    return rows[0]["detection_rate"]


def test_report_covers_every_regime_length_and_noise_level(recorded):
    assert recorded["n_draws"] == 200
    assert len(recorded["grid"]) == 27
    for regime in ("exponential", "logistic", "jolt"):
        for n_points, noise_std in CELLS:
            assert 0.0 <= rate(recorded, regime, n_points, noise_std) <= 1.0
    for row in recorded["grid"]:
        assert row["is_false_positive_rate"] == (row["regime"] != "jolt")
        assert row["detection_rate"] == row["detections"] / row["n_draws"]


def test_false_positive_rate_on_exponential_is_reported(fresh, recorded, tmp_path, record_property):
    # Fails only when the report is missing or incomplete. The numbers are recorded, not judged.
    written = calibrate.write_report(fresh, tmp_path / "calibration.json")
    reread = json.loads(written.read_text())

    for n_points, noise_std in CELLS:
        fresh_rate = rate(reread, "exponential", n_points, noise_std)
        recorded_rate = rate(recorded, "exponential", n_points, noise_std)
        assert 0.0 <= fresh_rate <= 1.0
        record_property(f"exponential_fpr_n{n_points}_noise{noise_std}", fresh_rate)
        print(f"exponential false-positive rate, {n_points} points, noise {noise_std}: "
              f"{fresh_rate:.3f} (recorded {recorded_rate:.3f})")


def test_logistic_inflection_is_not_called_a_jolt_more_often_than_the_recorded_baseline(fresh, recorded):
    worse = []
    for n_points, noise_std in CELLS:
        now = rate(fresh, "logistic", n_points, noise_std)
        baseline = rate(recorded, "logistic", n_points, noise_std)
        if now > baseline:
            worse.append(f"{n_points} points, noise {noise_std}: {baseline:.3f} -> {now:.3f}")
    assert not worse, "logistic false-positive rate rose above the recorded baseline:\n" + "\n".join(worse)


def test_recomputing_the_report_is_deterministic(fresh):
    again = calibrate.build_report(n_draws=20)
    twice = calibrate.build_report(n_draws=20)
    assert again == twice
    assert fresh["base_seed"] == again["base_seed"]


def sweep_rates(report, n_points):
    rows = [row for row in report["jolt_magnitude_sweep"] if row["n_points"] == n_points]
    rows.sort(key=lambda row: row["jolt_magnitude"])
    assert [row["jolt_magnitude"] for row in rows] == [0.5, 2.0, 5.0, 10.0]
    return [row["detection_rate"] for row in rows]


def test_detection_rate_does_not_decrease_with_jolt_magnitude(fresh):
    rates = sweep_rates(fresh, n_points=24)
    assert rates == sorted(rates), f"detection rate by magnitude at 24 points: {rates}"
    assert rates[-1] > rates[0]


@pytest.mark.xfail(
    strict=True,
    reason="Recorded defect: at 48 and 100 points the detector fires more often on a jolt of "
    "magnitude 0.5 than on one of magnitude 2 or 5. Remove this marker when the detector is fixed.",
)
@pytest.mark.parametrize("n_points", [48, 100])
def test_detection_rate_does_not_decrease_with_jolt_magnitude_on_longer_series(fresh, n_points):
    rates = sweep_rates(fresh, n_points=n_points)
    assert rates == sorted(rates), f"detection rate by magnitude at {n_points} points: {rates}"
