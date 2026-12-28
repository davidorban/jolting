"""What the derivative estimator and the hybrid jolt detector do today."""

import numpy as np
import pytest

from calibrate import REGIME_PARAMS, detect
from mcjolt.estimator import detect_jolt_hybrid, estimate_derivatives
from mcjolt.generator import generate_series


def test_derivatives_of_known_cubic_match_analytic_values():
    t = np.linspace(0, 1, 100)

    derivs = estimate_derivatives(t, t**3)

    interior = slice(10, -10)
    np.testing.assert_allclose(derivs["third_deriv"][interior], 6.0, rtol=0.05)
    np.testing.assert_allclose(derivs["second_deriv"][interior], 6.0 * t[interior], rtol=0.05)
    np.testing.assert_allclose(derivs["first_deriv"][interior], 3.0 * t[interior] ** 2, rtol=0.05)


def test_third_derivative_of_a_cubic_is_wrong_at_the_edges_and_worst_at_the_latest_points():
    # Recorded behaviour, not a requirement. The stacked np.gradient calls are
    # one-sided at the edges. On t**3 the true value is 6 everywhere; the first
    # two estimates are 3 and 4.5 and the last three are about -68, -144 and
    # -145. The latest points of a series are where a recent jolt would show.
    t = np.linspace(0, 1, 100)

    third = estimate_derivatives(t, t**3)["third_deriv"]

    np.testing.assert_allclose(third[:2], [3.0, 4.5], rtol=1e-4)
    np.testing.assert_allclose(third[-3:], [-68.25, -144.0, -145.5], rtol=1e-4)
    np.testing.assert_allclose(third[2:-3], 6.0, rtol=1e-4)


@pytest.mark.parametrize("n_points", [12, 24, 48, 100])
def test_noiseless_jolt_series_is_detected(n_points):
    t, y = generate_series("jolt", REGIME_PARAMS["jolt"], n_points=n_points, noise_std=0.0, device="cpu")
    derivs = estimate_derivatives(t, y, method="savgol")

    detected, info = detect_jolt_hybrid(derivs["third_deriv"], derivs["second_deriv"], derivs["first_deriv"])

    assert detected
    assert info["score"] > 0.6


@pytest.mark.parametrize("kind", ["exponential", "logistic"])
@pytest.mark.parametrize("n_points", [12, 24, 48, 100])
def test_noiseless_series_without_a_jolt_is_not_detected(kind, n_points):
    assert not detect(kind, REGIME_PARAMS[kind], n_points=n_points, noise_std=0.0, seed=0)


@pytest.mark.parametrize("kind", ["exponential", "logistic", "jolt"])
@pytest.mark.parametrize("method", ["savgol", "spline"])
def test_short_series_returns_a_result_not_an_exception(kind, method):
    t, y = generate_series(kind, REGIME_PARAMS[kind], n_points=8, noise_std=0.01, device="cpu", seed=1)

    derivs = estimate_derivatives(t, y, method=method)
    detected, info = detect_jolt_hybrid(derivs["third_deriv"], derivs["second_deriv"], derivs["first_deriv"])

    assert all(len(derivs[key]) == 8 for key in ("y_smooth", "first_deriv", "second_deriv", "third_deriv"))
    assert detected in (True, False)
    assert 0.0 <= info["score"] <= 1.0


def test_a_noiseless_jolt_is_missed_at_8_points():
    # Recorded behaviour: 8 points are too few for the detector, with no noise at all.
    assert not detect("jolt", REGIME_PARAMS["jolt"], n_points=8, noise_std=0.0, seed=0)


@pytest.mark.parametrize("n_points", [2, 3, 5])
def test_series_too_short_to_smooth_gives_zero_derivatives_and_no_jolt(n_points):
    t, y = generate_series("jolt", REGIME_PARAMS["jolt"], n_points=n_points, noise_std=0.01, device="cpu", seed=1)

    derivs = estimate_derivatives(t, y, method="savgol")
    detected, _ = detect_jolt_hybrid(derivs["third_deriv"], derivs["second_deriv"], derivs["first_deriv"])

    assert np.all(derivs["third_deriv"] == 0)
    assert not detected
