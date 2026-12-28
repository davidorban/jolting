"""What the synthetic series generator does today."""

import numpy as np
import pytest

from calibrate import REGIME_PARAMS
from mcjolt.generator import generate_series


@pytest.mark.parametrize("kind", ["exponential", "logistic", "jolt"])
def test_generator_is_deterministic_with_seed(kind):
    kwargs = dict(n_points=48, noise_std=0.05, device="cpu")
    t1, y1 = generate_series(kind, REGIME_PARAMS[kind], seed=7, **kwargs)
    t2, y2 = generate_series(kind, REGIME_PARAMS[kind], seed=7, **kwargs)
    _, y3 = generate_series(kind, REGIME_PARAMS[kind], seed=8, **kwargs)

    np.testing.assert_array_equal(t1, t2)
    np.testing.assert_array_equal(y1, y2)
    assert not np.array_equal(y1, y3)


def test_exponential_series_has_constant_log_slope_without_noise():
    t, y = generate_series("exponential", {"growth_rate": 2.0}, n_points=48, noise_std=0.0, device="cpu")

    slopes = np.diff(np.log(y)) / np.diff(t)

    np.testing.assert_allclose(slopes, 2.0, rtol=1e-9)


def test_time_axis_runs_from_zero_to_one_whatever_the_length():
    for n_points in (8, 12, 100):
        t, y = generate_series("exponential", {"growth_rate": 2.0}, n_points=n_points, noise_std=0.0, device="cpu")
        assert len(t) == len(y) == n_points
        assert t[0] == 0.0 and t[-1] == 1.0


def test_noiseless_logistic_stays_below_capacity_and_is_half_at_midpoint():
    t, y = generate_series("logistic", REGIME_PARAMS["logistic"], n_points=101, noise_std=0.0, device="cpu")

    assert np.all(np.diff(y) > 0)
    assert y.max() < 1.0
    assert y[50] == pytest.approx(0.5)


def test_noiseless_jolt_follows_the_base_exponential_before_the_jolt_and_exceeds_it_after():
    params = REGIME_PARAMS["jolt"]
    t, y = generate_series("jolt", params, n_points=101, noise_std=0.0, device="cpu")
    base = np.exp(params["base_rate"] * t)

    np.testing.assert_allclose(y[t < 0.3], base[t < 0.3], rtol=1e-3)
    assert np.all(y[t > 0.6] > 100 * base[t > 0.6])


def test_unknown_regime_is_rejected():
    with pytest.raises(ValueError, match="Unknown growth regime"):
        generate_series("linear", {}, n_points=10, device="cpu")
