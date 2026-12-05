"""Unit tests for fixed-income domain math: Nelson-Siegel, DCF pricing, duration, DV01."""

import numpy as np
import pytest

from src.domain.pricing import (
    NelsonSiegelCurve,
    dcf_bond_price,
    dcf_bond_price_and_sensitivities_batch,
    modified_duration_and_dv01,
    yield_interval_to_price_interval,
)


def test_nelson_siegel_curve_shape_and_shift() -> None:
    curve = NelsonSiegelCurve()
    maturities = np.array([0.01, 0.5, 2.0, 5.0, 10.0, 30.0])
    yields = curve.yield_at(maturities)
    assert yields.shape == maturities.shape
    assert np.all(np.isfinite(yields))
    assert np.all(yields > 0.0)

    # Parallel +50 bps shift increases every point by 0.0050
    shifted = curve.shifted(parallel_shift_bps=50.0)
    shifted_yields = shifted.yield_at(maturities)
    np.testing.assert_allclose(shifted_yields - yields, 0.0050, atol=1e-12)


@pytest.mark.parametrize("coupon_freq", [1, 2, 4])
@pytest.mark.parametrize("coupon_rate", [0.02, 0.055, 0.09])
@pytest.mark.parametrize("years_to_maturity", [1.0, 3.0, 5.0, 10.0])
def test_par_bond_pricing(coupon_freq: int, coupon_rate: float, years_to_maturity: float) -> None:
    face_value = 100.0
    price = dcf_bond_price(
        face_value=face_value,
        coupon_rate=coupon_rate,
        coupon_freq=coupon_freq,
        years_to_maturity=years_to_maturity,
        ytm=coupon_rate,
    )
    assert abs(price - face_value) < 1e-6


def test_pull_to_par_as_maturity_approaches_zero() -> None:
    face_value = 100.0
    for coupon_rate, ytm in [(0.02, 0.08), (0.12, 0.04), (0.0, 0.07)]:
        p_far = dcf_bond_price(face_value, coupon_rate, 2, 5.0, ytm)
        p_mid = dcf_bond_price(face_value, coupon_rate, 2, 0.25, ytm)
        p_near = dcf_bond_price(face_value, coupon_rate, 2, 1e-4, ytm)
        assert abs(p_near - face_value) < 1e-3
        assert abs(p_near - face_value) < abs(p_mid - face_value) < abs(p_far - face_value)


def test_strict_inverse_yield_to_price_monotonicity() -> None:
    yields = np.linspace(0.01, 0.25, 25)
    for ttm in [0.37, 2.0, 7.35, 20.0]:
        prices = [dcf_bond_price(100.0, 0.06, 2, ttm, float(y)) for y in yields]
        assert all(p > 0.0 for p in prices)
        assert all(prices[i] > prices[i + 1] for i in range(len(prices) - 1))


def test_yield_interval_to_price_interval_inversion() -> None:
    p_low, p_pt, p_high = yield_interval_to_price_interval(
        face_value=100.0,
        coupon_rate=0.06,
        coupon_freq=2,
        years_to_maturity=5.25,
        ytm_lower=0.05,
        ytm_point=0.07,
        ytm_upper=0.09,
    )
    assert 0.0 < p_low < p_pt < p_high
    assert np.isclose(p_low, dcf_bond_price(100.0, 0.06, 2, 5.25, 0.09))
    assert np.isclose(p_high, dcf_bond_price(100.0, 0.06, 2, 5.25, 0.05))


def test_duration_and_dv01_against_finite_differences() -> None:
    face_value = 100.0
    coupon_rate = 0.05
    freq = 2
    ytm = 0.06
    h = 1e-6

    for ttm in [0.35, 2.0, 5.0, 12.75]:
        mod_dur, dv01 = modified_duration_and_dv01(face_value, coupon_rate, freq, ttm, ytm)
        p0 = dcf_bond_price(face_value, coupon_rate, freq, ttm, ytm)
        p_minus = dcf_bond_price(face_value, coupon_rate, freq, ttm, ytm - h)
        p_plus = dcf_bond_price(face_value, coupon_rate, freq, ttm, ytm + h)
        fd_dollar_dur = (p_minus - p_plus) / (2.0 * h)
        fd_mod_dur = fd_dollar_dur / p0
        fd_dv01 = fd_dollar_dur * 1e-4

        assert mod_dur > 0.0
        assert dv01 > 0.0
        assert abs(mod_dur - fd_mod_dur) < 1e-6
        assert abs(dv01 - fd_dv01) < 1e-9

    # Longer maturity increases duration for standard coupon bond
    d_short, dv_short = modified_duration_and_dv01(100.0, 0.05, 2, 2.0, 0.06)
    d_long, dv_long = modified_duration_and_dv01(100.0, 0.05, 2, 10.0, 0.06)
    assert d_long > d_short
    assert dv_long > dv_short


def test_vectorized_batch_matches_scalar_pricing() -> None:
    rng = np.random.default_rng(7)
    n = 150
    fv = rng.uniform(50.0, 1000.0, size=n)
    cr = rng.uniform(0.0, 0.14, size=n)
    cf = rng.choice([1, 2, 4], size=n)
    ttm = rng.uniform(0.05, 30.0, size=n)
    ytm = rng.uniform(0.01, 0.25, size=n)

    cp_vec, md_vec, dv_vec = dcf_bond_price_and_sensitivities_batch(fv, cr, cf, ttm, ytm)
    for i in range(n):
        cp_s = dcf_bond_price(float(fv[i]), float(cr[i]), int(cf[i]), float(ttm[i]), float(ytm[i]))
        md_s, dv_s = modified_duration_and_dv01(float(fv[i]), float(cr[i]), int(cf[i]), float(ttm[i]), float(ytm[i]))
        assert abs(cp_vec[i] - cp_s) < 1e-9
        assert abs(md_vec[i] - md_s) < 1e-9
        assert abs(dv_vec[i] - dv_s) < 1e-11
