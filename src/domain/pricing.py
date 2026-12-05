"""Deterministic, vectorized fixed-income analytics: Nelson-Siegel curve, DCF, Duration, DV01."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple, Union

import numpy as np

ArrayLike = Union[float, int, np.ndarray]

MIN_VALID_YTM = 1e-4   # 1 bps floor to guarantee strictly positive discounting
MAX_VALID_YTM = 1.50   # 150% ceiling to avoid extreme numerical blowup


@dataclass(frozen=True)
class NelsonSiegelCurve:
    """Parametric Nelson-Siegel benchmark risk-free spot/par yield curve.

    y(T) = beta0 + beta1 * ((1 - exp(-T/tau)) / (T/tau))
                 + beta2 * (((1 - exp(-T/tau)) / (T/tau)) - exp(-T/tau))
    """

    beta0: float = 0.048
    beta1: float = -0.012
    beta2: float = 0.008
    tau: float = 2.0

    def __post_init__(self) -> None:
        if self.tau <= 0.0:
            raise ValueError(f"Nelson-Siegel decay parameter tau must be > 0, got {self.tau}")

    def yield_at(self, maturity: ArrayLike) -> Union[float, np.ndarray]:
        """Evaluate benchmark annual yield (decimal) for maturity T > 0."""
        is_scalar = np.ndim(maturity) == 0
        t = np.asarray(maturity, dtype=np.float64)
        if np.any(t <= 0.0):
            raise ValueError("Maturity must be strictly positive (T > 0).")

        x = t / self.tau
        # Numerically stable (1 - exp(-x)) / x using expm1 and Taylor expansion near 0
        factor1 = np.where(x < 1e-6, 1.0 - 0.5 * x + (x ** 2) / 6.0, -np.expm1(-x) / x)
        exp_neg_x = np.exp(-x)
        factor2 = factor1 - exp_neg_x
        y = self.beta0 + self.beta1 * factor1 + self.beta2 * factor2
        y = np.clip(y, MIN_VALID_YTM, MAX_VALID_YTM)
        return float(y) if is_scalar else y

    def yield_bps_at(self, maturity: ArrayLike) -> Union[float, np.ndarray]:
        """Evaluate benchmark annual yield in basis points."""
        y = self.yield_at(maturity)
        return float(y * 1e4) if np.ndim(y) == 0 else y * 1e4

    def shifted(self, parallel_shift_bps: float = 0.0, slope_shift_bps: float = 0.0) -> "NelsonSiegelCurve":
        """Return a new shifted NelsonSiegelCurve (used for stress testing)."""
        return NelsonSiegelCurve(
            beta0=self.beta0 + parallel_shift_bps / 1e4,
            beta1=self.beta1 + slope_shift_bps / 1e4,
            beta2=self.beta2,
            tau=self.tau,
        )

    def to_dict(self) -> dict[str, float]:
        """Serialize curve parameters."""
        return {
            "beta0": float(self.beta0),
            "beta1": float(self.beta1),
            "beta2": float(self.beta2),
            "tau": float(self.tau),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, float]) -> "NelsonSiegelCurve":
        """Deserialize curve parameters."""
        return cls(
            beta0=float(payload["beta0"]),
            beta1=float(payload["beta1"]),
            beta2=float(payload["beta2"]),
            tau=float(payload["tau"]),
        )


def _compute_clean_dirty_and_deriv(
    face_value: float,
    coupon_rate: float,
    coupon_freq: int,
    years_to_maturity: float,
    ytm: float,
) -> Tuple[float, float, float]:
    """Compute (clean_price, dirty_price, dP_dy) for a single bond cleanly."""
    if face_value <= 0.0:
        raise ValueError(f"face_value must be > 0, got {face_value}")
    if coupon_rate < 0.0:
        raise ValueError(f"coupon_rate must be >= 0, got {coupon_rate}")
    if coupon_freq not in (1, 2, 4):
        raise ValueError(f"coupon_freq must be 1, 2, or 4, got {coupon_freq}")
    if years_to_maturity <= 0.0:
        raise ValueError(f"years_to_maturity must be > 0, got {years_to_maturity}")

    r = ytm / coupon_freq
    if r <= -1.0:
        raise ValueError(f"Periodic yield ytm/coupon_freq must be > -1, got {r}")

    m = years_to_maturity * coupon_freq
    coupon_cf = face_value * coupon_rate / coupon_freq

    nearest_int = round(m)
    if abs(m - nearest_int) < 1e-9:
        n_periods = max(1, int(nearest_int))
        t_first = 1.0
        m_exact = float(n_periods)
    else:
        n_periods = int(np.ceil(m))
        t_first = m - np.floor(m)
        m_exact = m

    k = np.arange(n_periods, dtype=np.float64)
    times_periods = t_first + k
    base = 1.0 + r
    disc_coupons = base ** (-times_periods)
    disc_principal = base ** (-m_exact)

    dirty_price = float(coupon_cf * np.sum(disc_coupons) + face_value * disc_principal)
    accrued_interest = float(coupon_cf * (1.0 - t_first))
    clean_price = float(max(1e-9, dirty_price - accrued_interest))

    # Exact analytical derivative dP_clean/dy = dP_dirty/dy
    weighted_sum = float(
        coupon_cf * np.sum((times_periods / coupon_freq) * disc_coupons)
        + face_value * (m_exact / coupon_freq) * disc_principal
    )
    dp_dy = -weighted_sum / base
    return clean_price, dirty_price, dp_dy


def dcf_bond_price(
    face_value: float,
    coupon_rate: float,
    coupon_freq: int,
    years_to_maturity: float,
    ytm: float,
) -> float:
    """Exact discounted cash flow clean bond price (handles fractional stub periods)."""
    clean_price, _, _ = _compute_clean_dirty_and_deriv(
        face_value=face_value,
        coupon_rate=coupon_rate,
        coupon_freq=coupon_freq,
        years_to_maturity=years_to_maturity,
        ytm=ytm,
    )
    return clean_price


def modified_duration_and_dv01(
    face_value: float,
    coupon_rate: float,
    coupon_freq: int,
    years_to_maturity: float,
    ytm: float,
) -> Tuple[float, float]:
    """Compute analytical Modified Duration (years) and DV01 ($ per 1 bp yield move)."""
    clean_price, _, dp_dy = _compute_clean_dirty_and_deriv(
        face_value=face_value,
        coupon_rate=coupon_rate,
        coupon_freq=coupon_freq,
        years_to_maturity=years_to_maturity,
        ytm=ytm,
    )
    dollar_duration = max(0.0, -dp_dy)
    mod_duration = dollar_duration / clean_price
    dv01 = dollar_duration * 1e-4
    return float(mod_duration), float(dv01)


def yield_interval_to_price_interval(
    face_value: float,
    coupon_rate: float,
    coupon_freq: int,
    years_to_maturity: float,
    ytm_lower: float,
    ytm_point: float,
    ytm_upper: float,
) -> Tuple[float, float, float]:
    """Convert yield interval [ytm_lower, ytm_point, ytm_upper] to inverted price interval.

    CRITICAL INVARIANT: Higher yields produce lower bond prices, so:
      price_lower <- ytm_upper
      clean_price <- ytm_point
      price_upper <- ytm_lower
    """
    y_low, y_pt, y_high = sorted((float(ytm_lower), float(ytm_point), float(ytm_upper)))
    y_low = float(np.clip(y_low, MIN_VALID_YTM, MAX_VALID_YTM))
    y_pt = float(np.clip(y_pt, y_low, MAX_VALID_YTM))
    y_high = float(np.clip(y_high, y_pt, MAX_VALID_YTM))

    price_lower = dcf_bond_price(face_value, coupon_rate, coupon_freq, years_to_maturity, y_high)
    clean_price = dcf_bond_price(face_value, coupon_rate, coupon_freq, years_to_maturity, y_pt)
    price_upper = dcf_bond_price(face_value, coupon_rate, coupon_freq, years_to_maturity, y_low)

    # Guard strict ordering under extreme floating-point rounding
    clean_price = float(np.clip(clean_price, price_lower, price_upper))
    return float(price_lower), float(clean_price), float(price_upper)


def dcf_bond_price_and_sensitivities_batch(
    face_values: np.ndarray,
    coupon_rates: np.ndarray,
    coupon_freqs: np.ndarray,
    years_to_maturity: np.ndarray,
    ytms: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized clean bond price, Modified Duration, and DV01 across N bonds."""
    fv = np.asarray(face_values, dtype=np.float64)
    cr = np.asarray(coupon_rates, dtype=np.float64)
    cf_arr = np.asarray(coupon_freqs, dtype=np.int64)
    ytm_arr = np.asarray(ytms, dtype=np.float64)
    ttm = np.asarray(years_to_maturity, dtype=np.float64)

    n_bonds = fv.shape[0]
    if n_bonds == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty, empty

    clean_prices = np.empty(n_bonds, dtype=np.float64)
    mod_durations = np.empty(n_bonds, dtype=np.float64)
    dv01s = np.empty(n_bonds, dtype=np.float64)

    # Group by coupon frequency (1, 2, 4) for fast vectorized dense matrix evaluation
    for freq in (1, 2, 4):
        mask = cf_arr == freq
        if not np.any(mask):
            continue

        fv_g = fv[mask]
        cr_g = cr[mask]
        ttm_g = ttm[mask]
        y_g = np.clip(ytm_arr[mask], MIN_VALID_YTM, MAX_VALID_YTM)

        m = ttm_g * freq
        nearest_int = np.rint(m)
        is_exact = np.abs(m - nearest_int) < 1e-9

        n_periods = np.where(is_exact, np.maximum(1, nearest_int.astype(np.int64)), np.ceil(m).astype(np.int64))
        t_first = np.where(is_exact, 1.0, m - np.floor(m))
        m_exact = np.where(is_exact, n_periods.astype(np.float64), m)

        max_n = int(np.max(n_periods))
        # Chunk rows if matrix would exceed ~25M cells to bound peak memory
        chunk_size = max(1, min(len(fv_g), 25_000_000 // max(1, max_n)))

        cp_out = np.empty_like(fv_g)
        md_out = np.empty_like(fv_g)
        dv_out = np.empty_like(fv_g)

        for start in range(0, len(fv_g), chunk_size):
            end = min(start + chunk_size, len(fv_g))
            n_sub = n_periods[start:end]
            local_max_n = int(np.max(n_sub))
            k_grid = np.arange(local_max_n, dtype=np.float64)[None, :]
            active = k_grid < n_sub[:, None]

            times_p = t_first[start:end, None] + k_grid
            base = (1.0 + y_g[start:end] / freq)[:, None]
            # Avoid invalid exponents on masked-out entries by clamping times_p safely
            safe_times = np.where(active, times_p, 0.0)
            disc_c = np.where(active, base ** (-safe_times), 0.0)
            disc_p = (base[:, 0]) ** (-m_exact[start:end])

            coupon_cf = fv_g[start:end] * cr_g[start:end] / freq
            dirty = coupon_cf * np.sum(disc_c, axis=1) + fv_g[start:end] * disc_p
            ai = coupon_cf * (1.0 - t_first[start:end])
            clean = np.maximum(1e-9, dirty - ai)

            weighted = (
                coupon_cf * np.sum((safe_times / freq) * disc_c, axis=1)
                + fv_g[start:end] * (m_exact[start:end] / freq) * disc_p
            )
            dollar_dur = np.maximum(0.0, weighted / base[:, 0])
            cp_out[start:end] = clean
            md_out[start:end] = dollar_dur / clean
            dv_out[start:end] = dollar_dur * 1e-4

        clean_prices[mask] = cp_out
        mod_durations[mask] = md_out
        dv01s[mask] = dv_out

    return clean_prices, mod_durations, dv01s
