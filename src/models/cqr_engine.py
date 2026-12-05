"""Conformalized Quantile Regression (CQR) + Mondrian Calibration Valuation Engine."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from xgboost import XGBRegressor

from src.domain.pricing import (
    MAX_VALID_YTM,
    MIN_VALID_YTM,
    NelsonSiegelCurve,
    dcf_bond_price_and_sensitivities_batch,
)
from src.domain.schemas import (
    BondInstrument,
    ConfidenceFlagType,
    LIQUIDITY_TIERS,
    ValuationResult,
)
from src.models.features import BondFeatureExtractor, records_to_dataframe

ENGINE_ARTIFACT_VERSION = "1.0.0"


def split_market_data(
    df: pd.DataFrame,
    train_frac: float = 0.65,
    calib_frac: float = 0.20,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Deterministically split dataset into disjoint train (65%), calib (20%), test (15%)."""
    if not (0.0 < train_frac < 1.0 and 0.0 < calib_frac < 1.0 and train_frac + calib_frac < 1.0):
        raise ValueError("Invalid split fractions; train_frac + calib_frac must be < 1.0.")

    n = len(df)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)

    n_train = int(round(n * train_frac))
    n_calib = int(round(n * calib_frac))
    train_idx = perm[:n_train]
    calib_idx = perm[n_train : n_train + n_calib]
    test_idx = perm[n_train + n_calib :]

    return (
        df.iloc[train_idx].reset_index(drop=True),
        df.iloc[calib_idx].reset_index(drop=True),
        df.iloc[test_idx].reset_index(drop=True),
    )


def conformal_quantile(scores: np.ndarray, confidence_level: float) -> float:
    """Compute exact finite-sample conformal quantile ceil((n+1)*(1-alpha))/n."""
    arr = np.asarray(scores, dtype=np.float64)
    n = len(arr)
    if n == 0:
        raise ValueError("Cannot compute conformal quantile from empty conformity scores.")
    q_rank = int(np.ceil((n + 1) * confidence_level))
    if q_rank > n:
        return float(np.max(arr))
    q_rank = max(1, q_rank)
    sorted_scores = np.sort(arr)
    return float(sorted_scores[q_rank - 1])


def assign_confidence_flag(uncertainty_width_bps: float, liquidity_tier: str) -> ConfidenceFlagType:
    """Assign human-readable risk flag from calibrated uncertainty width & tier."""
    if uncertainty_width_bps >= 350.0 or liquidity_tier == "DISTRESSED":
        return "STRESSED_WIDE_INTERVAL"
    if uncertainty_width_bps >= 150.0 or liquidity_tier == "LOW":
        return "LOW_CONFIDENCE"
    if uncertainty_width_bps >= 60.0 or liquidity_tier == "MEDIUM":
        return "MODERATE_CONFIDENCE"
    return "HIGH_CONFIDENCE"


class IlliquidValuationEngine:
    """Hybrid Quantitative + Monotone XGBoost CQR + Mondrian Conformal Engine."""

    def __init__(
        self,
        confidence_level: float = 0.90,
        min_group_samples: int = 30,
        random_seed: int = 42,
        curve: Optional[NelsonSiegelCurve] = None,
    ) -> None:
        if not (0.0 < confidence_level < 1.0):
            raise ValueError(f"confidence_level must be in (0, 1), got {confidence_level}")
        self.confidence_level = float(confidence_level)
        self.alpha = 1.0 - self.confidence_level
        self.min_group_samples = int(min_group_samples)
        self.random_seed = int(random_seed)
        self.curve = curve or NelsonSiegelCurve()

        self.feature_extractor = BondFeatureExtractor()
        self.base_anchor: Optional[Ridge] = None
        self.base_anchor_indices_: Tuple[int, ...] = (0, 1, 2, 4, 6, 8, 11)
        self.model_low: Optional[XGBRegressor] = None
        self.model_med: Optional[XGBRegressor] = None
        self.model_high: Optional[XGBRegressor] = None
        self.disp_low: Optional[XGBRegressor] = None
        self.disp_high: Optional[XGBRegressor] = None

        self.calib_scores_global_: np.ndarray = np.empty(0, dtype=np.float64)
        self.calib_scores_by_tier_: Dict[str, np.ndarray] = {}
        self.calib_norm_scores_global_: np.ndarray = np.empty(0, dtype=np.float64)
        self.calib_norm_scores_by_tier_: Dict[str, np.ndarray] = {}
        self.mondrian_quantiles_: Dict[str, float] = {}
        self.global_quantile_: float = 0.0
        self.is_fitted_: bool = False

    def _build_quantile_regressor(
        self,
        quantile_alpha: float,
        monotone_constraints: Optional[Tuple[int, ...]] = None,
        n_estimators: int = 240,
        max_depth: int = 5,
    ) -> XGBRegressor:
        return XGBRegressor(
            objective="reg:quantileerror",
            quantile_alpha=float(quantile_alpha),
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=0.055,
            subsample=0.85,
            colsample_bytree=0.90,
            min_child_weight=8,
            reg_lambda=2.0,
            tree_method="hist",
            monotone_constraints=monotone_constraints or self.feature_extractor.monotone_constraints_,
            random_state=self.random_seed,
            n_jobs=4,
        )

    def fit(
        self,
        train_df: pd.DataFrame,
        calib_df: pd.DataFrame,
        target_col: str = "true_spread_bps",
    ) -> "IlliquidValuationEngine":
        """Fit feature pipeline + quantile models strictly on train_df, then calibrate on calib_df."""
        if "instrument_id" in train_df.columns and "instrument_id" in calib_df.columns:
            overlap = set(train_df["instrument_id"]).intersection(set(calib_df["instrument_id"]))
            if overlap:
                raise ValueError(
                    f"Data leakage detected: {len(overlap)} overlapping instrument_ids between train and calibration sets."
                )

        y_train = train_df[target_col].to_numpy(dtype=np.float64)
        X_train = self.feature_extractor.fit_transform(train_df)

        # Fit strictly non-negative linear structural anchor on 40% of train signal
        # so XGBoost residuals stay monotone while guaranteeing strict credit slope & OOD extrapolation.
        X_anchor = X_train[:, self.base_anchor_indices_]
        self.base_anchor = Ridge(alpha=5.0, positive=True, random_state=self.random_seed)
        self.base_anchor.fit(X_anchor, 0.40 * y_train)
        if float(self.base_anchor.coef_[0]) < 0.5:
            self.base_anchor.coef_[0] = 0.5

        base_train = self.base_anchor.predict(X_anchor)
        y_res = y_train - base_train

        q_low = self.alpha / 2.0
        q_high = 1.0 - self.alpha / 2.0

        self.model_low = self._build_quantile_regressor(q_low)
        self.model_med = self._build_quantile_regressor(0.50)
        self.model_high = self._build_quantile_regressor(q_high)

        self.model_low.fit(X_train, y_res)
        self.model_med.fit(X_train, y_res)
        self.model_high.fit(X_train, y_res)

        # Compute 2-fold out-of-fold median predictions strictly inside train_df
        # to learn monotone heteroscedastic tail dispersion without calibration leakage.
        kf = KFold(n_splits=2, shuffle=True, random_state=self.random_seed)
        oof_med = np.empty_like(y_train)
        for tr_idx, va_idx in kf.split(X_train):
            fold_med = self._build_quantile_regressor(0.50, n_estimators=180, max_depth=5)
            fold_med.fit(X_train[tr_idx], y_res[tr_idx])
            oof_med[va_idx] = base_train[va_idx] + fold_med.predict(X_train[va_idx])

        res_lo = np.maximum(0.0, oof_med - y_train)
        res_hi = np.maximum(0.0, y_train - oof_med)
        X_disp = self.feature_extractor.to_dispersion_matrix(X_train)

        disp_q = min(0.95, max(0.75, 1.0 - self.alpha))
        self.disp_low = self._build_quantile_regressor(
            disp_q,
            monotone_constraints=self.feature_extractor.dispersion_monotone_constraints_,
            n_estimators=160,
            max_depth=4,
        )
        self.disp_high = self._build_quantile_regressor(
            disp_q,
            monotone_constraints=self.feature_extractor.dispersion_monotone_constraints_,
            n_estimators=160,
            max_depth=4,
        )
        self.disp_low.fit(X_disp, res_lo)
        self.disp_high.fit(X_disp, res_hi)

        self.calibrate(calib_df, target_col=target_col)
        self._configure_inference_boosters()
        self.is_fitted_ = True
        return self

    def _configure_inference_boosters(self) -> None:
        """Set single-thread inference on boosters to prevent OpenMP thread contention under load."""
        for model in (self.model_low, self.model_med, self.model_high, self.disp_low, self.disp_high):
            if model is not None:
                model.set_params(n_jobs=1)
                model.get_booster().set_param({"nthread": 1})

    def _predict_raw_sorted_quantiles(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predict [q_low, q_med, q_high] enforcing non-crossing and monotone dispersion."""
        if self.model_low is None or self.model_med is None or self.model_high is None:
            raise RuntimeError("Engine models have not been trained or loaded.")

        X_f32 = np.ascontiguousarray(X, dtype=np.float32)
        base_pred = (
            self.base_anchor.predict(X[:, self.base_anchor_indices_]).astype(np.float64)
            if self.base_anchor is not None
            else np.zeros(X.shape[0], dtype=np.float64)
        )
        q_med = base_pred + self.model_med.get_booster().inplace_predict(X_f32).astype(np.float64)
        if self.disp_low is not None and self.disp_high is not None:
            X_disp = np.ascontiguousarray(self.feature_extractor.to_dispersion_matrix(X_f32), dtype=np.float32)
            s_lo = np.maximum(1.0, self.disp_low.get_booster().inplace_predict(X_disp).astype(np.float64))
            s_hi = np.maximum(1.0, self.disp_high.get_booster().inplace_predict(X_disp).astype(np.float64))
            return q_med - s_lo, q_med, q_med + s_hi

        raw = np.column_stack(
            [
                base_pred + self.model_low.get_booster().inplace_predict(X_f32),
                q_med,
                base_pred + self.model_high.get_booster().inplace_predict(X_f32),
            ]
        ).astype(np.float64)
        sorted_q = np.sort(raw, axis=1)
        return sorted_q[:, 0], sorted_q[:, 1], sorted_q[:, 2]

    def calibrate(self, calib_df: pd.DataFrame, target_col: str = "true_spread_bps") -> None:
        """Perform Mondrian split conformal calibration on unseen calibration data."""
        X_cal = self.feature_extractor.transform(calib_df)
        y_cal = calib_df[target_col].to_numpy(dtype=np.float64)
        tiers_cal = calib_df["liquidity_tier"].astype(str).to_numpy()

        q_low, q_med, q_high = self._predict_raw_sorted_quantiles(X_cal)

        # Standard CQR conformity score: E_i = max(q_low(x_i) - y_i, y_i - q_high(x_i))
        scores = np.maximum(q_low - y_cal, y_cal - q_high)
        self.calib_scores_global_ = scores
        self.global_quantile_ = conformal_quantile(scores, self.confidence_level)

        # Normalized dispersion scores around median for arbitrary confidence levels (ECE curve / UI slider)
        s_lo = np.maximum(1.0, q_med - q_low)
        s_hi = np.maximum(1.0, q_high - q_med)
        norm_scores = np.maximum(0.0, np.maximum((q_med - y_cal) / s_lo, (y_cal - q_med) / s_hi))
        self.calib_norm_scores_global_ = norm_scores

        self.calib_scores_by_tier_ = {}
        self.calib_norm_scores_by_tier_ = {}
        self.mondrian_quantiles_ = {}

        for tier in LIQUIDITY_TIERS:
            mask = tiers_cal == tier
            tier_scores = scores[mask]
            tier_norm = norm_scores[mask]
            self.calib_scores_by_tier_[tier] = tier_scores
            self.calib_norm_scores_by_tier_[tier] = tier_norm
            if len(tier_scores) >= self.min_group_samples:
                self.mondrian_quantiles_[tier] = conformal_quantile(tier_scores, self.confidence_level)
            else:
                self.mondrian_quantiles_[tier] = self.global_quantile_

    def _resolve_spread_intervals(
        self,
        q_low: np.ndarray,
        q_med: np.ndarray,
        q_high: np.ndarray,
        tiers: np.ndarray,
        confidence_level: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        conf = float(confidence_level if confidence_level is not None else self.confidence_level)
        if not (0.0 < conf < 1.0):
            raise ValueError(f"confidence_level must be in (0, 1), got {conf}")

        n = len(q_med)
        spread_low = np.empty(n, dtype=np.float64)
        spread_high = np.empty(n, dtype=np.float64)

        use_exact_cqr = abs(conf - self.confidence_level) < 1e-9
        if use_exact_cqr:
            for i in range(n):
                tier = str(tiers[i])
                q_margin = self.mondrian_quantiles_.get(tier, self.global_quantile_)
                lo = q_low[i] - q_margin
                hi = q_high[i] + q_margin
                # If q_margin < 0 slightly over-shrank around q_med, widen safely to bracket q_med
                spread_low[i] = min(lo, q_med[i])
                spread_high[i] = max(hi, q_med[i])
        else:
            s_lo = np.maximum(1.0, q_med - q_low)
            s_hi = np.maximum(1.0, q_high - q_med)
            scale_by_tier: Dict[str, float] = {}
            global_scale = conformal_quantile(self.calib_norm_scores_global_, conf)
            for tier in LIQUIDITY_TIERS:
                arr = self.calib_norm_scores_by_tier_.get(tier, np.empty(0))
                if len(arr) >= self.min_group_samples:
                    scale_by_tier[tier] = conformal_quantile(arr, conf)
                else:
                    scale_by_tier[tier] = global_scale

            for i in range(n):
                scale = max(0.0, scale_by_tier.get(str(tiers[i]), global_scale))
                spread_low[i] = q_med[i] - scale * s_lo[i]
                spread_high[i] = q_med[i] + scale * s_hi[i]

        # Enforce strictly non-negative spread bounds & exact ordering
        spread_point = np.maximum(0.0, q_med)
        spread_low = np.maximum(0.0, np.minimum(spread_low, spread_point))
        spread_high = np.maximum(spread_point, spread_high)
        return spread_low, spread_point, spread_high, conf

    def predict_arrays(
        self,
        inputs: Union[pd.DataFrame, Sequence[BondInstrument], Sequence[Mapping[str, object]]],
        confidence_level: Optional[float] = None,
        curve_override: Optional[NelsonSiegelCurve] = None,
    ) -> Dict[str, np.ndarray]:
        """Vectorized batch inference returning raw NumPy arrays (for fast evaluation/benchmarks)."""
        if not self.is_fitted_:
            raise RuntimeError("IlliquidValuationEngine must be fitted or loaded before prediction.")

        is_instrument_seq = (
            isinstance(inputs, (list, tuple)) and len(inputs) > 0 and isinstance(inputs[0], BondInstrument)
        )
        if is_instrument_seq:
            inst_list: Sequence[BondInstrument] = inputs  # type: ignore[assignment]
            X = self.feature_extractor.transform(inst_list)
            tiers = np.array([b.liquidity_tier for b in inst_list], dtype=object)
            ttm = np.clip(np.array([b.years_to_maturity for b in inst_list], dtype=np.float64), 1e-4, 100.0)
            fv = np.array([b.face_value for b in inst_list], dtype=np.float64)
            cr = np.array([b.coupon_rate for b in inst_list], dtype=np.float64)
            cf = np.array([b.coupon_freq for b in inst_list], dtype=np.int64)
            ids = np.array([b.instrument_id for b in inst_list], dtype=object)
        else:
            df = records_to_dataframe(inputs)
            if len(df) == 0:
                return {}
            X = self.feature_extractor.transform(df)
            tiers = df["liquidity_tier"].astype(str).to_numpy()
            ttm = np.clip(pd.to_numeric(df["years_to_maturity"]).to_numpy(dtype=np.float64), 1e-4, 100.0)
            fv = pd.to_numeric(df["face_value"]).to_numpy(dtype=np.float64) if "face_value" in df.columns else np.full(len(df), 100.0)
            cr = pd.to_numeric(df["coupon_rate"]).to_numpy(dtype=np.float64)
            cf = pd.to_numeric(df["coupon_freq"]).to_numpy(dtype=np.int64)
            ids = df["instrument_id"].astype(str).to_numpy() if "instrument_id" in df.columns else np.array([f"BOND_{i}" for i in range(len(df))])

        q_low, q_med, q_high = self._predict_raw_sorted_quantiles(X)

        spread_low, spread_point, spread_high, conf = self._resolve_spread_intervals(
            q_low=q_low,
            q_med=q_med,
            q_high=q_high,
            tiers=tiers,
            confidence_level=confidence_level,
        )

        active_curve = curve_override or self.curve

        rf_yields = active_curve.yield_at(ttm)
        ytm_lower = np.clip(rf_yields + spread_low / 1e4, MIN_VALID_YTM, MAX_VALID_YTM)
        ytm_point = np.clip(rf_yields + spread_point / 1e4, ytm_lower, MAX_VALID_YTM)
        ytm_upper = np.clip(rf_yields + spread_high / 1e4, ytm_point, MAX_VALID_YTM)

        # CRITICAL FINANCIAL INVARIANT: ytm_upper -> price_lower, ytm_lower -> price_upper
        price_lower, _, _ = dcf_bond_price_and_sensitivities_batch(fv, cr, cf, ttm, ytm_upper)
        clean_price, mod_duration, dv01 = dcf_bond_price_and_sensitivities_batch(fv, cr, cf, ttm, ytm_point)
        price_upper, _, _ = dcf_bond_price_and_sensitivities_batch(fv, cr, cf, ttm, ytm_lower)

        clean_price = np.clip(clean_price, price_lower, price_upper)
        width_bps = np.maximum(0.0, spread_high - spread_low)

        return {
            "instrument_id": ids,
            "liquidity_tier": tiers,
            "predicted_spread_bps": spread_point,
            "spread_lower_bps": spread_low,
            "spread_upper_bps": spread_high,
            "ytm_point": ytm_point,
            "ytm_lower": ytm_lower,
            "ytm_upper": ytm_upper,
            "clean_price": clean_price,
            "price_lower": price_lower,
            "price_upper": price_upper,
            "modified_duration": mod_duration,
            "dv01": dv01,
            "uncertainty_width_bps": width_bps,
            "confidence_level": np.full(len(ids), conf, dtype=np.float64),
        }

    def predict_batch(
        self,
        inputs: Union[pd.DataFrame, Sequence[BondInstrument], Sequence[Mapping[str, object]]],
        confidence_level: Optional[float] = None,
        curve_override: Optional[NelsonSiegelCurve] = None,
    ) -> List[ValuationResult]:
        """Vectorized batch inference returning validated ValuationResult models."""
        out = self.predict_arrays(
            inputs=inputs,
            confidence_level=confidence_level,
            curve_override=curve_override,
        )
        if not out:
            return []

        n = len(out["instrument_id"])
        results: List[ValuationResult] = []
        for i in range(n):
            tier = str(out["liquidity_tier"][i])
            width = float(out["uncertainty_width_bps"][i])
            results.append(
                ValuationResult(
                    instrument_id=str(out["instrument_id"][i]),
                    predicted_spread_bps=round(float(out["predicted_spread_bps"][i]), 4),
                    spread_lower_bps=round(float(out["spread_lower_bps"][i]), 4),
                    spread_upper_bps=round(float(out["spread_upper_bps"][i]), 4),
                    ytm_point=round(float(out["ytm_point"][i]), 6),
                    ytm_lower=round(float(out["ytm_lower"][i]), 6),
                    ytm_upper=round(float(out["ytm_upper"][i]), 6),
                    clean_price=round(float(out["clean_price"][i]), 6),
                    price_lower=round(float(out["price_lower"][i]), 6),
                    price_upper=round(float(out["price_upper"][i]), 6),
                    modified_duration=round(float(out["modified_duration"][i]), 6),
                    dv01=round(float(out["dv01"][i]), 6),
                    uncertainty_width_bps=round(width, 4),
                    confidence_level=float(out["confidence_level"][i]),
                    liquidity_tier=tier,  # type: ignore[arg-type]
                    confidence_flag=assign_confidence_flag(width, tier),
                )
            )
        return results

    def predict_one(
        self,
        instrument: Union[BondInstrument, Mapping[str, object]],
        confidence_level: Optional[float] = None,
        curve_override: Optional[NelsonSiegelCurve] = None,
    ) -> ValuationResult:
        """Predict valuation & conformal interval for a single bond."""
        return self.predict_batch(
            inputs=[instrument],
            confidence_level=confidence_level,
            curve_override=curve_override,
        )[0]

    def save(self, artifact_path: Union[str, Path]) -> Path:
        """Persist trained models, feature pipeline, curve, and Mondrian calibration state."""
        if not self.is_fitted_:
            raise RuntimeError("Cannot save an unfitted IlliquidValuationEngine.")
        path = Path(artifact_path)
        if path.suffix == "":
            path = path / "cqr_valuation_engine.joblib"
        path.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "version": ENGINE_ARTIFACT_VERSION,
            "confidence_level": self.confidence_level,
            "min_group_samples": self.min_group_samples,
            "random_seed": self.random_seed,
            "curve": self.curve.to_dict(),
            "feature_extractor": self.feature_extractor,
            "base_anchor": self.base_anchor,
            "base_anchor_indices": self.base_anchor_indices_,
            "model_low": self.model_low,
            "model_med": self.model_med,
            "model_high": self.model_high,
            "disp_low": self.disp_low,
            "disp_high": self.disp_high,
            "calib_scores_global": self.calib_scores_global_,
            "calib_scores_by_tier": self.calib_scores_by_tier_,
            "calib_norm_scores_global": self.calib_norm_scores_global_,
            "calib_norm_scores_by_tier": self.calib_norm_scores_by_tier_,
            "mondrian_quantiles": self.mondrian_quantiles_,
            "global_quantile": self.global_quantile_,
        }
        joblib.dump(payload, path, compress=3)
        return path

    @classmethod
    def load(cls, artifact_path: Union[str, Path]) -> "IlliquidValuationEngine":
        """Load serialized valuation engine from disk."""
        path = Path(artifact_path)
        if path.is_dir():
            path = path / "cqr_valuation_engine.joblib"
        payload = joblib.load(path)

        engine = cls(
            confidence_level=payload["confidence_level"],
            min_group_samples=payload["min_group_samples"],
            random_seed=payload["random_seed"],
            curve=NelsonSiegelCurve.from_dict(payload["curve"]),
        )
        engine.feature_extractor = payload["feature_extractor"]
        engine.base_anchor = payload.get("base_anchor")
        engine.base_anchor_indices_ = payload.get("base_anchor_indices", (0, 1, 2, 4, 6, 8, 11))
        engine.model_low = payload["model_low"]
        engine.model_med = payload["model_med"]
        engine.model_high = payload["model_high"]
        engine.disp_low = payload.get("disp_low")
        engine.disp_high = payload.get("disp_high")
        engine.calib_scores_global_ = payload["calib_scores_global"]
        engine.calib_scores_by_tier_ = payload["calib_scores_by_tier"]
        engine.calib_norm_scores_global_ = payload["calib_norm_scores_global"]
        engine.calib_norm_scores_by_tier_ = payload["calib_norm_scores_by_tier"]
        engine.mondrian_quantiles_ = payload["mondrian_quantiles"]
        engine.global_quantile_ = float(payload["global_quantile"])
        engine._configure_inference_boosters()
        engine.is_fitted_ = True
        return engine
