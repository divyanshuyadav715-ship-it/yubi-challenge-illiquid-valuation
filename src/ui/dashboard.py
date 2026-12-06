"""Dark-themed Streamlit interactive valuation & conformal calibration dashboard."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Dict

# Ensure project root is importable when launched via Streamlit Cloud (src/ui/dashboard.py)
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from src.config import settings
from src.domain.pricing import (
    MAX_VALID_YTM,
    MIN_VALID_YTM,
    dcf_bond_price,
)
from src.domain.schemas import BondInstrument, LIQUIDITY_TIERS, SECTORS
from src.evaluation.run_pipeline import run_pipeline
from src.models.cqr_engine import IlliquidValuationEngine

RATING_LABELS = {
    1: "AAA", 2: "AA+", 3: "AA", 4: "AA-", 5: "A+", 6: "A", 7: "A-",
    8: "BBB+", 9: "BBB", 10: "BBB-", 11: "BB+", 12: "BB", 13: "BB-",
    14: "B+", 15: "B", 16: "B-", 17: "CCC+", 18: "CCC", 19: "CCC-",
    20: "CC", 21: "C",
}

st.set_page_config(
    page_title="Yubi | Illiquid Bond Valuation & Conformal Uncertainty",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background-color: #0b0f19; color: #e5e7eb; }
    [data-testid="stMetric"] {
        background-color: #131a2a;
        border: 1px solid #243047;
        border-radius: 10px;
        padding: 14px 16px;
    }
    [data-testid="stMetricLabel"] { color: #9ca3af; font-size: 0.82rem; }
    [data-testid="stMetricValue"] { color: #f9fafb; font-weight: 700; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_engine() -> IlliquidValuationEngine:
    if not settings.model_path.exists():
        run_pipeline(run_tests=False)
    return IlliquidValuationEngine.load(settings.model_path)


def load_benchmark_report() -> Dict[str, object]:
    if not settings.benchmark_report_path.exists():
        return run_pipeline(run_tests=False)
    return json.loads(settings.benchmark_report_path.read_text(encoding="utf-8"))


st.title("Illiquid Fixed-Income Valuation & Conformal Calibration Engine")
st.caption(
    "Hybrid Nelson-Siegel + Exact DCF + Monotone Residual-Boosted XGBoost CQR + Mondrian Finite-Sample Calibration"
)

engine = load_engine()
tab1, tab2, tab3 = st.tabs(
    [
        "Interactive Bond Pricer",
        "Calibration & Uncertainty Diagnostics",
        "Stress & Benchmark Summary",
    ]
)

with tab1:
    col_inputs, col_outputs = st.columns([1.05, 1.45], gap="large")
    with col_inputs:
        st.subheader("Instrument & Market Parameters")
        c1, c2 = st.columns(2)
        with c1:
            face_value = st.number_input("Face Value ($)", min_value=10.0, max_value=100000.0, value=100.0, step=10.0)
            coupon_pct = st.slider("Coupon Rate (%)", min_value=0.0, max_value=20.0, value=6.25, step=0.25)
            coupon_freq = st.selectbox("Coupon Frequency", options=[1, 2, 4], index=1)
            years_to_maturity = st.slider("Years to Maturity", min_value=0.25, max_value=30.0, value=5.5, step=0.25)
            rating_notch = st.slider(
                "Credit Rating Notch (1=AAA .. 21=C)", min_value=1, max_value=21, value=11, step=1
            )
            st.caption(f"Selected Rating: **{RATING_LABELS[rating_notch]}** (Notch {rating_notch})")
            sector = st.selectbox("Sector", options=list(SECTORS), index=2)

        with c2:
            liquidity_tier = st.selectbox("Liquidity Tier", options=list(LIQUIDITY_TIERS), index=2)
            issue_size_mm = st.slider("Issue Size ($MM)", min_value=5.0, max_value=3000.0, value=150.0, step=10.0)
            days_stale = st.slider("Days Since Last Trade", min_value=0, max_value=365, value=45, step=1)
            bid_ask_bps = st.slider("Bid-Ask Proxy (bps)", min_value=1.0, max_value=500.0, value=55.0, step=2.0)
            comp_spread_bps = st.slider("Comparable Liquid Spread (bps)", min_value=0.0, max_value=1500.0, value=240.0, step=5.0)
            comp_distance = st.slider("Comparable Distance", min_value=0.02, max_value=5.0, value=0.85, step=0.05)
            vol_regime = st.slider("Market Volatility Regime", min_value=0.5, max_value=3.5, value=1.15, step=0.05)

        conf_level = st.select_slider(
            "Conformal Confidence Level", options=[0.50, 0.80, 0.90, 0.95], value=0.90
        )
        curve_shock_bps = st.slider(
            "Benchmark Curve Parallel Shock (bps)", min_value=-100, max_value=250, value=0, step=10
        )

    bond = BondInstrument(
        instrument_id="UI_INTERACTIVE_001",
        face_value=float(face_value),
        coupon_rate=float(coupon_pct / 100.0),
        coupon_freq=coupon_freq,  # type: ignore[arg-type]
        years_to_maturity=float(years_to_maturity),
        credit_rating_notch=int(rating_notch),
        sector=sector,  # type: ignore[arg-type]
        issue_size_mm=float(issue_size_mm),
        days_since_last_trade=int(days_stale),
        bid_ask_proxy_bps=float(bid_ask_bps),
        liquidity_tier=liquidity_tier,  # type: ignore[arg-type]
        comparable_liquid_spread_bps=float(comp_spread_bps),
        comparable_distance=float(comp_distance),
        market_volatility_regime=float(vol_regime),
    )
    shocked_curve = engine.curve.shifted(parallel_shift_bps=float(curve_shock_bps))
    res = engine.predict_one(bond, confidence_level=float(conf_level), curve_override=shocked_curve)

    with col_outputs:
        st.subheader("Valuations & Conformal Risk Intervals")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Clean Price", f"${res.clean_price:,.3f}")
        m2.metric(f"{int(conf_level*100)}% Price Band", f"${res.price_lower:,.2f} – ${res.price_upper:,.2f}")
        m3.metric("Predicted Spread", f"{res.predicted_spread_bps:.1f} bps")
        m4.metric("Spread Width", f"{res.uncertainty_width_bps:.1f} bps")

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("YTM Point", f"{res.ytm_point * 100:.2f}%")
        k2.metric("YTM Interval", f"{res.ytm_lower * 100:.2f}% – {res.ytm_upper * 100:.2f}%")
        k3.metric("Modified Duration", f"{res.modified_duration:.3f} yrs")
        k4.metric("DV01", f"${res.dv01:.4f} / bp")

        st.info(
            f"Risk Classification: **{res.confidence_flag}** | Tier: **{res.liquidity_tier}** | "
            f"Spread Band: **[{res.spread_lower_bps:.1f}, {res.spread_upper_bps:.1f}] bps**"
        )

        # Yield-to-Price Convexity Curve with Calibrated Uncertainty Band
        y_grid = np.linspace(
            max(MIN_VALID_YTM, res.ytm_lower - 0.025),
            min(MAX_VALID_YTM, res.ytm_upper + 0.025),
            80,
        )
        p_grid = [
            dcf_bond_price(bond.face_value, bond.coupon_rate, bond.coupon_freq, bond.years_to_maturity, float(y))
            for y in y_grid
        ]
        fig_yp = go.Figure()
        fig_yp.add_trace(
            go.Scatter(
                x=y_grid * 100.0,
                y=p_grid,
                mode="lines",
                name="Exact DCF Price-Yield Curve",
                line=dict(color="#38bdf8", width=3),
            )
        )
        fig_yp.add_vrect(
            x0=res.ytm_lower * 100.0,
            x1=res.ytm_upper * 100.0,
            fillcolor="rgba(56, 189, 248, 0.16)",
            line_width=1,
            line_color="#38bdf8",
            annotation_text=f"{int(conf_level*100)}% Conformal YTM Band",
            annotation_position="top left",
        )
        fig_yp.add_trace(
            go.Scatter(
                x=[res.ytm_upper * 100.0, res.ytm_point * 100.0, res.ytm_lower * 100.0],
                y=[res.price_lower, res.clean_price, res.price_upper],
                mode="markers+text",
                text=["Lower Price (High YTM)", "Point Estimate", "Upper Price (Low YTM)"],
                textposition=["bottom left", "top right", "top right"],
                marker=dict(size=[10, 13, 10], color=["#f87171", "#facc15", "#34d399"]),
                name="Calibrated Bounds",
            )
        )
        fig_yp.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0b0f19",
            plot_bgcolor="#131a2a",
            title="Inverse Yield-to-Price Convexity & Conformal Interval Mapping",
            xaxis_title="Yield to Maturity (%)",
            yaxis_title="Clean Price ($)",
            height=410,
            margin=dict(l=40, r=20, t=45, b=40),
        )
        st.plotly_chart(fig_yp, width="stretch")

with tab2:
    report = load_benchmark_report()
    cal_summary = report["calibration_summary"]
    cal_curve = cal_summary["calibration_curve"]
    width_dist = report["width_distributions_by_tier"]

    c_left, c_right = st.columns(2, gap="large")
    with c_left:
        st.subheader("Conformal Reliability Curve")
        st.metric("Expected Calibration Error (ECE)", f"{cal_summary['expected_calibration_error']:.4f}")
        nom = [pt["nominal_coverage"] * 100.0 for pt in cal_curve]
        emp = [pt["empirical_coverage"] * 100.0 for pt in cal_curve]

        fig_cal = go.Figure()
        fig_cal.add_trace(
            go.Scatter(
                x=[45, 100],
                y=[45, 100],
                mode="lines",
                name="Perfect Calibration (y = x)",
                line=dict(color="#64748b", dash="dash"),
            )
        )
        fig_cal.add_trace(
            go.Scatter(
                x=nom,
                y=emp,
                mode="lines+markers",
                name="Mondrian CQR Empirical Coverage",
                line=dict(color="#22d3ee", width=3),
                marker=dict(size=10, color="#22d3ee"),
            )
        )
        fig_cal.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0b0f19",
            plot_bgcolor="#131a2a",
            xaxis_title="Nominal Confidence Level (%)",
            yaxis_title="Held-Out Empirical Coverage (%)",
            height=420,
        )
        st.plotly_chart(fig_cal, width="stretch")

    with c_right:
        st.subheader("Uncertainty Width Distribution by Liquidity Tier")
        fig_box = go.Figure()
        tier_colors = {
            "HIGH": "#34d399",
            "MEDIUM": "#38bdf8",
            "LOW": "#fbbf24",
            "DISTRESSED": "#f87171",
        }
        for tier in LIQUIDITY_TIERS:
            if tier in width_dist:
                fig_box.add_trace(
                    go.Box(
                        y=width_dist[tier]["sample_widths_bps"],
                        name=tier,
                        marker_color=tier_colors[tier],
                        boxmean=True,
                    )
                )
        fig_box.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0b0f19",
            plot_bgcolor="#131a2a",
            yaxis_title="90% Interval Width (bps)",
            xaxis_title="Liquidity Tier",
            height=465,
        )
        st.plotly_chart(fig_box, width="stretch")

with tab3:
    report = load_benchmark_report()
    test_m = report["test_metrics"]
    stress_m = report["stress_metrics"]
    perf_m = report["performance_benchmark"]

    st.subheader("Throughput & Latency Benchmarks")
    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Single p50 Latency", f"{perf_m['single_latency_p50_ms']:.2f} ms")
    p2.metric("Single p95 / p99", f"{perf_m['single_latency_p95_ms']:.2f} / {perf_m['single_latency_p99_ms']:.2f} ms")
    p3.metric("Vectorized Throughput", f"{perf_m['vectorized_arrays_bonds_per_sec']:,.0f} bonds/s")
    p4.metric("Validated Batch Speed", f"{perf_m['validated_batch_bonds_per_sec']:,.0f} bonds/s")

    st.subheader("Normal Regime vs. Out-of-Sample Stress Regime (+50 bps Curve + 2x Vol)")
    s1, s2 = st.columns(2, gap="large")
    with s1:
        comp_fig = go.Figure(
            data=[
                go.Bar(
                    name="Baseline Held-Out Test",
                    x=["Empirical Coverage (%)", "Spread MAE (bps)", "Mean Width (bps)"],
                    y=[
                        test_m["empirical_coverage"] * 100.0,
                        test_m["spread_mae_bps"],
                        test_m["mean_interval_width_bps"],
                    ],
                    marker_color="#38bdf8",
                ),
                go.Bar(
                    name="Out-of-Sample Stress Regime",
                    x=["Empirical Coverage (%)", "Spread MAE (bps)", "Mean Width (bps)"],
                    y=[
                        stress_m["empirical_coverage"] * 100.0,
                        stress_m["spread_mae_bps"],
                        stress_m["mean_interval_width_bps"],
                    ],
                    marker_color="#f87171",
                ),
            ]
        )
        comp_fig.update_layout(
            barmode="group",
            template="plotly_dark",
            paper_bgcolor="#0b0f19",
            plot_bgcolor="#131a2a",
            height=380,
        )
        st.plotly_chart(comp_fig, width="stretch")

    with s2:
        st.markdown("**Held-Out Tier Calibration Summary (90% Nominal)**")
        tier_rows = []
        for tier, stats in test_m["by_liquidity_tier"].items():
            tier_rows.append(
                {
                    "Tier": tier,
                    "Count": stats["count"],
                    "Coverage": f"{stats['empirical_coverage']*100:.2f}%",
                    "Mean Width (bps)": f"{stats['mean_width_bps']:.1f}",
                    "Spread MAE (bps)": f"{stats['spread_mae_bps']:.1f}",
                    "Winkler Score": f"{stats['winkler_score_bps']:.1f}",
                }
            )
        st.dataframe(tier_rows, width="stretch", hide_index=True)

        if st.button("Re-Run End-to-End Pipeline & Refresh Benchmarks"):
            with st.spinner("Running full pipeline..."):
                run_pipeline(run_tests=False)
            st.cache_resource.clear()
            st.rerun()
