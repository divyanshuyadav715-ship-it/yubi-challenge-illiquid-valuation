**Submission Header:** Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration
**Candidate Name:** Divyanshu Yadav
**Institution & Roll Identifier:** VIT BHOPAL UNIVERSITY | 23BAI10116
**GitHub Repository Link:** https://github.com/divyanshuyadav715-ship-it/yubi-challenge-illiquid-valuation
**Target Commit Hash:** Submit `git rev-parse HEAD` (see frozen GitHub `main` SHA)

## 1. Problem Definition

Illiquid fixed-income bonds trade sporadically (days to months stale), show severe heteroscedastic dispersion, and lack continuous market quotes. Direct ML price prediction breaks bond physics (pull-to-par, convexity, yield-price inversion). We build a deterministic, high-throughput valuation engine outputting point prices with mathematically valid, liquidity-aware confidence intervals.

## 2. Solution Approach with Usecase

**User Flow:**
1. A desk analyst or client submits a `BondInstrument` (terms, rating, staleness, tier, comparable spread) to `/v1/valuate`, `/v1/valuate/batch`, or the UI.
2. The engine evaluates risk-free yield via Nelson-Siegel, predicts spread quantiles, and applies Mondrian conformal calibration to produce `[spread_lower, predicted_spread, spread_upper]`.
3. Inverted DCF pricing maps `[ytm_upper, ytm_point, ytm_lower]` to `[price_lower, clean_price, price_upper]`, returning Duration, DV01, and a confidence flag.

**Trade-Off:** Predicting **spreads (bps)** over an analytical Nelson-Siegel + DCF backbone guarantees pull-to-par and lets benchmark rate shocks propagate analytically without retraining.

## 3. User Interface Design

A dark-themed 3-tab Streamlit + Plotly dashboard (`src/ui/dashboard.py`) provides:
- **Interactive Bond Pricer:** Sliders for bond terms, rating (`AAA–C`), staleness, confidence level, and curve shocks, plotting yield-price convexity with calibrated bands.
- **Calibration Diagnostics:** Reliability curve (`50%/80%/90%/95%`) and interval-width boxplots per tier from `artifacts/benchmark_report.json`.
- **Stress & Benchmarks:** Baseline vs. stress comparison charts and latency/throughput KPIs.

## 4. System Architecture & Technical Approach

- **Domain Math (`src/domain/pricing.py`):** Vectorized Nelson-Siegel curve and exact fractional-stub DCF (`clean = dirty - accrued_interest`) with closed-form Duration and DV01.
- **ML & Mondrian CQR (`src/models/cqr_engine.py`):** Disjoint split (`65%/20%/15%`). Training fits a `Ridge(positive=True)` credit prior, monotone `XGBoost` `reg:quantileerror` models (`+1` rating/staleness, `-1` log size), and 2-fold OOF monotone dispersion heads. Calibration scores $E_i = \max(\tilde{q}_{\text{low}} - y_i, y_i - \tilde{q}_{\text{high}})$ yield per-tier quantiles $Q_{1-\alpha}^{(g)}$ (`min_samples=30`, global fallback).
- **Serving (`src/serving/`):** Async `FastAPI` with `InMemoryTTLCache` (automatic fallback when `REDIS_URL` is unset/unreachable) keyed by SHA-256 of terms (re-binding `instrument_id`), `DynamicMicroBatcher` (`8 ms`, `max_batch=64`), and single-thread `inplace_predict` without DataFrames.

## 5. Invariants, Concurrency & Edge Conditions

Automated tests (`tests/test_invariants.py`, `66` checks) verify:
- **Numerical:** Across `1,000` random/OOD bonds, strict `0 < price_lower <= clean_price <= price_upper`, `spread_lower <= predicted_spread <= spread_upper`, zero `NaN/Inf`, and par pricing (`<1e-6`).
- **Economic Monotonicity:** Downgrades (`AAA->BBB->B->CCC`) strictly raise spreads and cut prices (`0/60` violations); higher staleness (`180d vs 1d`) and worse tiers (`HIGH->LOW->DISTRESSED`) never shrink intervals.
- **Adversarial & Concurrency:** Extreme bounds (`0.01y`/`50y`, `0%`/`20%` coupons, `1000d` stale, `$1M–$10B`) and `100` concurrent async requests verify 1-to-1 `instrument_id` fidelity and HTTP `422` rejection on invalid/NaN inputs.

## 6. Empirical Benchmarks & Performance Metrics

**Environment:** Python `3.12.10`, Windows 11 (`8` CPUs), seed `42`, `12,000` baseline (`7,800/2,400/1,800`) and `2,000` stress bonds (`+50 bps` curve, `2x` vol, `1.75x` staleness, `1.25x` noise). End-to-end `run_pipeline.py` completed in **`37.70 s`** (train `13.48 s`, `66` pytest `20.04 s`).
- **Test (`n=1,800`, 90% nominal):** Spread MAE `44.74 bps` (RMSE `92.15`), Price MAE `$1.54`, Coverage `91.06%`, Mean Width `196.42 bps`, Winkler `260.93 bps`, **ECE `0.0094`** (`50%->48.3%`, `80%->80.6%`, `90%->91.1%`, `95%->95.5%`).
- **Tiers:** `HIGH` `90.32%` / `24.20 bps`; `MEDIUM` `90.15%` / `77.84 bps`; `LOW` `93.10%` / `218.29 bps`; `DISTRESSED` `90.61%` / `708.08 bps`.
- **Stress (`n=2,000`):** Coverage `84.45%`, Spread MAE `71.03 bps`, Price MAE `$2.18`.
- **Throughput:** Single `p50/p95/p99` = `9.37 / 13.96 / 16.66 ms`; `5,000`-bond batch = **`28,375.1 bonds/s`**. 30s Locust (`100` users, 1 Uvicorn worker): **`108.17 req/s`** (`3,213` requests, `19,053` valuations, `0.00%` failures, avg batch `20.28`, HTTP `p50/p95 = 610/2200 ms`). Linux `docker run` (`Python 3.11.18`, `xgboost-cpu`) passed end-to-end in **`52.53 s`** (`exit 0`, `66/66` tests, `90.89%` coverage, `ECE 0.0081`, `29,398.1 bonds/s`).

## 7. Trade-Off Analysis & Scalability Limits

`Ridge` + 5 XGBoost models trade `13.5 s` training for strict monotonicity and `0.18 s` per `5,000`-bond batch. Single-process GIL and `10,000`-key local cache cap one Uvicorn worker at `~635 bonds/s` under `100` concurrent users. At `10x` scale (`>1,000 req/s`), multi-worker Uvicorn pods behind Envoy, shared Redis Cluster, and Treelite/ONNX C++ runtime remove GIL bottlenecks.

## 8. AI Assistance Audit Log (Mandatory)

- **Tools Used:** Antigravity IDE assistant (Gemini).
- **Bugs Diagnosed & Fixed:**
  1. *Quantile Width Inversion:* Independent `XGBoost` `reg:quantileerror` bounds with `+1` staleness constraints failed width monotonicity (`12/100` staleness, `17/100` tier) because differences of step trees are non-monotone, while `HIGH`-tier downgrades hit flat leaf plateaus. Solved via 2-fold OOF monotone dispersion heads + `Ridge(positive=True)` credit prior (`0/100` violations; Winkler `283.1 -> 260.9 bps`).
  2. *NaN 422 Crash:* FastAPI's default handler threw HTTP 500 `ValueError` serializing `input: nan`; fixed via custom `RequestValidationError` float sanitizer.
