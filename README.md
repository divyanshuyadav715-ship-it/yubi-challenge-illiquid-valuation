# Illiquid Asset Valuation & Uncertainty Calibration

**Yubi Engineering Campus Challenge — Problem 2**

A production-grade **Hybrid Quantitative + Mondrian Conformal ML Engine** for valuing non-actively traded fixed-income instruments with mathematically guaranteed finite-sample uncertainty intervals.

## Problem Definition

Illiquid corporate and distressed bonds trade infrequently (days to months stale), exhibit severe heteroscedastic price dispersion, and violate fixed-income physics (e.g., pull-to-par, inverse yield-price convexity) if raw prices are predicted directly via black-box ML.

This system decomposes valuation into:
1. **Analytical Fixed-Income Backbone (`src/domain/`)**: Parametric Nelson-Siegel risk-free yield curve + exact vectorized Discounted Cash Flow (DCF) pricing with fractional stub-period accrued interest, Modified Duration, and DV01.
2. **Monotone Residual-Boosted CQR Core (`src/models/`)**: Strictly non-negative linear credit prior + monotone `XGBoost` quantile regressors (`reg:quantileerror`) + 2-fold out-of-fold monotone asymmetric dispersion heads, calibrated via **Mondrian Split Conformal Prediction** grouped by liquidity tier (`HIGH`, `MEDIUM`, `LOW`, `DISTRESSED`).
3. **High-Throughput Inference & Dashboard (`src/serving/`, `src/ui/`)**: Async `FastAPI` service with dynamic micro-batching (`8 ms` / `64` items), `Redis` caching with automatic `InMemoryTTLCache` fallback, `Locust` load suite, and a 3-tab dark-themed `Streamlit` + `Plotly` diagnostic UI.

## Architecture

```mermaid
flowchart LR
    A["BondInstrument JSON (Pydantic v2, allow_inf_nan=False)"] --> B["Cache Lookup (SHA-256 -> Redis / InMemoryTTLCache)"]
    B -->|Cache Hit| Z["ValuationResult (ID Re-bound)"]
    B -->|Cache Miss| C["Async Dynamic Micro-Batcher (8ms window, max 64)"]
    C --> D["BondFeatureExtractor (Zero-DataFrame Fast Path)"]
    D --> E["Linear Credit Prior + Monotone XGBoost CQR + Dispersion Heads"]
    E --> F["Mondrian Split Conformal Margin Q_{1-alpha}(tier)"]
    F --> G["Nelson-Siegel Curve + Inverted Yield->DCF Price Interval + DV01"]
    G --> Z
```

## One-Command Execution

Run the entire deterministic pipeline (market & stress data generation, model training, Mondrian conformal calibration, all 66 unit/API/invariant tests, and latency/throughput benchmarks -> `artifacts/benchmark_report.json`) in **< 60 seconds**:

### Local (`make run` / Python)
```bash
pip install -r requirements.txt
make run
# Or directly:
python -m src.evaluation.run_pipeline
```

### Docker (Standalone, Zero External Dependencies)
```bash
docker build -t yubi-valuation .
docker run --rm yubi-valuation
```

## API, Load Testing & Streamlit UI

### Localhost Service URLs
- **Interactive Streamlit Dashboard:** http://localhost:8501
- **FastAPI Inference Base URL:** http://localhost:8000
- **Interactive Swagger / OpenAPI Docs:** http://localhost:8000/docs
- **Health & Telemetry Endpoints:** http://localhost:8000/health | http://localhost:8000/v1/metrics

### Launch Commands (Local or Docker)
```bash
# 1. Start FastAPI Inference Server -> http://localhost:8000 (Swagger: http://localhost:8000/docs)
make serve
# Or directly: python -m uvicorn src.serving.app:app --host 0.0.0.0 --port 8000
# Or via Docker: docker run --rm -p 8000:8000 yubi-valuation python -m uvicorn src.serving.app:app --host 0.0.0.0 --port 8000

# 2. Launch Interactive Streamlit Dashboard -> http://localhost:8501
make ui
# Or directly: python -m streamlit run src/ui/dashboard.py --server.port 8501
# Or via Docker: docker run --rm -p 8501:8501 yubi-valuation python -m streamlit run src/ui/dashboard.py --server.port 8501 --server.address 0.0.0.0

# 3. Run 30s Locust Load Test (100 concurrent users against http://127.0.0.1:8000)
make loadtest

# 4. Run Automated Pytest Suite (66 unit, API, invariant & concurrency tests)
make test
```

### API Endpoints
- `GET /health` — Readiness, model status, active cache backend (`redis` or `in_memory`)
- `GET /v1/metrics` — Live request count, cache hit rate, avg micro-batch size, p50/p95/p99 latency, Mondrian quantiles
- `POST /v1/valuate` — Single `BondInstrument` valuation via dynamic micro-batcher
- `POST /v1/valuate/batch` — Vectorized batch valuation (up to 5,000 instruments)

## Repository Layout

```text
yubi-challenge-illiquid-valuation/
├── Dockerfile                  # Reproducible python:3.11-slim container
├── Makefile                    # install, train, test, benchmark, serve, ui, loadtest, run
├── pyproject.toml              # Project metadata & pytest configuration
├── requirements.txt            # Strictly pinned dependencies (==)
├── SUBMISSION.md               # Concise engineering write-up (<= 800 words)
├── scripts/
│   └── locustfile.py           # Concurrent HTTP load test
├── src/
│   ├── config.py               # Pydantic Settings (seed=42, optional REDIS_URL)
│   ├── domain/                 # Bond schemas, Nelson-Siegel curve, DCF/Duration/DV01
│   ├── data/                   # Dynamic market & +50bps stress regime simulator
│   ├── models/                 # Feature pipeline, CQR + Mondrian calibration, train CLI
│   ├── serving/                # FastAPI app, dynamic micro-batcher, Redis/in-memory cache
│   ├── evaluation/             # Coverage/ECE/Winkler metrics & run_pipeline.py
│   └── ui/                     # 3-tab dark-themed Streamlit + Plotly dashboard
└── tests/
    ├── test_bond_math.py       # Par bond, pull-to-par, duration/DV01, yield-price inversion
    ├── test_calibration.py     # Zero leakage, Mondrian fallback, coverage & save/load parity
    ├── test_api.py             # /health, /v1/valuate, /v1/valuate/batch, 422 NaN, 50 async
    └── test_invariants.py      # 1,000 OOD bonds, credit/staleness monotonicity, stress, 100 async
```
