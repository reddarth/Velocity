# Pulse Dispatch

*Don't dispatch the next order. Dispatch the next minute.*

Joint dark-store selection and rider dispatch simulator for quick commerce, comparing a fair nearest-store + first-free-rider baseline against Pulse Dispatch's 30-second batched Hungarian optimization.

## Architecture

- `pulse/` — Pure-Python simulation core (no Streamlit/FastAPI imports, uses Python `logging`).
  - `pulse/config.py` — Simulation parameters and `# ASSUMPTION:` reasons.
  - `pulse/data_source.py` — Stores, Zipf SKUs, and hourly demand curve (swappable with real data).
  - `pulse/travel.py` — Manhattan × detour travel time capped at max speed.
  - `pulse/generator.py` — Single-seed stock, riders, Poisson orders, and disruption events.
  - `pulse/eta.py` — Delivery ETA breakdown formula and 2-picker queue wait estimator.
  - `pulse/baseline.py` — Policy A: nearest store with all items + nearest idle rider.
  - `pulse/pulse_policy.py` — Policy B: joint store + Hungarian rider matching with JIT commitment.
  - `pulse/models.py` — Shared simulation & replay data structures and `Policy` protocol.
  - `pulse/rider_sim.py` — Per-step store picker queue and rider state-machine progression.
  - `pulse/engine.py` — Shared 30-second step simulation engine + per-step replay logging.
  - `pulse/metrics.py` — KPI calculation, sanity checks, and CSV output writer.
- `api/` — Thin FastAPI layer with Pydantic I/O models calling `pulse/`.
- `pulse/ui/` — Pure-Python + Plotly design tokens, charts, and live map builders (no Streamlit imports).
- `app.py` — Thin Streamlit dashboard (`Results`, `Live Operations`, `Scenario Lab`, `Assumptions`, plus `?demo=1`).
- `run_experiment.py` — CLI runner producing KPI tables and CSV logs in `outputs/`.

## Windows Setup

```powershell
cd pulse-dispatch
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run Tests & Experiments

```powershell
.venv\Scripts\activate
pytest
python run_experiment.py --seed 42 --policy both
python run_experiment.py --seeds 1-10
streamlit run app.py
```
