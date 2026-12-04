# AGENTS.md (pulse-dispatch)

## Honesty Rules (from docs/HACKATHON.md Section 3)
1. Never hardcode any result, KPI, or chart value. Every KPI comes from running the simulation.
2. Every simulation input lives in `pulse/config.py` with a `# ASSUMPTION: reason` comment.
3. Use one seeded numpy Generator (`np.random.default_rng(seed)`) everywhere. Same seed = same results. Never use `time.time()` or global `random` in simulation logic.
4. Synthetic data must be labelled synthetic. Real data must be credited with its source and licence.
5. If Pulse doesn't beat the baseline, fix the logic, never the numbers.
6. UI and slides must say "simulation results", never "real-world results".

## Architecture & Code Rules
- `pulse/` is a pure-Python core with NO UI code and NO Streamlit or FastAPI imports. Use Python `logging` (never `print`) in `pulse/`.
- `api/` (FastAPI) and `app.py` (Streamlit) are thin layers that only call `pulse/`. Use Pydantic models for all API inputs/outputs.
- One responsibility per file, each file under ~300 lines.
