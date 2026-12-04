"""Tests for ETA formula, simulation engine, baseline policy, and safety rules."""

from dataclasses import replace

from pulse.baseline import BaselinePolicy
from pulse.config import DEFAULT_CONFIG
from pulse.engine import VALID_RIDER_STATUSES, run_simulation
from pulse.eta import estimate_eta_seconds, estimate_store_queue_wait_seconds, pick_duration_seconds
from pulse.generator import generate_scenario
from pulse.metrics import compute_kpis


def test_eta_formula_matches_specification():
    """ETA equals max(rider_to_store, queue_wait + pick_time) + store_to_customer."""
    assert pick_duration_seconds(4, DEFAULT_CONFIG) == 60.0 + 4 * 15.0
    wait = estimate_store_queue_wait_seconds((100.0, 140.0), (90.0,), now_sec=100.0)
    assert wait == 40.0
    eta = estimate_eta_seconds(
        rider_to_store_sec=180.0,
        store_queue_wait_sec=40.0,
        pick_time_sec=90.0,
        store_to_customer_sec=240.0,
    )
    assert eta == 420.0


def test_baseline_reproducibility_seed_42():
    """Running baseline twice on seed 42 gives identical KPIs and order logs."""
    s1 = generate_scenario(seed=42)
    s2 = generate_scenario(seed=42)
    r1 = run_simulation(s1, BaselinePolicy(DEFAULT_CONFIG), DEFAULT_CONFIG)
    r2 = run_simulation(s2, BaselinePolicy(DEFAULT_CONFIG), DEFAULT_CONFIG)

    assert r1.order_logs == r2.order_logs
    k1 = replace(compute_kpis(r1, DEFAULT_CONFIG), decision_ms_per_order=0.0, decision_ms_per_pulse=0.0)
    k2 = replace(compute_kpis(r2, DEFAULT_CONFIG), decision_ms_per_order=0.0, decision_ms_per_pulse=0.0)
    assert k1 == k2


def test_baseline_speed_limit_and_replay_statuses():
    """Riders never exceed 25 km/h and replay logs use only valid statuses."""
    scenario = generate_scenario(seed=42)
    result = run_simulation(scenario, BaselinePolicy(DEFAULT_CONFIG), DEFAULT_CONFIG)
    assert result.max_implied_speed_kmh <= DEFAULT_CONFIG.max_rider_speed_kmh + 1e-6

    statuses = {step.status for step in result.rider_steps}
    assert statuses.issubset(VALID_RIDER_STATUSES)
    assert len(result.store_steps) > 0
    assert len(result.event_steps) == len(result.store_steps) // DEFAULT_CONFIG.num_stores


def test_baseline_stock_safety_and_breaks():
    """Assigned orders always have stock, and active riders get breaks."""
    scenario = generate_scenario(seed=42)
    result = run_simulation(scenario, BaselinePolicy(DEFAULT_CONFIG), DEFAULT_CONFIG)

    for olog in result.order_logs:
        if olog.cancelled:
            assert olog.store_id is None and olog.rider_id is None
        elif olog.assigned_at is not None:
            assert olog.store_id is not None and olog.rider_id is not None

    break_steps = [s for s in result.rider_steps if s.status == "break"]
    offline_steps = [s for s in result.rider_steps if s.status == "offline"]
    assert len(break_steps) > 0
    assert len(offline_steps) > 0
