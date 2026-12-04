"""Comprehensive KPI, fairness, safety, Hungarian, and JIT tests."""

from collections import Counter, defaultdict
from dataclasses import replace

import numpy as np

from pulse.baseline import BaselinePolicy
from pulse.config import DEFAULT_CONFIG
from pulse.engine import run_simulation
from pulse.generator import Scenario, generate_scenario
from pulse.metrics import compare, compute_kpis
from pulse.models import SimulationResult
from pulse.pulse_policy import PulsePolicy, solve_assignment
from pulse.travel import road_distance_km


def test_reproducibility_seed_42(
    seed42_scenario: Scenario,
    seed42_results: tuple[SimulationResult, SimulationResult],
):
    """Running seed 42 twice produces identical order logs, replay logs, and KPIs."""
    base_1, pulse_1 = seed42_results
    scenario_2 = generate_scenario(seed=42, cfg=DEFAULT_CONFIG)
    base_2 = run_simulation(scenario_2, BaselinePolicy(DEFAULT_CONFIG), DEFAULT_CONFIG)
    pulse_2 = run_simulation(scenario_2, PulsePolicy(DEFAULT_CONFIG), DEFAULT_CONFIG)

    for first, second in ((base_1, base_2), (pulse_1, pulse_2)):
        assert first.order_logs == second.order_logs
        assert first.rider_steps == second.rider_steps
        assert first.store_steps == second.store_steps
        assert first.event_steps == second.event_steps
        k1 = replace(compute_kpis(first, DEFAULT_CONFIG), decision_ms_per_order=0.0, decision_ms_per_pulse=0.0)
        k2 = replace(compute_kpis(second, DEFAULT_CONFIG), decision_ms_per_order=0.0, decision_ms_per_pulse=0.0)
        assert k1 == k2


def test_fairness_identical_orders_counts_and_events(
    seed42_scenario: Scenario,
    seed42_results: tuple[SimulationResult, SimulationResult],
):
    """Both policies receive identical order IDs, item counts, and event flags."""
    base_res, pulse_res = seed42_results
    assert len(base_res.order_logs) == len(pulse_res.order_logs) == len(seed42_scenario.orders)
    assert [o.id for o in base_res.order_logs] == [o.id for o in pulse_res.order_logs]
    assert [o.items for o in base_res.order_logs] == [o.items for o in pulse_res.order_logs]
    assert base_res.event_steps == pulse_res.event_steps


def test_speed_limit_never_exceeds_25_kmh_including_rain(
    seed42_results: tuple[SimulationResult, SimulationResult],
):
    """No rider step implies speed > 25 km/h across the day, including during rain."""
    dt_hours = DEFAULT_CONFIG.time_step_seconds / 3600.0
    rain_start = DEFAULT_CONFIG.rain_start_hour * 3600.0
    rain_end = DEFAULT_CONFIG.rain_end_hour * 3600.0
    rain_cap = DEFAULT_CONFIG.max_rider_speed_kmh

    for res in seed42_results:
        assert res.max_implied_speed_kmh <= DEFAULT_CONFIG.max_rider_speed_kmh + 1e-6
        by_rider = defaultdict(list)
        for step in res.rider_steps:
            by_rider[step.rider_id].append(step)
        for steps in by_rider.values():
            for prev, curr in zip(steps, steps[1:]):
                dist_km = road_distance_km((prev.x, prev.y), (curr.x, curr.y), DEFAULT_CONFIG)
                implied_kmh = dist_km / dt_hours
                assert implied_kmh <= DEFAULT_CONFIG.max_rider_speed_kmh + 1e-6
                if rain_start <= prev.step_sec < rain_end and curr.status in ("to_store", "delivering", "returning"):
                    assert implied_kmh <= rain_cap + 1e-6


def test_stock_never_negative_and_only_in_stock_stores_assigned(
    seed42_scenario: Scenario,
    seed42_results: tuple[SimulationResult, SimulationResult],
):
    """Chronological stock trace never goes below zero for either policy."""
    start_sec = DEFAULT_CONFIG.sim_start_hour * 3600.0
    restock_sec = DEFAULT_CONFIG.restock_interval_hours * 3600.0
    restock_times = [
        start_sec + k * restock_sec
        for k in range(1, int((DEFAULT_CONFIG.sim_end_hour - DEFAULT_CONFIG.sim_start_hour) / DEFAULT_CONFIG.restock_interval_hours) + 1)
    ]

    for res in seed42_results:
        stock = {sid: dict(inv) for sid, inv in seed42_scenario.initial_stock.items()}
        assigned = sorted(
            [o for o in res.order_logs if o.assigned_at is not None],
            key=lambda o: (o.assigned_at, o.id),
        )
        restock_idx = 0
        for o in assigned:
            while restock_idx < len(restock_times) and restock_times[restock_idx] <= o.assigned_at:
                for sid, inv in stock.items():
                    for sku, init_qty in seed42_scenario.initial_stock[sid].items():
                        inv[sku] = max(inv.get(sku, 0), init_qty)
                restock_idx += 1
            assert o.store_id is not None
            for sku, qty in Counter(o.items).items():
                assert stock[o.store_id][sku] >= qty, f"Stock insufficient for order {o.id}"
                stock[o.store_id][sku] -= qty
                assert stock[o.store_id][sku] >= 0


def test_break_rule_no_new_dispatch_past_3h_without_15m_break(
    seed42_results: tuple[SimulationResult, SimulationResult],
):
    """Riders never start a new order after 3h active without taking a 15-min break."""
    limit_steps = int((DEFAULT_CONFIG.active_hours_before_break * 3600.0) / DEFAULT_CONFIG.time_step_seconds)
    min_break_steps = int((DEFAULT_CONFIG.break_duration_minutes * 60.0) / DEFAULT_CONFIG.time_step_seconds) - 1

    for res in seed42_results:
        by_rider = defaultdict(list)
        for step in res.rider_steps:
            by_rider[step.rider_id].append(step.status)

        breaks_observed = 0
        for statuses in by_rider.values():
            active_streak = 0
            idx = 0
            while idx < len(statuses):
                st = statuses[idx]
                if st == "to_store" and (idx == 0 or statuses[idx - 1] != "to_store"):
                    assert active_streak <= limit_steps
                if st in ("to_store", "waiting", "delivering", "returning"):
                    active_streak += 1
                    idx += 1
                elif st == "break":
                    breaks_observed += 1
                    end = idx
                    while end < len(statuses) and statuses[end] == "break":
                        end += 1
                    if end < len(statuses):
                        assert (end - idx) >= min_break_steps
                    active_streak = 0
                    idx = end
                else:
                    idx += 1
        assert breaks_observed > 0


def test_hungarian_hand_computed_and_non_square():
    """solve_assignment matches hand-computed optimum on square and non-square matrices."""
    sq = np.array([[4.0, 1.0, 3.0], [2.0, 0.0, 5.0], [3.0, 2.0, 2.0]])
    assert set(solve_assignment(sq, infeasible_cost=1e9)) == {(0, 1), (1, 0), (2, 2)}

    rect = np.array([[10.0, 2.0], [3.0, 9.0], [1e9, 1e9]])
    assert set(solve_assignment(rect, infeasible_cost=1e9)) == {(0, 1), (1, 0)}


def test_jit_average_rider_wait_not_higher_in_pulse(
    seed42_results: tuple[SimulationResult, SimulationResult],
):
    """Pulse JIT avg rider wait at store is no larger than Baseline's."""
    base_res, pulse_res = seed42_results
    base_kpis = compute_kpis(base_res, DEFAULT_CONFIG)
    pulse_kpis = compute_kpis(pulse_res, DEFAULT_CONFIG)

    assert pulse_kpis.avg_rider_wait_min <= base_kpis.avg_rider_wait_min, (
        f"JIT failed: pulse={pulse_kpis.avg_rider_wait_min:.3f}m > "
        f"baseline={base_kpis.avg_rider_wait_min:.3f}m"
    )


def test_metrics_and_compare_cover_all_kpis(
    seed42_results: tuple[SimulationResult, SimulationResult],
):
    """All KPI fields and compare() outputs populate from logs with valid bounds."""
    base_res, pulse_res = seed42_results
    base_kpis = compute_kpis(base_res, DEFAULT_CONFIG)
    pulse_kpis = compute_kpis(pulse_res, DEFAULT_CONFIG)

    assert len(base_kpis.hourly_on_time_pct) == int(DEFAULT_CONFIG.sim_end_hour - DEFAULT_CONFIG.sim_start_hour)
    assert 0.0 <= pulse_kpis.rider_utilization_pct <= 100.0
    assert pulse_kpis.cost_per_order_inr > 0.0
    assert pulse_kpis.store_queue_imbalance >= 0.0

    rows = compare(base_kpis, pulse_kpis)
    by_key = {r.key: r for r in rows}
    assert by_key["avg_delivery_min"].better is True
    assert by_key["on_time_pct"].better is True
    assert by_key["total_orders"].better is None
