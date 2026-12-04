"""Tests for PulsePolicy Hungarian matching, JIT commit, and fairness."""

import numpy as np

from pulse.baseline import BaselinePolicy
from pulse.config import DEFAULT_CONFIG
from pulse.engine import DecisionState, RiderView, StoreView, run_simulation
from pulse.generator import Order, generate_scenario
from pulse.pulse_policy import PulsePolicy, solve_assignment


def test_hungarian_non_square_optimal_matching():
    """solve_assignment finds the known optimal matching on a non-square matrix."""
    # 3 orders x 2 riders; order 2 has infeasible cost for both riders.
    cost = np.array(
        [
            [10.0, 2.0],
            [3.0, 9.0],
            [1e9, 1e9],
        ],
        dtype=float,
    )
    matches = solve_assignment(cost, infeasible_cost=1e9)
    assert set(matches) == {(0, 1), (1, 0)}


def test_pulse_jit_holds_rider_when_travel_shorter_than_pick():
    """JIT assigns store immediately with rider_id=None when rider is already at store."""
    policy = PulsePolicy(DEFAULT_CONFIG)
    state = DecisionState(
        now_sec=36000.0,
        speed_factor=1.0,
        stores=(
            StoreView(
                store_id=0,
                x_km=2.0,
                y_km=2.5,
                pickers=2,
                stock={0: 10},
                queue_length=0,
                picker_free_at_sec=(36000.0, 36000.0),
                queued_pick_durations_sec=(),
            ),
        ),
        riders=(
            RiderView(rider_id=0, home_store_id=0, x_km=2.0, y_km=2.5, status="idle"),
        ),
        waiting_orders=(
            Order(order_id=1, created_at_sec=36000.0, customer_x_km=2.5, customer_y_km=2.5, items=(0,)),
        ),
    )
    actions = policy.decide(state)
    assert len(actions) == 1
    assert actions[0].store_id == 0
    # travel=0s < pick_time(75s) - 30s(=45s) -> rider held idle until JIT window
    assert actions[0].rider_id is None


def test_both_policies_receive_identical_order_ids_on_seed_42():
    """Baseline and Pulse receive the exact same order stream and IDs on seed 42."""
    scenario = generate_scenario(seed=42)
    base_res = run_simulation(scenario, BaselinePolicy(DEFAULT_CONFIG), DEFAULT_CONFIG)
    pulse_res = run_simulation(scenario, PulsePolicy(DEFAULT_CONFIG), DEFAULT_CONFIG)

    assert [o.id for o in base_res.order_logs] == [o.id for o in pulse_res.order_logs]
    assert pulse_res.max_implied_speed_kmh <= DEFAULT_CONFIG.max_rider_speed_kmh + 1e-6
    assert pulse_res.decision_time_sec > 0.0
