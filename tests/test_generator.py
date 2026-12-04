"""Tests for seeded data generation and speed-capped travel times."""

from pulse.config import DEFAULT_CONFIG
from pulse.generator import generate_scenario
from pulse.travel import road_distance_km, travel_time


def test_same_seed_gives_identical_orders_and_events():
    """Running generate_scenario twice with the same seed yields identical output."""
    s1 = generate_scenario(seed=42)
    s2 = generate_scenario(seed=42)

    assert s1.orders == s2.orders
    assert s1.initial_stock == s2.initial_stock
    assert s1.events == s2.events
    assert s1.riders == s2.riders


def test_different_seeds_produce_different_orders():
    """Different seeds produce distinct order streams."""
    s1 = generate_scenario(seed=42)
    s2 = generate_scenario(seed=99)

    assert s1.orders != s2.orders


def test_order_count_roughly_matches_target():
    """Generated order count (with surge) stays close to target_orders_per_day."""
    scenario = generate_scenario(seed=42)
    target = DEFAULT_CONFIG.target_orders_per_day
    # Base curve targets 2,500 orders; 1.8x surge on 19-20h adds ~8% (~2,700).
    assert 0.85 * target <= len(scenario.orders) <= 1.25 * target


def test_travel_time_never_implies_speed_above_max():
    """Implied speed from travel_time never exceeds max_rider_speed_kmh."""
    a = (1.0, 1.5)
    b = (6.5, 7.0)
    dist_km = road_distance_km(a, b, DEFAULT_CONFIG)

    for factor in (0.5, 0.65, 1.0, 1.25, 2.0, 5.0):
        duration_sec = travel_time(a, b, speed_factor=factor, cfg=DEFAULT_CONFIG)
        assert duration_sec > 0
        implied_speed_kmh = dist_km / (duration_sec / 3600.0)
        assert implied_speed_kmh <= DEFAULT_CONFIG.max_rider_speed_kmh + 1e-9
