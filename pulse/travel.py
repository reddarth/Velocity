"""Road distance and speed-capped travel time helpers."""

import logging

from pulse.config import DEFAULT_CONFIG, SimConfig

logger = logging.getLogger(__name__)

Point = tuple[float, float]


def manhattan_distance_km(a: Point, b: Point) -> float:
    """Return Manhattan distance in km between two (x, y) coordinates."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def road_distance_km(
    a: Point,
    b: Point,
    cfg: SimConfig = DEFAULT_CONFIG,
) -> float:
    """Return estimated road distance in km using the configured detour factor."""
    return manhattan_distance_km(a, b) * cfg.detour_factor


def effective_speed_kmh(
    speed_factor: float = 1.0,
    cfg: SimConfig = DEFAULT_CONFIG,
) -> float:
    """Return effective rider speed in km/h, never exceeding max_rider_speed_kmh."""
    if speed_factor <= 0:
        raise ValueError(f"speed_factor must be positive, got {speed_factor}")
    raw_speed = cfg.rider_speed_kmh * speed_factor
    capped = min(raw_speed, cfg.max_rider_speed_kmh)
    if raw_speed > cfg.max_rider_speed_kmh:
        logger.debug(
            "Clamped speed %.2f km/h to safety limit %.2f km/h",
            raw_speed,
            cfg.max_rider_speed_kmh,
        )
    return capped


def travel_time(
    a: Point,
    b: Point,
    speed_factor: float = 1.0,
    cfg: SimConfig = DEFAULT_CONFIG,
) -> float:
    """Return travel time in seconds: (Manhattan * detour) / capped_speed."""
    distance_km = road_distance_km(a, b, cfg)
    if distance_km == 0.0:
        return 0.0
    speed_kmh = effective_speed_kmh(speed_factor, cfg)
    return (distance_km / speed_kmh) * 3600.0


def step_towards(
    current: Point,
    target: Point,
    dt_sec: float,
    speed_factor: float = 1.0,
    cfg: SimConfig = DEFAULT_CONFIG,
) -> tuple[Point, bool, float, float]:
    """Advance toward target for up to dt_sec without exceeding max speed.

    Returns (new_pos, arrived, distance_km_covered, time_used_sec).
    """
    if dt_sec <= 0.0:
        return current, current == target, 0.0, 0.0

    remaining_km = road_distance_km(current, target, cfg)
    if remaining_km <= 1e-12:
        return target, True, 0.0, 0.0

    speed_kmh = effective_speed_kmh(speed_factor, cfg)
    speed_km_per_sec = speed_kmh / 3600.0
    max_step_km = speed_km_per_sec * dt_sec

    if max_step_km >= remaining_km:
        time_used = remaining_km / speed_km_per_sec
        return target, True, remaining_km, time_used

    frac = max_step_km / remaining_km
    new_x = current[0] + frac * (target[0] - current[0])
    new_y = current[1] + frac * (target[1] - current[1])
    return (new_x, new_y), False, max_step_km, dt_sec
