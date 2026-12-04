"""Per-step store picker and rider state-machine progression."""

from collections import deque
from dataclasses import dataclass, field

from pulse.config import SimConfig
from pulse.data_source import Store
from pulse.eta import pick_duration_seconds
from pulse.generator import Order
from pulse.models import OrderLog
from pulse.travel import road_distance_km, step_towards


@dataclass
class StoreRuntime:
    """Mutable store runtime state inside the simulation loop."""

    store: Store
    stock: dict[int, int]
    picker_free_at: list[float]
    pick_queue: deque[int] = field(default_factory=deque)


@dataclass
class RiderRuntime:
    """Mutable rider runtime state inside the simulation loop."""

    rider_id: int
    home_store_id: int
    x_km: float
    y_km: float
    status: str = "idle"
    order_id: int | None = None
    target_store_id: int | None = None
    active_since_break_sec: float = 0.0
    break_until_sec: float = 0.0
    total_distance_km: float = 0.0
    total_active_sec: float = 0.0


def _nearest_store(pos: tuple[float, float], stores: tuple[Store, ...], cfg: SimConfig) -> Store:
    return min(stores, key=lambda s: road_distance_km(pos, (s.x_km, s.y_km), cfg))


def advance_store_pickers(
    sr: StoreRuntime,
    order_logs: dict[int, OrderLog],
    order_map: dict[int, Order],
    t_start: float,
    t_end: float,
    cfg: SimConfig,
) -> None:
    """Assign queued orders to available store pickers in FIFO order."""
    while sr.pick_queue:
        p_idx = min(range(len(sr.picker_free_at)), key=sr.picker_free_at.__getitem__)
        if sr.picker_free_at[p_idx] >= t_end:
            break
        oid = sr.pick_queue.popleft()
        p_start = max(t_start, sr.picker_free_at[p_idx])
        p_end = p_start + pick_duration_seconds(len(order_map[oid].items), cfg)
        order_logs[oid].pick_start = p_start
        order_logs[oid].pick_end = p_end
        sr.picker_free_at[p_idx] = p_end


def _move_rider(
    rr: RiderRuntime,
    target: tuple[float, float],
    dt_avail: float,
    speed_factor: float,
    cfg: SimConfig,
) -> tuple[bool, float, float]:
    pos, arrived, dist_km, used = step_towards(
        (rr.x_km, rr.y_km), target, dt_avail, speed_factor, cfg
    )
    rr.x_km, rr.y_km = pos
    rr.total_distance_km += dist_km
    rr.total_active_sec += used
    rr.active_since_break_sec += used
    step_speed = (dist_km / (used / 3600.0)) if used > 0 else 0.0
    return arrived, used, step_speed


def _start_break_or_idle(
    rr: RiderRuntime,
    cur_t: float,
    offline_ids: set[int],
    break_limit_sec: float,
    break_dur_sec: float,
    fallback_status: str,
) -> None:
    if rr.rider_id in offline_ids:
        rr.status = "offline"
    elif rr.active_since_break_sec >= break_limit_sec:
        rr.status = "break"
        rr.break_until_sec = cur_t + break_dur_sec
        rr.active_since_break_sec = 0.0
    else:
        rr.status = fallback_status


def advance_rider(
    rr: RiderRuntime,
    stores: tuple[Store, ...],
    store_by_id: dict[int, Store],
    order_logs: dict[int, OrderLog],
    order_map: dict[int, Order],
    offline_ids: set[int],
    t_start: float,
    t_end: float,
    speed_factor: float,
    cfg: SimConfig,
) -> float:
    """Advance one rider across [t_start, t_end) and return max implied km/h."""
    max_speed_seen = 0.0
    break_limit_sec = cfg.active_hours_before_break * 3600.0
    break_dur_sec = cfg.break_duration_minutes * 60.0

    if rr.status == "offline" and rr.rider_id not in offline_ids:
        rr.status = "idle"
    if rr.status == "idle":
        _start_break_or_idle(rr, t_start, offline_ids, break_limit_sec, break_dur_sec, "idle")
        if rr.status in ("idle", "offline"):
            return 0.0

    cur_t = t_start
    while cur_t < t_end - 1e-9:
        if rr.status in ("idle", "offline"):
            break
        if rr.status == "break":
            if rr.break_until_sec > t_end:
                break
            cur_t = max(cur_t, rr.break_until_sec)
            nearest = _nearest_store((rr.x_km, rr.y_km), stores, cfg)
            at_store = road_distance_km((rr.x_km, rr.y_km), (nearest.x_km, nearest.y_km), cfg) <= 1e-9
            if at_store:
                rr.status = "offline" if rr.rider_id in offline_ids else "idle"
                rr.target_store_id = None
            else:
                rr.status = "returning"
                rr.target_store_id = nearest.store_id
            continue

        if rr.status == "to_store":
            store = store_by_id[rr.target_store_id]  # type: ignore[index]
            arrived, used, spd = _move_rider(rr, (store.x_km, store.y_km), t_end - cur_t, speed_factor, cfg)
            max_speed_seen = max(max_speed_seen, spd)
            cur_t += used
            if arrived:
                olog = order_logs[rr.order_id]  # type: ignore[index]
                olog.rider_arrive_store = cur_t
                if olog.pick_end is not None and cur_t >= olog.pick_end:
                    olog.depart_store = cur_t
                    rr.status = "delivering"
                else:
                    rr.status = "waiting"
            continue

        if rr.status == "waiting":
            olog = order_logs[rr.order_id]  # type: ignore[index]
            if olog.pick_end is not None and olog.pick_end <= t_end:
                wait_used = max(0.0, olog.pick_end - cur_t)
                rr.total_active_sec += wait_used
                rr.active_since_break_sec += wait_used
                cur_t += wait_used
                olog.depart_store = cur_t
                rr.status = "delivering"
            else:
                wait_used = t_end - cur_t
                rr.total_active_sec += wait_used
                rr.active_since_break_sec += wait_used
                break
            continue

        if rr.status == "delivering":
            order = order_map[rr.order_id]  # type: ignore[index]
            olog = order_logs[order.order_id]
            arrived, used, spd = _move_rider(
                rr, (order.customer_x_km, order.customer_y_km), t_end - cur_t, speed_factor, cfg
            )
            max_speed_seen = max(max_speed_seen, spd)
            cur_t += used
            if arrived:
                olog.delivered_at = cur_t
                olog.on_time = (cur_t - order.created_at_sec) <= cfg.sla_minutes * 60.0
                rr.order_id = None
                nearest = _nearest_store((rr.x_km, rr.y_km), stores, cfg)
                rr.target_store_id = nearest.store_id
                _start_break_or_idle(rr, cur_t, offline_ids, break_limit_sec, break_dur_sec, "returning")
            continue

        if rr.status == "returning":
            if rr.active_since_break_sec >= break_limit_sec:
                rr.status = "break"
                rr.break_until_sec = cur_t + break_dur_sec
                rr.active_since_break_sec = 0.0
                continue
            store = store_by_id[rr.target_store_id]  # type: ignore[index]
            arrived, used, spd = _move_rider(rr, (store.x_km, store.y_km), t_end - cur_t, speed_factor, cfg)
            max_speed_seen = max(max_speed_seen, spd)
            cur_t += used
            if arrived:
                rr.target_store_id = None
                _start_break_or_idle(rr, cur_t, offline_ids, break_limit_sec, break_dur_sec, "idle")
            continue

    return max_speed_seen
