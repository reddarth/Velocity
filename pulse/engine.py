"""Shared 30-second time-step simulation engine for all dispatch policies."""

from collections import Counter
import logging
import time

from pulse.config import DEFAULT_CONFIG, SimConfig
from pulse.eta import (
    estimate_eta_seconds,
    estimate_store_queue_wait_seconds,
    pick_duration_seconds,
)
from pulse.generator import Order, Scenario
from pulse.models import (
    VALID_RIDER_STATUSES,
    Assignment,
    DecisionState,
    EventStepLog,
    OrderLog,
    PendingOrderView,
    Policy,
    RiderStepLog,
    RiderView,
    SimulationResult,
    StoreStepLog,
    StoreView,
)
from pulse.rider_sim import RiderRuntime, StoreRuntime, advance_rider, advance_store_pickers
from pulse.travel import road_distance_km, travel_time

logger = logging.getLogger(__name__)


def _active_events_at(
    scenario: Scenario, now_sec: float
) -> tuple[float, bool, bool, bool, set[int]]:
    speed_factor = 1.0
    rain_active = False
    surge_active = False
    shortage_active = False
    offline_ids: set[int] = set()

    for ev in scenario.events:
        if ev.start_sec <= now_sec < ev.end_sec:
            if ev.event_type == "rain":
                rain_active = True
                speed_factor = ev.value
            elif ev.event_type == "surge":
                surge_active = True
            elif ev.event_type == "rider_shortage":
                shortage_active = True
                offline_ids.update(ev.affected_rider_ids)
    return speed_factor, rain_active, surge_active, shortage_active, offline_ids


def _compute_eta_shown(
    order: Order,
    store_rt: dict[int, StoreRuntime],
    rider_rt: dict[int, RiderRuntime],
    order_map: dict[int, Order],
    now_sec: float,
    speed_factor: float,
    cfg: SimConfig,
) -> float | None:
    counts = Counter(order.items)
    eligible = [
        sr for sr in store_rt.values()
        if all(sr.stock.get(sku, 0) >= qty for sku, qty in counts.items())
    ]
    if not eligible:
        return None

    cust_pt = (order.customer_x_km, order.customer_y_km)
    best_sr = min(eligible, key=lambda sr: road_distance_km((sr.store.x_km, sr.store.y_km), cust_pt, cfg))
    store_pt = (best_sr.store.x_km, best_sr.store.y_km)

    idle_riders = [rr for rr in rider_rt.values() if rr.status == "idle"]
    rider_to_store = (
        min(travel_time((r.x_km, r.y_km), store_pt, speed_factor, cfg) for r in idle_riders)
        if idle_riders else 0.0
    )
    queued_durs = tuple(pick_duration_seconds(len(order_map[oid].items), cfg) for oid in best_sr.pick_queue)
    queue_wait = estimate_store_queue_wait_seconds(tuple(best_sr.picker_free_at), queued_durs, now_sec)
    pick_time = pick_duration_seconds(len(order.items), cfg)
    store_to_cust = travel_time(store_pt, cust_pt, speed_factor, cfg)
    return estimate_eta_seconds(rider_to_store, queue_wait, pick_time, store_to_cust)


def _apply_policy_decisions(
    policy: Policy,
    waiting_queue: list[Order],
    pending_rider_ids: list[int],
    store_rt: dict[int, StoreRuntime],
    rider_rt: dict[int, RiderRuntime],
    order_logs: dict[int, OrderLog],
    order_map: dict[int, Order],
    t: float,
    speed_factor: float,
    cfg: SimConfig,
) -> tuple[list[Order], list[int], float]:
    pending_views = tuple(
        PendingOrderView(
            order=order_map[oid],
            store_id=order_logs[oid].store_id,  # type: ignore[arg-type]
            pick_end_sec=order_logs[oid].pick_end,
        )
        for oid in pending_rider_ids
    )
    state = DecisionState(
        now_sec=t,
        speed_factor=speed_factor,
        stores=tuple(
            StoreView(
                store_id=sr.store.store_id,
                x_km=sr.store.x_km,
                y_km=sr.store.y_km,
                pickers=sr.store.pickers,
                stock=sr.stock,
                queue_length=len(sr.pick_queue),
                picker_free_at_sec=tuple(sr.picker_free_at),
                queued_pick_durations_sec=tuple(
                    pick_duration_seconds(len(order_map[oid].items), cfg) for oid in sr.pick_queue
                ),
            )
            for sr in store_rt.values()
        ),
        riders=tuple(
            RiderView(rr.rider_id, rr.home_store_id, rr.x_km, rr.y_km, rr.status)
            for rr in rider_rt.values()
        ),
        waiting_orders=tuple(waiting_queue),
        pending_rider_orders=pending_views,
    )

    t0 = time.perf_counter()
    actions = policy.decide(state)
    decision_sec = time.perf_counter() - t0

    pending_set = set(pending_rider_ids)
    resolved_waiting: set[int] = set()
    resolved_pending: set[int] = set()
    handled_orders: set[int] = set()

    for action in actions:
        oid = action.order_id
        if oid in handled_orders:
            continue
        olog = order_logs[oid]
        if action.cancel:
            if oid not in pending_set and not olog.cancelled:
                olog.cancelled = True
                resolved_waiting.add(oid)
                handled_orders.add(oid)
            continue

        if action.store_id is None:
            continue

        sr = store_rt[action.store_id]
        if oid in pending_set:
            # Stage 2 JIT rider commitment for an order already picking at store_id.
            if action.rider_id is None or olog.store_id != action.store_id or olog.rider_id is not None:
                continue
            rr = rider_rt[action.rider_id]
            if rr.status != "idle":
                continue
            olog.rider_id = action.rider_id
            rr.status = "to_store"
            rr.target_store_id = action.store_id
            rr.order_id = oid
            resolved_pending.add(oid)
            handled_orders.add(oid)
            continue

        # Order has not started picking yet.
        counts = Counter(order_map[oid].items)
        if not all(sr.stock.get(k, 0) >= q for k, q in counts.items()):
            continue
        if action.rider_id is not None and rider_rt[action.rider_id].status != "idle":
            continue

        for k, q in counts.items():
            sr.stock[k] -= q
        sr.pick_queue.append(oid)
        olog.store_id = action.store_id
        olog.assigned_at = t
        resolved_waiting.add(oid)
        handled_orders.add(oid)

        if action.rider_id is not None:
            rr = rider_rt[action.rider_id]
            olog.rider_id = action.rider_id
            rr.status = "to_store"
            rr.target_store_id = action.store_id
            rr.order_id = oid
        else:
            pending_rider_ids.append(oid)

    next_waiting = [o for o in waiting_queue if o.order_id not in resolved_waiting] if resolved_waiting else waiting_queue
    next_pending = [oid for oid in pending_rider_ids if oid not in resolved_pending] if resolved_pending else pending_rider_ids
    return next_waiting, next_pending, decision_sec


def run_simulation(
    scenario: Scenario,
    policy: Policy,
    cfg: SimConfig = DEFAULT_CONFIG,
) -> SimulationResult:
    """Run one full day (08:00-24:00) on 30-second steps for a dispatch policy."""
    start_sec = cfg.sim_start_hour * 3600.0
    end_sec = cfg.sim_end_hour * 3600.0
    dt = float(cfg.time_step_seconds)
    restock_sec = cfg.restock_interval_hours * 3600.0

    store_by_id = {s.store_id: s for s in scenario.stores}
    store_rt = {
        s.store_id: StoreRuntime(
            store=s,
            stock=dict(scenario.initial_stock[s.store_id]),
            picker_free_at=[start_sec] * s.pickers,
        )
        for s in scenario.stores
    }
    rider_rt = {
        r.rider_id: RiderRuntime(r.rider_id, r.home_store_id, r.start_x_km, r.start_y_km)
        for r in scenario.riders
    }
    order_map = {o.order_id: o for o in scenario.orders}
    order_logs = {
        o.order_id: OrderLog(o.order_id, o.created_at_sec, o.items, o.customer_x_km, o.customer_y_km)
        for o in scenario.orders
    }

    waiting_queue: list[Order] = []
    pending_rider_ids: list[int] = []
    next_idx = 0
    total_orders = len(scenario.orders)
    rider_steps: list[RiderStepLog] = []
    store_steps: list[StoreStepLog] = []
    event_steps: list[EventStepLog] = []
    max_implied_speed = 0.0
    total_decision_sec = 0.0
    pulse_count = 0

    t = start_sec
    while t < end_sec - 1e-9:
        t_next = t + dt
        if t > start_sec and abs((t - start_sec) % restock_sec) < 1e-6:
            for sid, sr in store_rt.items():
                for sku_id, init_qty in scenario.initial_stock[sid].items():
                    sr.stock[sku_id] = max(sr.stock.get(sku_id, 0), init_qty)

        speed_factor, rain_on, surge_on, shortage_on, offline_ids = _active_events_at(scenario, t)

        release_cutoff = t_next if t_next >= end_sec - 1e-9 else t
        while next_idx < total_orders and scenario.orders[next_idx].created_at_sec <= release_cutoff:
            new_order = scenario.orders[next_idx]
            order_logs[new_order.order_id].eta_shown = _compute_eta_shown(
                new_order, store_rt, rider_rt, order_map, t, speed_factor, cfg
            )
            waiting_queue.append(new_order)
            next_idx += 1

        if waiting_queue or pending_rider_ids:
            waiting_queue, pending_rider_ids, d_sec = _apply_policy_decisions(
                policy, waiting_queue, pending_rider_ids, store_rt, rider_rt,
                order_logs, order_map, t, speed_factor, cfg,
            )
            total_decision_sec += d_sec
            pulse_count += 1

        for sr in store_rt.values():
            advance_store_pickers(sr, order_logs, order_map, t, t_next, cfg)
        for rr in rider_rt.values():
            step_max = advance_rider(
                rr, scenario.stores, store_by_id, order_logs, order_map,
                offline_ids, t, t_next, speed_factor, cfg,
            )
            max_implied_speed = max(max_implied_speed, step_max)

        for rr in rider_rt.values():
            rider_steps.append(RiderStepLog(t_next, rr.rider_id, rr.x_km, rr.y_km, rr.status, rr.order_id))
        for sr in store_rt.values():
            busy = sum(1 for free_at in sr.picker_free_at if free_at > t_next)
            low_stock = sum(1 for qty in sr.stock.values() if qty <= cfg.low_stock_threshold_units)
            store_steps.append(StoreStepLog(t_next, sr.store.store_id, len(sr.pick_queue), busy, low_stock))
        event_steps.append(EventStepLog(t_next, rain_on, surge_on, shortage_on))
        t = t_next

    total_dist = sum(r.total_distance_km for r in rider_rt.values())
    total_active = sum(r.total_active_sec for r in rider_rt.values())
    logger.info(
        "Finished policy=%s seed=%d: max_speed=%.2f km/h decision=%.3fs (%d pulses)",
        policy.name, scenario.seed, max_implied_speed, total_decision_sec, pulse_count,
    )
    return SimulationResult(
        policy_name=policy.name,
        seed=scenario.seed,
        order_logs=tuple(order_logs[o.order_id] for o in scenario.orders),
        rider_steps=tuple(rider_steps),
        store_steps=tuple(store_steps),
        event_steps=tuple(event_steps),
        total_distance_km=total_dist,
        total_active_rider_sec=total_active,
        max_implied_speed_kmh=max_implied_speed,
        decision_time_sec=total_decision_sec,
        pulse_count=pulse_count,
    )
