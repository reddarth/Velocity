"""KPI computation, policy comparison, sanity checks, and CSV export."""

from collections import defaultdict
from dataclasses import dataclass
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from pulse.config import DEFAULT_CONFIG, SimConfig
from pulse.models import SimulationResult

logger = logging.getLogger(__name__)

_ACTIVE_WORK_STATUSES = frozenset({"to_store", "waiting", "delivering", "returning"})


@dataclass(frozen=True)
class PolicyKPIs:
    """Summary KPIs computed strictly from simulation order and replay logs."""

    policy_name: str
    seed: int
    total_orders: int
    delivered_orders: int
    cancelled_orders: int
    uncompleted_orders: int
    avg_delivery_min: float
    median_delivery_min: float
    p90_delivery_min: float
    on_time_pct: float
    orders_per_rider_hour: float
    rider_utilization_pct: float
    cost_per_order_inr: float
    total_cost_inr: float
    eta_mae_min: float
    avg_rider_wait_min: float
    store_queue_imbalance: float
    max_implied_speed_kmh: float
    rain_on_time_pct: float
    surge_on_time_pct: float
    decision_ms_per_order: float
    decision_ms_per_pulse: float
    hourly_on_time_pct: tuple[tuple[int, float], ...]


@dataclass(frozen=True)
class KPIComparison:
    """Single KPI row comparing Baseline vs Pulse with % change and better flag."""

    metric: str
    key: str
    baseline: float
    pulse: float
    pct_change: float | None
    direction: str
    better: bool | None


def logs_to_dataframes(
    result: SimulationResult,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Convert order and per-step replay logs to DataFrames."""
    orders_df = pd.DataFrame(
        [
            {
                "id": o.id,
                "created_at": o.created_at,
                "items": ",".join(str(sku) for sku in o.items),
                "customer_x": o.customer_x,
                "customer_y": o.customer_y,
                "store_id": o.store_id,
                "rider_id": o.rider_id,
                "eta_shown": o.eta_shown,
                "assigned_at": o.assigned_at,
                "pick_start": o.pick_start,
                "pick_end": o.pick_end,
                "rider_arrive_store": o.rider_arrive_store,
                "depart_store": o.depart_store,
                "delivered_at": o.delivered_at,
                "on_time": o.on_time,
                "cancelled": o.cancelled,
            }
            for o in result.order_logs
        ]
    )
    riders_df = pd.DataFrame(
        [
            {
                "step_sec": r.step_sec,
                "rider_id": r.rider_id,
                "x": r.x,
                "y": r.y,
                "status": r.status,
                "order_id": r.order_id,
            }
            for r in result.rider_steps
        ]
    )
    stores_df = pd.DataFrame(
        [
            {
                "step_sec": s.step_sec,
                "store_id": s.store_id,
                "queue_length": s.queue_length,
                "busy_pickers": s.busy_pickers,
                "low_stock_sku_count": s.low_stock_sku_count,
            }
            for s in result.store_steps
        ]
    )
    events_df = pd.DataFrame(
        [
            {
                "step_sec": e.step_sec,
                "rain_active": e.rain_active,
                "surge_active": e.surge_active,
                "shortage_active": e.shortage_active,
            }
            for e in result.event_steps
        ]
    )
    return orders_df, riders_df, stores_df, events_df


def save_outputs(
    result: SimulationResult,
    output_dir: Path | str = Path("outputs"),
) -> dict[str, Path]:
    """Save order and replay logs as CSV files in outputs/."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    orders_df, riders_df, stores_df, events_df = logs_to_dataframes(result)
    prefix = f"{result.policy_name}_seed{result.seed}"
    paths = {
        "orders": out_path / f"{prefix}_orders.csv",
        "riders": out_path / f"{prefix}_riders.csv",
        "stores": out_path / f"{prefix}_stores.csv",
        "events": out_path / f"{prefix}_events.csv",
    }
    orders_df.to_csv(paths["orders"], index=False)
    riders_df.to_csv(paths["riders"], index=False)
    stores_df.to_csv(paths["stores"], index=False)
    events_df.to_csv(paths["events"], index=False)
    logger.info("Saved simulation logs with prefix %s to %s", prefix, out_path)
    return paths


def _window_on_time_pct(
    delivered: list, start_sec: float, end_sec: float, sla_sec: float
) -> float:
    subset = [o for o in delivered if start_sec <= o.created_at < end_sec]
    if not subset:
        return 0.0
    hits = sum(1 for o in subset if (o.delivered_at - o.created_at) <= sla_sec)
    return 100.0 * hits / len(subset)


def compute_kpis(
    result: SimulationResult,
    cfg: SimConfig = DEFAULT_CONFIG,
) -> PolicyKPIs:
    """Calculate all summary KPIs directly from order and replay logs."""
    sla_sec = cfg.sla_minutes * 60.0
    delivered = [o for o in result.order_logs if o.delivered_at is not None]
    cancelled = [o for o in result.order_logs if o.cancelled]
    total_orders = len(result.order_logs)
    uncompleted = total_orders - len(delivered) - len(cancelled)

    if delivered:
        delivery_mins = np.array([(o.delivered_at - o.created_at) / 60.0 for o in delivered], dtype=float)
        avg_min = float(np.mean(delivery_mins))
        med_min = float(np.median(delivery_mins))
        p90_min = float(np.percentile(delivery_mins, 90))
        on_time_pct = 100.0 * sum(1 for o in delivered if (o.delivered_at - o.created_at) <= sla_sec) / len(delivered)
        eta_errors = [
            abs((o.delivered_at - o.created_at) - o.eta_shown) / 60.0
            for o in delivered if o.eta_shown is not None
        ]
        eta_mae = float(np.mean(eta_errors)) if eta_errors else 0.0
    else:
        avg_min = med_min = p90_min = on_time_pct = eta_mae = 0.0

    waits = [
        max(0.0, o.depart_store - o.rider_arrive_store) / 60.0
        for o in result.order_logs
        if o.rider_arrive_store is not None and o.depart_store is not None
    ]
    avg_rider_wait_min = float(np.mean(waits)) if waits else 0.0

    hourly = tuple(
        (h, _window_on_time_pct(delivered, h * 3600.0, (h + 1) * 3600.0, sla_sec))
        for h in range(int(cfg.sim_start_hour), int(cfg.sim_end_hour))
    )
    rain_on_time = _window_on_time_pct(delivered, cfg.rain_start_hour * 3600.0, cfg.rain_end_hour * 3600.0, sla_sec)
    surge_on_time = _window_on_time_pct(delivered, cfg.surge_start_hour * 3600.0, cfg.surge_end_hour * 3600.0, sla_sec)

    active_rider_hours = result.total_active_rider_sec / 3600.0
    orders_per_rh = len(delivered) / active_rider_hours if active_rider_hours > 0 else 0.0
    total_cost = active_rider_hours * cfg.cost_per_rider_hour_inr + result.total_distance_km * cfg.cost_per_km_inr
    cost_per_order = total_cost / len(delivered) if delivered else 0.0

    non_offline = [r for r in result.rider_steps if r.status != "offline"]
    busy_steps = sum(1 for r in non_offline if r.status in _ACTIVE_WORK_STATUSES)
    rider_util = 100.0 * busy_steps / len(non_offline) if non_offline else 0.0

    q_by_store: dict[int, list[int]] = defaultdict(list)
    for step in result.store_steps:
        q_by_store[step.store_id].append(step.queue_length)
    avg_queues = [float(np.mean(qs)) for qs in q_by_store.values()] if q_by_store else [0.0]
    queue_imbalance = max(avg_queues) - min(avg_queues)

    return PolicyKPIs(
        policy_name=result.policy_name,
        seed=result.seed,
        total_orders=total_orders,
        delivered_orders=len(delivered),
        cancelled_orders=len(cancelled),
        uncompleted_orders=uncompleted,
        avg_delivery_min=avg_min,
        median_delivery_min=med_min,
        p90_delivery_min=p90_min,
        on_time_pct=on_time_pct,
        orders_per_rider_hour=orders_per_rh,
        rider_utilization_pct=rider_util,
        cost_per_order_inr=cost_per_order,
        total_cost_inr=total_cost,
        eta_mae_min=eta_mae,
        avg_rider_wait_min=avg_rider_wait_min,
        store_queue_imbalance=queue_imbalance,
        max_implied_speed_kmh=result.max_implied_speed_kmh,
        rain_on_time_pct=rain_on_time,
        surge_on_time_pct=surge_on_time,
        decision_ms_per_order=(result.decision_time_sec * 1000.0) / total_orders if total_orders > 0 else 0.0,
        decision_ms_per_pulse=(result.decision_time_sec * 1000.0) / result.pulse_count if result.pulse_count > 0 else 0.0,
        hourly_on_time_pct=hourly,
    )


def compare(baseline_kpis: PolicyKPIs, pulse_kpis: PolicyKPIs) -> tuple[KPIComparison, ...]:
    """Compare Baseline and Pulse KPIs with % change and better-direction flag."""
    specs = (
        ("Total orders", "total_orders", "neutral"),
        ("Delivered orders", "delivered_orders", "higher"),
        ("Cancelled (stock-out)", "cancelled_orders", "lower"),
        ("Uncompleted at 24:00", "uncompleted_orders", "lower"),
        ("Avg delivery time (min)", "avg_delivery_min", "lower"),
        ("Median delivery time (min)", "median_delivery_min", "lower"),
        ("P90 delivery time (min)", "p90_delivery_min", "lower"),
        ("On-time rate (%)", "on_time_pct", "higher"),
        ("ETA MAE (min)", "eta_mae_min", "lower"),
        ("Orders per rider-hour", "orders_per_rider_hour", "higher"),
        ("Rider utilization (%)", "rider_utilization_pct", "neutral"),
        ("Cost per order (INR)", "cost_per_order_inr", "lower"),
        ("Total cost (INR)", "total_cost_inr", "lower"),
        ("Avg rider wait at store (min)", "avg_rider_wait_min", "lower"),
        ("Store queue imbalance", "store_queue_imbalance", "lower"),
        ("Decision time (ms/order)", "decision_ms_per_order", "lower"),
    )
    rows: list[KPIComparison] = []
    for label, key, direction in specs:
        bv = float(getattr(baseline_kpis, key))
        pv = float(getattr(pulse_kpis, key))
        pct = 100.0 * (pv - bv) / bv if abs(bv) > 1e-12 else None
        if direction == "higher":
            better: bool | None = pv > bv
        elif direction == "lower":
            better = pv < bv
        else:
            better = None
        rows.append(KPIComparison(label, key, bv, pv, pct, direction, better))
    return tuple(rows)


def check_sanity(
    kpis: PolicyKPIs,
    cfg: SimConfig = DEFAULT_CONFIG,
) -> list[tuple[str, bool, str]]:
    """Evaluate HACKATHON.md Section 6 sanity checks without altering numbers."""
    return [
        ("Avg delivery time in [8, 30] min", 8.0 <= kpis.avg_delivery_min <= 30.0, f"{kpis.avg_delivery_min:.2f} min"),
        (f"Max rider speed <= {cfg.max_rider_speed_kmh:.1f} km/h", kpis.max_implied_speed_kmh <= cfg.max_rider_speed_kmh + 1e-6, f"{kpis.max_implied_speed_kmh:.2f} km/h"),
        ("On-time drops during rain", kpis.rain_on_time_pct < kpis.on_time_pct, f"rain={kpis.rain_on_time_pct:.1f}% vs overall={kpis.on_time_pct:.1f}%"),
        ("On-time drops during surge", kpis.surge_on_time_pct < kpis.on_time_pct, f"surge={kpis.surge_on_time_pct:.1f}% vs overall={kpis.on_time_pct:.1f}%"),
    ]
