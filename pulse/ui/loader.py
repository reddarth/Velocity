"""Fast loader reconstructing SimulationResult from saved outputs/ CSV logs."""

from pathlib import Path

import pandas as pd

from pulse.config import DEFAULT_CONFIG, SimConfig
from pulse.data_source import create_stores
from pulse.metrics import compute_kpis
from pulse.models import EventStepLog, OrderLog, RiderStepLog, SimulationResult, StoreStepLog
from pulse.travel import road_distance_km
from pulse.ui.live_map import extract_replay_data

_ACTIVE_STATUSES = frozenset({"to_store", "waiting", "delivering", "returning"})


def _opt_int(val) -> int | None:
    return None if pd.isna(val) else int(val)


def _opt_float(val) -> float | None:
    return None if pd.isna(val) else float(val)


def load_saved_result(
    policy_name: str,
    seed: int,
    output_dir: Path | str = Path("outputs"),
    cfg: SimConfig = DEFAULT_CONFIG,
) -> SimulationResult | None:
    """Load saved CSV logs for (policy_name, seed) if all 4 files exist."""
    base = Path(output_dir)
    prefix = f"{policy_name}_seed{seed}"
    paths = {
        "orders": base / f"{prefix}_orders.csv",
        "riders": base / f"{prefix}_riders.csv",
        "stores": base / f"{prefix}_stores.csv",
        "events": base / f"{prefix}_events.csv",
    }
    if not all(p.is_file() for p in paths.values()):
        return None

    o_df = pd.read_csv(paths["orders"])
    r_df = pd.read_csv(paths["riders"])
    s_df = pd.read_csv(paths["stores"])
    e_df = pd.read_csv(paths["events"])

    order_logs = tuple(
        OrderLog(
            id=int(row.id),
            created_at=float(row.created_at),
            items=tuple(int(x) for x in str(row.items).split(",") if x and str(x) != "nan"),
            customer_x=float(row.customer_x),
            customer_y=float(row.customer_y),
            store_id=_opt_int(row.store_id),
            rider_id=_opt_int(row.rider_id),
            eta_shown=_opt_float(row.eta_shown),
            assigned_at=_opt_float(row.assigned_at),
            pick_start=_opt_float(row.pick_start),
            pick_end=_opt_float(row.pick_end),
            rider_arrive_store=_opt_float(row.rider_arrive_store),
            depart_store=_opt_float(row.depart_store),
            delivered_at=_opt_float(row.delivered_at),
            on_time=bool(row.on_time),
            cancelled=bool(row.cancelled),
        )
        for row in o_df.itertuples(index=False)
    )

    rider_steps = tuple(
        RiderStepLog(
            step_sec=float(row.step_sec),
            rider_id=int(row.rider_id),
            x=float(row.x),
            y=float(row.y),
            status=str(row.status),
            order_id=_opt_int(row.order_id),
        )
        for row in r_df.itertuples(index=False)
    )

    store_steps = tuple(
        StoreStepLog(
            step_sec=float(row.step_sec),
            store_id=int(row.store_id),
            queue_length=int(row.queue_length),
            busy_pickers=int(row.busy_pickers),
            low_stock_sku_count=int(row.low_stock_sku_count),
        )
        for row in s_df.itertuples(index=False)
    )

    event_steps = tuple(
        EventStepLog(
            step_sec=float(row.step_sec),
            rain_active=bool(row.rain_active),
            surge_active=bool(row.surge_active),
            shortage_active=bool(row.shortage_active),
        )
        for row in e_df.itertuples(index=False)
    )

    total_dist = 0.0
    max_speed = 0.0
    dt_hours = cfg.time_step_seconds / 3600.0
    for _, grp in r_df.groupby("rider_id"):
        xs = grp["x"].to_numpy()
        ys = grp["y"].to_numpy()
        for idx in range(1, len(xs)):
            d = road_distance_km((float(xs[idx - 1]), float(ys[idx - 1])), (float(xs[idx]), float(ys[idx])), cfg)
            total_dist += d
            max_speed = max(max_speed, d / dt_hours)

    active_steps = int(r_df["status"].isin(_ACTIVE_STATUSES).sum())
    total_active_sec = float(active_steps * cfg.time_step_seconds)

    return SimulationResult(
        policy_name=policy_name,
        seed=seed,
        order_logs=order_logs,
        rider_steps=rider_steps,
        store_steps=store_steps,
        event_steps=event_steps,
        total_distance_km=total_dist,
        total_active_rider_sec=total_active_sec,
        max_implied_speed_kmh=max_speed,
    )


def load_saved_pair(
    seed: int,
    output_dir: Path | str = Path("outputs"),
    cfg: SimConfig = DEFAULT_CONFIG,
) -> tuple[SimulationResult, SimulationResult] | None:
    """Load saved Baseline and Pulse results for seed if both exist."""
    base_res = load_saved_result("baseline", seed, output_dir, cfg)
    pulse_res = load_saved_result("pulse", seed, output_dir, cfg)
    if base_res is None or pulse_res is None:
        return None
    return base_res, pulse_res


def load_initial_bundle(output_dir: Path | str = Path("outputs")) -> dict | None:
    """Load real saved seed 42 simulation logs for instant initial dashboard render."""
    cfg = DEFAULT_CONFIG
    saved = load_saved_pair(cfg.default_seed, output_dir, cfg)
    if saved is None:
        return None
    base_res, pulse_res = saved
    return {
        "source": "Saved outputs/ logs",
        "seed": cfg.default_seed,
        "surge": True,
        "rain": True,
        "shortage": True,
        "sla_min": cfg.sla_minutes,
        "cfg": cfg,
        "stores": create_stores(cfg),
        "base_res": base_res,
        "pulse_res": pulse_res,
        "base_kpis": compute_kpis(base_res, cfg),
        "pulse_kpis": compute_kpis(pulse_res, cfg),
        "base_dfs": extract_replay_data(base_res),
        "pulse_dfs": extract_replay_data(pulse_res),
    }
