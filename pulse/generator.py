"""Seeded scenario generator for stock, riders, orders, and disruption events."""

from dataclasses import dataclass
import logging

import numpy as np

from pulse.config import DEFAULT_CONFIG, SimConfig
from pulse.data_source import CityData, DemandSlot, SKU, Store, load_city_data

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RiderSpec:
    """Initial rider specification before simulation state begins."""

    rider_id: int
    home_store_id: int
    start_x_km: float
    start_y_km: float


@dataclass(frozen=True)
class Order:
    """Immutable customer order generated prior to dispatch."""

    order_id: int
    created_at_sec: float
    customer_x_km: float
    customer_y_km: float
    items: tuple[int, ...]


@dataclass(frozen=True)
class ScenarioEvent:
    """Scheduled scenario disruption or operational event."""

    event_type: str
    start_sec: float
    end_sec: float
    value: float
    affected_rider_ids: tuple[int, ...] = ()


@dataclass(frozen=True)
class Scenario:
    """Complete pre-generated day shared identically across dispatch policies."""

    seed: int
    stores: tuple[Store, ...]
    skus: tuple[SKU, ...]
    demand_curve: tuple[DemandSlot, ...]
    initial_stock: dict[int, dict[int, int]]
    riders: tuple[RiderSpec, ...]
    orders: tuple[Order, ...]
    events: tuple[ScenarioEvent, ...]


def generate_store_stock(
    stores: tuple[Store, ...],
    skus: tuple[SKU, ...],
    rng: np.random.Generator,
    cfg: SimConfig = DEFAULT_CONFIG,
) -> dict[int, dict[int, int]]:
    """Create initial per-store SKU inventory with ~sku_missing_rate out-of-stock."""
    weights = np.array([sku.popularity_weight for sku in skus], dtype=float)
    rel_weights = weights / weights.max()
    stock_span = cfg.sku_stock_max_units - cfg.sku_stock_min_units

    inventory: dict[int, dict[int, int]] = {}
    for store in stores:
        missing_mask = rng.random(len(skus)) < cfg.sku_missing_rate
        jitter = rng.uniform(0.85, 1.15, size=len(skus))
        store_stock: dict[int, int] = {}
        for idx, sku in enumerate(skus):
            if missing_mask[idx]:
                store_stock[sku.sku_id] = 0
            else:
                base_qty = cfg.sku_stock_min_units + stock_span * rel_weights[idx]
                store_stock[sku.sku_id] = max(1, int(round(base_qty * jitter[idx])))
        inventory[store.store_id] = store_stock
    return inventory


def generate_riders(
    stores: tuple[Store, ...],
    cfg: SimConfig = DEFAULT_CONFIG,
) -> tuple[RiderSpec, ...]:
    """Assign riders evenly across stores at their starting positions."""
    riders: list[RiderSpec] = []
    for idx in range(cfg.num_riders):
        store = stores[idx % len(stores)]
        riders.append(
            RiderSpec(
                rider_id=idx,
                home_store_id=store.store_id,
                start_x_km=store.x_km,
                start_y_km=store.y_km,
            )
        )
    return tuple(riders)


def generate_orders(
    demand_curve: tuple[DemandSlot, ...],
    skus: tuple[SKU, ...],
    rng: np.random.Generator,
    cfg: SimConfig = DEFAULT_CONFIG,
    include_surge: bool = True,
) -> tuple[Order, ...]:
    """Generate Poisson order arrivals following the hourly curve with surge."""
    sku_ids = np.array([sku.sku_id for sku in skus], dtype=int)
    sku_probs = np.array([sku.popularity_weight for sku in skus], dtype=float)
    sku_probs = sku_probs / sku_probs.sum()

    raw_arrivals: list[tuple[float, float, float, tuple[int, ...]]] = []
    for slot in demand_curve:
        lam = slot.expected_orders
        if include_surge and cfg.surge_start_hour <= slot.hour < cfg.surge_end_hour:
            lam *= cfg.surge_multiplier

        n_orders = int(rng.poisson(lam))
        if n_orders == 0:
            continue

        times = rng.uniform(slot.hour * 3600.0, (slot.hour + 1) * 3600.0, size=n_orders)
        xs = rng.uniform(0.0, cfg.zone_width_km, size=n_orders)
        ys = rng.uniform(0.0, cfg.zone_height_km, size=n_orders)
        basket_sizes = rng.integers(
            cfg.min_basket_items,
            cfg.max_basket_items + 1,
            size=n_orders,
        )

        for idx in range(n_orders):
            chosen = rng.choice(
                sku_ids,
                size=int(basket_sizes[idx]),
                replace=False,
                p=sku_probs,
            )
            raw_arrivals.append(
                (
                    float(times[idx]),
                    float(xs[idx]),
                    float(ys[idx]),
                    tuple(int(s) for s in chosen),
                )
            )

    raw_arrivals.sort(key=lambda row: row[0])
    return tuple(
        Order(
            order_id=idx + 1,
            created_at_sec=t,
            customer_x_km=x,
            customer_y_km=y,
            items=items,
        )
        for idx, (t, x, y, items) in enumerate(raw_arrivals)
    )


def generate_events(
    riders: tuple[RiderSpec, ...],
    rng: np.random.Generator,
    cfg: SimConfig = DEFAULT_CONFIG,
    include_surge: bool = True,
    include_rain: bool = True,
    include_shortage: bool = True,
) -> tuple[ScenarioEvent, ...]:
    """Build the scenario event list (surge, rain, rider shortage) once per seed."""
    events: list[ScenarioEvent] = []
    if include_surge:
        events.append(
            ScenarioEvent(
                event_type="surge",
                start_sec=cfg.surge_start_hour * 3600.0,
                end_sec=cfg.surge_end_hour * 3600.0,
                value=cfg.surge_multiplier,
            )
        )
    if include_rain:
        events.append(
            ScenarioEvent(
                event_type="rain",
                start_sec=cfg.rain_start_hour * 3600.0,
                end_sec=cfg.rain_end_hour * 3600.0,
                value=cfg.rain_speed_multiplier,
            )
        )
    if include_shortage and riders:
        offline_n = min(cfg.riders_offline_count, len(riders))
        rider_ids = np.array([r.rider_id for r in riders], dtype=int)
        chosen = rng.choice(rider_ids, size=offline_n, replace=False)
        events.append(
            ScenarioEvent(
                event_type="rider_shortage",
                start_sec=cfg.shortage_start_hour * 3600.0,
                end_sec=cfg.shortage_end_hour * 3600.0,
                value=float(offline_n),
                affected_rider_ids=tuple(sorted(int(r) for r in chosen)),
            )
        )
    return tuple(events)


def generate_scenario(
    seed: int | None = None,
    cfg: SimConfig = DEFAULT_CONFIG,
    city_data: CityData | None = None,
    include_surge: bool = True,
    include_rain: bool = True,
    include_shortage: bool = True,
) -> Scenario:
    """Generate all scenario inputs once for a fixed seed."""
    actual_seed = cfg.default_seed if seed is None else seed
    rng = np.random.default_rng(actual_seed)
    data = load_city_data(cfg) if city_data is None else city_data

    stock = generate_store_stock(data.stores, data.skus, rng, cfg)
    riders = generate_riders(data.stores, cfg)
    orders = generate_orders(data.demand_curve, data.skus, rng, cfg, include_surge=include_surge)
    events = generate_events(
        riders,
        rng,
        cfg,
        include_surge=include_surge,
        include_rain=include_rain,
        include_shortage=include_shortage,
    )

    logger.info(
        "Generated scenario seed=%d: %d stores, %d riders, %d orders, %d events",
        actual_seed,
        len(data.stores),
        len(riders),
        len(orders),
        len(events),
    )
    return Scenario(
        seed=actual_seed,
        stores=data.stores,
        skus=data.skus,
        demand_curve=data.demand_curve,
        initial_stock=stock,
        riders=riders,
        orders=orders,
        events=events,
    )
