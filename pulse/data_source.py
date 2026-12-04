"""Single data creation boundary for stores, SKUs, and hourly demand curve."""

from dataclasses import dataclass
import logging

import numpy as np

from pulse.config import DEFAULT_CONFIG, SimConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Store:
    """Dark store node in the service zone."""

    store_id: int
    name: str
    x_km: float
    y_km: float
    pickers: int


@dataclass(frozen=True)
class SKU:
    """Catalog item with normalized Zipf selection weight."""

    sku_id: int
    name: str
    popularity_weight: float


@dataclass(frozen=True)
class DemandSlot:
    """Expected baseline order volume for one 1-hour window."""

    hour: int
    expected_orders: float


@dataclass(frozen=True)
class CityData:
    """Static city catalog and demand profile swappable with real JSON data."""

    stores: tuple[Store, ...]
    skus: tuple[SKU, ...]
    demand_curve: tuple[DemandSlot, ...]


def create_stores(cfg: SimConfig = DEFAULT_CONFIG) -> tuple[Store, ...]:
    """Build fixed dark store records from configuration."""
    locations = cfg.store_locations_km[: cfg.num_stores]
    stores = tuple(
        Store(
            store_id=idx,
            name=f"Store-{idx + 1}",
            x_km=float(x),
            y_km=float(y),
            pickers=cfg.pickers_per_store,
        )
        for idx, (x, y) in enumerate(locations)
    )
    logger.debug("Created %d dark stores", len(stores))
    return stores


def create_skus(cfg: SimConfig = DEFAULT_CONFIG) -> tuple[SKU, ...]:
    """Build catalog SKUs with normalized Zipf popularity weights."""
    ranks = np.arange(1, cfg.num_skus + 1, dtype=float)
    raw_weights = 1.0 / np.power(ranks, cfg.zipf_alpha)
    probs = raw_weights / raw_weights.sum()
    skus = tuple(
        SKU(
            sku_id=idx,
            name=f"SKU-{idx + 1:03d}",
            popularity_weight=float(prob),
        )
        for idx, prob in enumerate(probs)
    )
    logger.debug("Created %d SKUs with Zipf alpha=%.2f", len(skus), cfg.zipf_alpha)
    return skus


def create_demand_curve(cfg: SimConfig = DEFAULT_CONFIG) -> tuple[DemandSlot, ...]:
    """Build the hourly baseline demand curve normalized to target_orders_per_day."""
    start_h = int(cfg.sim_start_hour)
    end_h = int(cfg.sim_end_hour)
    hours = list(range(start_h, end_h))

    weights: list[float] = []
    for hour in hours:
        weight = 1.0
        if cfg.lunch_peak_start_hour <= hour < cfg.lunch_peak_end_hour:
            weight *= cfg.lunch_peak_multiplier
        if cfg.evening_peak_start_hour <= hour < cfg.evening_peak_end_hour:
            weight *= cfg.evening_peak_multiplier
        weights.append(weight)

    total_weight = sum(weights)
    slots = tuple(
        DemandSlot(
            hour=hour,
            expected_orders=cfg.target_orders_per_day * (w / total_weight),
        )
        for hour, w in zip(hours, weights)
    )
    logger.debug("Created %d hourly demand slots", len(slots))
    return slots


def load_city_data(cfg: SimConfig = DEFAULT_CONFIG) -> CityData:
    """Create the full synthetic city data bundle (swappable for real JSON later)."""
    return CityData(
        stores=create_stores(cfg),
        skus=create_skus(cfg),
        demand_curve=create_demand_curve(cfg),
    )
