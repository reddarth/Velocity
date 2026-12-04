"""Baseline dispatch policy: nearest store with stock + nearest idle rider."""

from collections import Counter
import logging

from pulse.config import DEFAULT_CONFIG, SimConfig
from pulse.models import Assignment, DecisionState, StoreView
from pulse.travel import road_distance_km

logger = logging.getLogger(__name__)


def _has_all_items(stock: dict[int, int], items: tuple[int, ...]) -> bool:
    """Check whether a store holds every item required by the order."""
    if len(set(items)) == len(items):
        return all(stock.get(sku_id, 0) >= 1 for sku_id in items)
    counts = Counter(items)
    return all(stock.get(sku_id, 0) >= qty for sku_id, qty in counts.items())


def _reserve_items(stock: dict[int, int], items: tuple[int, ...]) -> None:
    """Reserve items from a scratch stock map during one decision pulse."""
    for sku_id in items:
        stock[sku_id] -= 1


class BaselinePolicy:
    """Myopic baseline: per-order nearest eligible store + nearest idle rider."""

    name: str = "baseline"

    def __init__(self, cfg: SimConfig = DEFAULT_CONFIG) -> None:
        self.cfg = cfg

    def decide(self, state: DecisionState) -> list[Assignment]:
        """Assign each waiting order independently in FIFO arrival order."""
        scratch_stock: dict[int, dict[int, int]] = {
            store.store_id: dict(store.stock) for store in state.stores
        }
        store_by_id: dict[int, StoreView] = {s.store_id: s for s in state.stores}
        idle_riders = {
            r.rider_id: r for r in state.riders if r.status == "idle"
        }

        assignments: list[Assignment] = []
        for order in state.waiting_orders:
            eligible_stores = [
                store
                for store in state.stores
                if _has_all_items(scratch_stock[store.store_id], order.items)
            ]

            if not eligible_stores:
                assignments.append(Assignment(order_id=order.order_id, cancel=True))
                continue

            if not idle_riders:
                # Order waits for the first free rider on a subsequent pulse.
                continue

            cust_pt = (order.customer_x_km, order.customer_y_km)
            chosen_store = min(
                eligible_stores,
                key=lambda s: (
                    road_distance_km((s.x_km, s.y_km), cust_pt, self.cfg),
                    s.store_id,
                ),
            )

            store_pt = (
                store_by_id[chosen_store.store_id].x_km,
                store_by_id[chosen_store.store_id].y_km,
            )
            chosen_rider = min(
                idle_riders.values(),
                key=lambda r: (
                    road_distance_km((r.x_km, r.y_km), store_pt, self.cfg),
                    r.rider_id,
                ),
            )

            _reserve_items(scratch_stock[chosen_store.store_id], order.items)
            del idle_riders[chosen_rider.rider_id]
            assignments.append(
                Assignment(
                    order_id=order.order_id,
                    store_id=chosen_store.store_id,
                    rider_id=chosen_rider.rider_id,
                )
            )

        logger.debug("Baseline assigned/cancelled %d actions at t=%.0f", len(assignments), state.now_sec)
        return assignments
