"""ETA calculation helpers following the published delivery-time breakdown."""

import heapq
import logging

from pulse.config import DEFAULT_CONFIG, SimConfig

logger = logging.getLogger(__name__)


def pick_duration_seconds(
    num_items: int,
    cfg: SimConfig = DEFAULT_CONFIG,
) -> float:
    """Return store packing duration in seconds: base + per-item pick time."""
    if num_items <= 0:
        raise ValueError(f"num_items must be positive, got {num_items}")
    return cfg.pick_base_seconds + cfg.pick_seconds_per_item * num_items


def estimate_store_queue_wait_seconds(
    picker_free_at_sec: tuple[float, ...],
    queued_pick_durations_sec: tuple[float, ...],
    now_sec: float,
) -> float:
    """Return expected FIFO queue wait in seconds before a new order starts picking."""
    if not picker_free_at_sec:
        raise ValueError("Store must have at least one picker")

    heap = [max(t, now_sec) for t in picker_free_at_sec]
    heapq.heapify(heap)

    for duration in queued_pick_durations_sec:
        earliest = heapq.heappop(heap)
        heapq.heappush(heap, earliest + duration)

    next_start = heap[0]
    return max(0.0, next_start - now_sec)


def estimate_eta_seconds(
    rider_to_store_sec: float,
    store_queue_wait_sec: float,
    pick_time_sec: float,
    store_to_customer_sec: float,
) -> float:
    """Compute ETA = max(rider_to_store, store_queue_wait + pick_time) + store_to_customer."""
    ready_sec = max(rider_to_store_sec, store_queue_wait_sec + pick_time_sec)
    return ready_sec + store_to_customer_sec
