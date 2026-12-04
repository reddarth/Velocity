"""Pulse Dispatch policy: joint store + Hungarian rider matching with JIT commit."""

from collections import Counter
import logging

import numpy as np
from scipy.optimize import linear_sum_assignment

from pulse.config import DEFAULT_CONFIG, SimConfig
from pulse.eta import estimate_store_queue_wait_seconds, pick_duration_seconds
from pulse.models import Assignment, DecisionState, StoreView
from pulse.travel import travel_time

logger = logging.getLogger(__name__)


def _has_all_items(stock: dict[int, int], items: tuple[int, ...]) -> bool:
    if len(set(items)) == len(items):
        return all(stock.get(sku_id, 0) >= 1 for sku_id in items)
    counts = Counter(items)
    return all(stock.get(sku_id, 0) >= qty for sku_id, qty in counts.items())


def _reserve_items(stock: dict[int, int], items: tuple[int, ...]) -> None:
    for sku_id in items:
        stock[sku_id] -= 1


def solve_assignment(cost_matrix: np.ndarray, infeasible_cost: float) -> list[tuple[int, int]]:
    """Solve rectangular min-cost matching and drop masked infeasible pairs."""
    if cost_matrix.size == 0:
        return []
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    return [
        (int(r), int(c))
        for r, c in zip(row_ind, col_ind)
        if cost_matrix[r, c] < infeasible_cost
    ]


class PulsePolicy:
    """Joint dark-store selection + Hungarian rider matching + JIT commitment."""

    name: str = "pulse"

    def __init__(self, cfg: SimConfig = DEFAULT_CONFIG) -> None:
        self.cfg = cfg

    def decide(self, state: DecisionState) -> list[Assignment]:
        """Batch-match waiting and JIT-pending orders with idle riders."""
        assignments: list[Assignment] = []
        scratch_stock = {s.store_id: dict(s.stock) for s in state.stores}

        # Build unified candidate list: pending JIT orders (store fixed) + feasible waiting orders.
        candidates: list[tuple[int, tuple[int, ...], float, float, float, int | None, float | None]] = []
        for pv in state.pending_rider_orders:
            o = pv.order
            candidates.append((o.order_id, o.items, o.created_at_sec, o.customer_x_km, o.customer_y_km, pv.store_id, pv.pick_end_sec))

        for o in state.waiting_orders:
            if not any(_has_all_items(scratch_stock[s.store_id], o.items) for s in state.stores):
                assignments.append(Assignment(order_id=o.order_id, cancel=True))
                continue
            candidates.append((o.order_id, o.items, o.created_at_sec, o.customer_x_km, o.customer_y_km, None, None))

        idle_riders = [r for r in state.riders if r.status == "idle"]
        if not candidates or not idle_riders:
            return assignments

        stores = state.stores
        num_orders = len(candidates)
        num_riders = len(idle_riders)
        num_stores = len(stores)
        store_idx_by_id = {s.store_id: idx for idx, s in enumerate(stores)}
        infeasible = self.cfg.pulse_infeasible_cost_sec
        sla_sec = self.cfg.sla_minutes * 60.0

        # Precompute rider -> store travel times (M x S) and store queue waits (S,).
        rider_to_store = np.zeros((num_riders, num_stores), dtype=float)
        for j, rider in enumerate(idle_riders):
            for s_idx, store in enumerate(stores):
                rider_to_store[j, s_idx] = travel_time(
                    (rider.x_km, rider.y_km), (store.x_km, store.y_km), state.speed_factor, self.cfg
                )

        store_queue_wait = np.array(
            [
                estimate_store_queue_wait_seconds(
                    s.picker_free_at_sec, s.queued_pick_durations_sec, state.now_sec
                )
                for s in stores
            ],
            dtype=float,
        )
        store_queue_len = np.array([float(s.queue_length) for s in stores], dtype=float)

        # Build per-(order, store) feasibility, remaining pick time, and store -> customer travel (N x S).
        feasible = np.zeros((num_orders, num_stores), dtype=bool)
        rem_pick = np.zeros((num_orders, num_stores), dtype=float)
        store_to_cust = np.zeros((num_orders, num_stores), dtype=float)
        queue_pen = np.zeros((num_orders, num_stores), dtype=float)
        elapsed = np.zeros(num_orders, dtype=float)

        for i, (_, items, created_at, cx, cy, fixed_sid, pick_end) in enumerate(candidates):
            elapsed[i] = max(0.0, state.now_sec - created_at)
            if fixed_sid is not None:
                s_idx = store_idx_by_id[fixed_sid]
                feasible[i, s_idx] = True
                rem_pick[i, s_idx] = (
                    max(0.0, pick_end - state.now_sec)
                    if pick_end is not None
                    else store_queue_wait[s_idx] + pick_duration_seconds(len(items), self.cfg)
                )
                s = stores[s_idx]
                store_to_cust[i, s_idx] = travel_time(
                    (s.x_km, s.y_km), (cx, cy), state.speed_factor, self.cfg
                )
            else:
                p_dur = pick_duration_seconds(len(items), self.cfg)
                for s_idx, s in enumerate(stores):
                    if _has_all_items(scratch_stock[s.store_id], items):
                        feasible[i, s_idx] = True
                        rem_pick[i, s_idx] = store_queue_wait[s_idx] + p_dur
                        store_to_cust[i, s_idx] = travel_time(
                            (s.x_km, s.y_km), (cx, cy), state.speed_factor, self.cfg
                        )
                        queue_pen[i, s_idx] = self.cfg.pulse_queue_balance_weight_sec * store_queue_len[s_idx]

        # Vectorized (N, M, S) ETA & cost evaluation, choosing best store per (order, rider).
        eta_3d = np.maximum(rider_to_store[None, :, :], rem_pick[:, None, :]) + store_to_cust[:, None, :]
        pred_total_3d = elapsed[:, None, None] + eta_3d
        sla_pen_3d = np.where(pred_total_3d > sla_sec, self.cfg.pulse_sla_penalty_sec, 0.0)
        cost_3d = np.where(feasible[:, None, :], eta_3d + sla_pen_3d + queue_pen[:, None, :], infeasible)

        best_store_idx = np.argmin(cost_3d, axis=2)
        cost_matrix = np.take_along_axis(cost_3d, best_store_idx[:, :, None], axis=2)[:, :, 0]

        matches = solve_assignment(cost_matrix, infeasible)
        for i, j in matches:
            s_idx = int(best_store_idx[i, j])
            oid, items, _, _, _, fixed_sid, _ = candidates[i]
            chosen_store: StoreView = stores[s_idx]

            if fixed_sid is None:
                # Guard against same-pulse multi-order depletion of the last SKU unit.
                if not _has_all_items(scratch_stock[chosen_store.store_id], items):
                    alt_stores = [
                        idx for idx in range(num_stores)
                        if feasible[i, idx] and _has_all_items(scratch_stock[stores[idx].store_id], items)
                    ]
                    if not alt_stores:
                        continue
                    s_idx = min(alt_stores, key=lambda idx: float(cost_3d[i, j, idx]))
                    chosen_store = stores[s_idx]
                _reserve_items(scratch_stock[chosen_store.store_id], items)

            r_to_s = float(rider_to_store[j, s_idx])
            r_pick = float(rem_pick[i, s_idx])
            commit_rider = r_to_s >= (r_pick - self.cfg.pulse_jit_buffer_sec)

            assignments.append(
                Assignment(
                    order_id=oid,
                    store_id=chosen_store.store_id,
                    rider_id=idle_riders[j].rider_id if commit_rider else None,
                )
            )

        logger.debug("Pulse emitted %d actions at t=%.0f", len(assignments), state.now_sec)
        return assignments
