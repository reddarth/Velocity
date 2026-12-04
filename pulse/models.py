"""Shared data models and policy protocol for simulation and replay."""

from dataclasses import dataclass
from typing import Protocol

from pulse.generator import Order

VALID_RIDER_STATUSES = frozenset(
    {"idle", "to_store", "waiting", "delivering", "returning", "break", "offline"}
)


@dataclass(frozen=True)
class Assignment:
    """Action returned by a dispatch policy for one waiting order."""

    order_id: int
    store_id: int | None = None
    rider_id: int | None = None
    cancel: bool = False


@dataclass(frozen=True)
class StoreView:
    """Read-only store snapshot passed to policies."""

    store_id: int
    x_km: float
    y_km: float
    pickers: int
    stock: dict[int, int]
    queue_length: int
    picker_free_at_sec: tuple[float, ...]
    queued_pick_durations_sec: tuple[float, ...]


@dataclass(frozen=True)
class RiderView:
    """Read-only rider snapshot passed to policies."""

    rider_id: int
    home_store_id: int
    x_km: float
    y_km: float
    status: str


@dataclass(frozen=True)
class PendingOrderView:
    """Order whose store is already picking and awaits JIT rider commitment."""

    order: Order
    store_id: int
    pick_end_sec: float | None


@dataclass(frozen=True)
class DecisionState:
    """Read-only world state passed to policy.decide(state) on every pulse."""

    now_sec: float
    speed_factor: float
    stores: tuple[StoreView, ...]
    riders: tuple[RiderView, ...]
    waiting_orders: tuple[Order, ...]
    pending_rider_orders: tuple[PendingOrderView, ...] = ()


class Policy(Protocol):
    """Interface shared by Baseline and Pulse dispatch policies."""

    name: str

    def decide(self, state: DecisionState) -> list[Assignment]:
        """Return assignments or cancellations for waiting orders."""


@dataclass
class OrderLog:
    """Per-order lifecycle log produced by the simulation."""

    id: int
    created_at: float
    items: tuple[int, ...]
    customer_x: float
    customer_y: float
    store_id: int | None = None
    rider_id: int | None = None
    eta_shown: float | None = None
    assigned_at: float | None = None
    pick_start: float | None = None
    pick_end: float | None = None
    rider_arrive_store: float | None = None
    depart_store: float | None = None
    delivered_at: float | None = None
    on_time: bool = False
    cancelled: bool = False


@dataclass(frozen=True)
class RiderStepLog:
    """Per-step rider state for live replay."""

    step_sec: float
    rider_id: int
    x: float
    y: float
    status: str
    order_id: int | None


@dataclass(frozen=True)
class StoreStepLog:
    """Per-step store load and inventory alert snapshot for live replay."""

    step_sec: float
    store_id: int
    queue_length: int
    busy_pickers: int
    low_stock_sku_count: int


@dataclass(frozen=True)
class EventStepLog:
    """Per-step active scenario event flags."""

    step_sec: float
    rain_active: bool
    surge_active: bool
    shortage_active: bool


@dataclass(frozen=True)
class SimulationResult:
    """Complete immutable output from running one policy on a scenario."""

    policy_name: str
    seed: int
    order_logs: tuple[OrderLog, ...]
    rider_steps: tuple[RiderStepLog, ...]
    store_steps: tuple[StoreStepLog, ...]
    event_steps: tuple[EventStepLog, ...]
    total_distance_km: float
    total_active_rider_sec: float
    max_implied_speed_kmh: float
    decision_time_sec: float = 0.0
    pulse_count: int = 0
