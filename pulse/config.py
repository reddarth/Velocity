"""All simulation parameters and explicit assumptions for Pulse Dispatch."""

from dataclasses import dataclass


@dataclass(frozen=True)
class SimConfig:
    """Immutable configuration holding every simulation input and assumption."""

    # Reproducibility & clock
    default_seed: int = 42  # ASSUMPTION: Fixed default RNG seed so judges and tests get identical runs.
    sim_start_hour: float = 8.0  # ASSUMPTION: Dark stores open at 08:00 local time.
    sim_end_hour: float = 24.0  # ASSUMPTION: Dark stores close at 24:00 (16-hour operating day).
    time_step_seconds: int = 30  # ASSUMPTION: 30-second dispatch pulse aligns with packing lead time.

    # City & dark stores
    zone_width_km: float = 8.0  # ASSUMPTION: Synthetic service zone spans 8 km east-west.
    zone_height_km: float = 8.0  # ASSUMPTION: Synthetic service zone spans 8 km north-south.
    num_stores: int = 3  # ASSUMPTION: Three dark stores cover the 8x8 km city zone.
    store_locations_km: tuple[tuple[float, float], ...] = (
        (2.0, 2.5),
        (6.0, 2.5),
        (4.0, 6.0),
    )  # ASSUMPTION: Fixed spread-out store coordinates inside the 8x8 km zone avoid overlap.
    detour_factor: float = 1.3  # ASSUMPTION: Road distance averages 1.3x straight-line Euclidean distance.

    # Fleet & speed limits
    num_riders: int = 30  # ASSUMPTION: Total active fleet of 30 riders across the city.
    riders_per_store: int = 10  # ASSUMPTION: Fleet starts balanced with 10 riders stationed per store.
    rider_speed_kmh: float = 20.0  # ASSUMPTION: Typical urban two-wheeler cruise speed is 20 km/h.
    max_rider_speed_kmh: float = 25.0  # ASSUMPTION: Safety speed cap is 25 km/h; riders never exceed it.

    # Catalog & inventory
    num_skus: int = 200  # ASSUMPTION: Core quick-commerce catalog of 200 distinct SKUs.
    zipf_alpha: float = 1.1  # ASSUMPTION: Zipf exponent models heavy head demand for top grocery items.
    sku_missing_rate: float = 0.10  # ASSUMPTION: Roughly 10% of SKUs are out of stock per store at a time.
    sku_stock_min_units: int = 15  # ASSUMPTION: Minimum initial/restock shelf units for an in-stock SKU.
    sku_stock_max_units: int = 60  # ASSUMPTION: Maximum initial/restock shelf units for a high-demand SKU.
    low_stock_threshold_units: int = 5  # ASSUMPTION: Store SKUs at or below 5 units count as low stock in replay metrics.
    restock_interval_hours: float = 3.0  # ASSUMPTION: Stores receive inventory replenishment every 3 hours.

    # Demand & baskets
    target_orders_per_day: int = 2500  # ASSUMPTION: Medium-sized 3-store city handles ~2,500 orders/day.
    lunch_peak_start_hour: float = 12.0  # ASSUMPTION: Lunch demand peak begins at 12:00.
    lunch_peak_end_hour: float = 14.0  # ASSUMPTION: Lunch demand peak tapers off at 14:00.
    lunch_peak_multiplier: float = 1.6  # ASSUMPTION: Lunch hour order rate is 1.6x off-peak baseline.
    evening_peak_start_hour: float = 18.0  # ASSUMPTION: Evening grocery peak begins at 18:00.
    evening_peak_end_hour: float = 21.0  # ASSUMPTION: Evening grocery peak tapers off at 21:00.
    evening_peak_multiplier: float = 2.0  # ASSUMPTION: Evening peak order rate is 2.0x off-peak baseline.
    min_basket_items: int = 1  # ASSUMPTION: Every order has at least 1 item.
    max_basket_items: int = 6  # ASSUMPTION: Quick-commerce baskets range from 1 to 6 items.

    # SLA & store packing
    sla_minutes: float = 15.0  # ASSUMPTION: Customer delivery promise (SLA) is 15 minutes from order time.
    pickers_per_store: int = 2  # ASSUMPTION: Each dark store staffs 2 dedicated order pickers.
    pick_base_seconds: float = 60.0  # ASSUMPTION: Fixed 60s order staging and handoff overhead per order.
    pick_seconds_per_item: float = 15.0  # ASSUMPTION: Picker takes 15s per basket item to collect and scan.

    # Disruptions & rider welfare
    surge_start_hour: float = 19.0  # ASSUMPTION: Flash demand surge window starts at 19:00.
    surge_end_hour: float = 20.0  # ASSUMPTION: Flash demand surge window ends at 20:00.
    surge_multiplier: float = 1.8  # ASSUMPTION: Surge multiplies incoming order rate by 1.8x.
    rain_start_hour: float = 17.0  # ASSUMPTION: Evening rain spell starts at 17:00.
    rain_end_hour: float = 18.5  # ASSUMPTION: Evening rain spell clears at 18:30.
    rain_speed_multiplier: float = 0.65  # ASSUMPTION: Rain slows rider road speed to 0.65x normal speed.
    shortage_start_hour: float = 13.0  # ASSUMPTION: Afternoon rider shift dip starts at 13:00.
    shortage_end_hour: float = 15.0  # ASSUMPTION: Afternoon rider shift dip ends at 15:00.
    riders_offline_count: int = 8  # ASSUMPTION: 8 riders go offline during the 13:00-15:00 shortage window.
    break_duration_minutes: float = 15.0  # ASSUMPTION: Mandatory rider rest break lasts 15 minutes.
    active_hours_before_break: float = 3.0  # ASSUMPTION: Riders take a break after 3 hours of active duty.

    # Operating costs (INR)
    cost_per_rider_hour_inr: float = 120.0  # ASSUMPTION: Typical Indian gig-rider base payout is ₹120/active hr.
    cost_per_km_inr: float = 6.0  # ASSUMPTION: Two-wheeler fuel and distance incentive is ₹6/km.

    # Pulse dispatch optimization weights
    pulse_queue_balance_weight_sec: float = 30.0  # ASSUMPTION: Each queued order at a store adds 30s penalty to spread picker load.
    pulse_sla_penalty_sec: float = 600.0  # ASSUMPTION: Large 600s penalty discourages assignments predicted to breach the 15-min SLA.
    pulse_jit_buffer_sec: float = 30.0  # ASSUMPTION: Commit rider when rider-to-store travel >= remaining pick time minus 30s.
    pulse_infeasible_cost_sec: float = 1e9  # ASSUMPTION: Sentinel cost masks infeasible (order, rider) pairs in linear_sum_assignment.


DEFAULT_CONFIG = SimConfig()  # ASSUMPTION: Single shared default configuration instance across modules.
