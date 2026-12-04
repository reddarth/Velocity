"""Thin Streamlit dashboard for Pulse Dispatch simulation results and replay."""

import time

import pandas as pd
import streamlit as st

from pulse.baseline import BaselinePolicy
from pulse.config import DEFAULT_CONFIG
from pulse.data_source import create_stores
from pulse.engine import run_simulation
from pulse.generator import generate_scenario
from pulse.metrics import PolicyKPIs, compare, compute_kpis
from pulse.pulse_policy import PulsePolicy
from pulse.ui.charts import delivery_histogram, hourly_on_time_chart, order_journey_chart, store_queue_chart
from pulse.ui.live_map import (
    build_city_map,
    build_side_by_side_maps,
    extract_replay_data,
    late_orders_at_step,
    load_config_assumptions,
    step_live_summary,
)
from pulse.ui.theme import CUSTOM_CSS, format_clock

TABS = ["Results", "Live Operations", "Scenario Lab", "Assumptions"]


@st.cache_resource(show_spinner=False)
def run_cached_simulation(seed: int, surge: bool = True, rain: bool = True, shortage: bool = True):
    """Run Baseline and Pulse on identical scenario and cache logs + KPIs."""
    scenario = generate_scenario(
        seed=seed,
        cfg=DEFAULT_CONFIG,
        include_surge=surge,
        include_rain=rain,
        include_shortage=shortage,
    )
    base_res = run_simulation(scenario, BaselinePolicy(DEFAULT_CONFIG), DEFAULT_CONFIG)
    pulse_res = run_simulation(scenario, PulsePolicy(DEFAULT_CONFIG), DEFAULT_CONFIG)
    base_kpis = compute_kpis(base_res, DEFAULT_CONFIG)
    pulse_kpis = compute_kpis(pulse_res, DEFAULT_CONFIG)
    return (
        scenario.stores,
        base_res,
        pulse_res,
        base_kpis,
        pulse_kpis,
        extract_replay_data(base_res),
        extract_replay_data(pulse_res),
    )


def _kpi_card_html(label: str, base_val: str, pulse_val: str, pct: float | None, lower_is_better: bool) -> str:
    if pct is None:
        delta_html = "<span>n/a</span>"
    else:
        improved = (pct < 0) if lower_is_better else (pct > 0)
        arrow = "↓" if pct < 0 else "↑"
        cls = "pd-delta-good" if improved else "pd-delta-bad"
        delta_html = f'<span class="{cls}">{arrow} {pct:+.1f}%</span>'
    return (
        f'<div class="pd-kpi-card">'
        f'<div class="pd-kpi-label">{label}</div>'
        f'<div class="pd-kpi-main">{pulse_val}</div>'
        f'<div class="pd-kpi-sub"><span>Baseline: {base_val}</span>{delta_html}</div>'
        f'</div>'
    )


def _style_table_row(row: pd.Series) -> list[str]:
    if row["Outcome"] == "Improved":
        cell = "background-color: #F0FDFA; color: #0F766E; font-weight: 600;"
    elif row["Outcome"] == "Worse":
        cell = "background-color: #FEF2F2; color: #DC2626; font-weight: 600;"
    else:
        cell = "color: #475569;"
    return ["", "", "", cell, cell]


def _render_header(seed: int, total_orders: int, demo_mode: bool) -> None:
    chips = (
        f'<span class="pd-chip">Seed {seed}</span>'
        f'<span class="pd-chip">3 Stores / 30 Riders</span>'
        f'<span class="pd-chip">{total_orders} Orders</span>'
        f'<span class="pd-chip">SLA {DEFAULT_CONFIG.sla_minutes:.0f} min</span>'
        f'<span class="pd-chip-tag">Synthetic simulation</span>'
    )
    if demo_mode:
        chips += '<span class="pd-chip-tag">Demo mode</span>'
    st.markdown(
        f'<div class="pd-header">'
        f'<div><div class="pd-title">PULSE DISPATCH</div>'
        f'<div class="pd-subtitle">Joint dark-store selection and rider matching (simulation results)</div></div>'
        f'<div class="pd-chips">{chips}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def _render_results_tab(base_kpis: PolicyKPIs, pulse_kpis: PolicyKPIs, base_dfs: tuple, pulse_dfs: tuple) -> None:
    comp_map = {c.key: c for c in compare(base_kpis, pulse_kpis)}
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(_kpi_card_html("Avg Delivery Time", f"{base_kpis.avg_delivery_min:.2f}m", f"{pulse_kpis.avg_delivery_min:.2f}m", comp_map["avg_delivery_min"].pct_change, True), unsafe_allow_html=True)
    c2.markdown(_kpi_card_html("On-Time Rate", f"{base_kpis.on_time_pct:.1f}%", f"{pulse_kpis.on_time_pct:.1f}%", comp_map["on_time_pct"].pct_change, False), unsafe_allow_html=True)
    c3.markdown(_kpi_card_html("Avg Rider Store Wait", f"{base_kpis.avg_rider_wait_min:.2f}m", f"{pulse_kpis.avg_rider_wait_min:.2f}m", comp_map["avg_rider_wait_min"].pct_change, True), unsafe_allow_html=True)
    c4.markdown(_kpi_card_html("Store Queue Imbalance", f"{base_kpis.store_queue_imbalance:.2f}", f"{pulse_kpis.store_queue_imbalance:.2f}", comp_map["store_queue_imbalance"].pct_change, True), unsafe_allow_html=True)

    wait_c = comp_map["avg_rider_wait_min"]
    imb_c = comp_map["store_queue_imbalance"]
    deliv_c = comp_map["delivered_orders"]
    cost_c = comp_map["cost_per_order_inr"]
    st.markdown(
        f'<div class="pd-box"><strong>Why it improved (from simulation logs):</strong> '
        f'Rider wait at store moved from {wait_c.baseline:.2f}m to {wait_c.pulse:.2f}m ({wait_c.pct_change:+.1f}%), '
        f'store queue imbalance is {imb_c.baseline:.3f} vs {imb_c.pulse:.3f} ({imb_c.pct_change:+.1f}%), '
        f'delivered orders increased from {int(deliv_c.baseline)} to {int(deliv_c.pulse)} ({deliv_c.pct_change:+.1f}%), '
        f'and cost per order fell from INR {cost_c.baseline:.2f} to INR {cost_c.pulse:.2f} ({cost_c.pct_change:+.1f}%).</div>',
        unsafe_allow_html=True,
    )

    rows = [
        {
            "Metric": c.metric,
            "Baseline": round(c.baseline, 2),
            "Pulse": round(c.pulse, 2),
            "% Change": "n/a" if c.pct_change is None else f"{c.pct_change:+.1f}%",
            "Outcome": "-" if c.better is None else ("Improved" if c.better else "Worse"),
        }
        for c in compare(base_kpis, pulse_kpis)
    ]
    st.dataframe(pd.DataFrame(rows).style.apply(_style_table_row, axis=1), use_container_width=True, hide_index=True)

    st.plotly_chart(hourly_on_time_chart(base_kpis, pulse_kpis, DEFAULT_CONFIG), use_container_width=True)
    col_l, col_r = st.columns(2)
    with col_l:
        st.plotly_chart(store_queue_chart(base_dfs[2], pulse_dfs[2]), use_container_width=True)
    with col_r:
        st.plotly_chart(delivery_histogram(base_dfs[0], pulse_dfs[0], DEFAULT_CONFIG), use_container_width=True)


def _render_live_tab(stores, base_res, pulse_res, base_dfs: tuple, pulse_dfs: tuple) -> None:
    steps = sorted(base_dfs[3]["step_sec"].unique().tolist())
    if not steps:
        st.warning("No replay steps recorded.")
        return

    st.session_state.setdefault("live_step_idx", 0)
    st.session_state.setdefault("live_playing", False)

    ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([2.2, 1.0, 1.2, 3.0])
    mode_options = ["Baseline", "Pulse", "Side-by-side"]
    default_mode = st.session_state.get("live_mode", "Side-by-side")
    mode = ctrl1.radio("View", mode_options, index=mode_options.index(default_mode), horizontal=True)
    st.session_state["live_mode"] = mode

    if ctrl2.button("Pause" if st.session_state["live_playing"] else "Play", use_container_width=True):
        st.session_state["live_playing"] = not st.session_state["live_playing"]
        st.rerun()

    speed = ctrl3.selectbox("Speed", [1, 10, 60], index=1, format_func=lambda s: f"{s}x")
    idx = ctrl4.select_slider(
        "Simulation Clock",
        options=list(range(len(steps))),
        value=min(st.session_state["live_step_idx"], len(steps) - 1),
        format_func=lambda i: format_clock(steps[i]),
    )
    st.session_state["live_step_idx"] = idx
    step_sec = float(steps[idx])

    ev_row = base_dfs[3][base_dfs[3]["step_sec"] == step_sec].iloc[0]
    active_tags = [
        name for name, flag in (("Rain x0.65", ev_row["rain_active"]), ("Surge 1.8x", ev_row["surge_active"]), ("Rider Shortage", ev_row["shortage_active"]))
        if bool(flag)
    ]
    st.caption(f"Clock: {format_clock(step_sec)} | Active events: {', '.join(active_tags) if active_tags else 'None'}")

    b_live = step_live_summary(base_dfs[0], base_dfs[2], step_sec, DEFAULT_CONFIG)
    p_live = step_live_summary(pulse_dfs[0], pulse_dfs[2], step_sec, DEFAULT_CONFIG)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Delivered by Clock", f"{int(p_live['delivered_count'])}", f"{int(p_live['delivered_count'] - b_live['delivered_count']):+d} vs Baseline")
    m2.metric("On-Time So Far", f"{p_live['on_time_pct']:.1f}%", f"{p_live['on_time_pct'] - b_live['on_time_pct']:+.1f} pp")
    m3.metric("Active Late Orders", f"{int(p_live['late_active_count'])}", f"{int(p_live['late_active_count'] - b_live['late_active_count']):+d}", delta_color="inverse")
    m4.metric("Avg Store Queue", f"{p_live['avg_store_queue']:.1f}", f"{p_live['avg_store_queue'] - b_live['avg_store_queue']:+.1f}", delta_color="inverse")

    if mode == "Baseline":
        st.plotly_chart(build_city_map(stores, base_dfs[0], base_dfs[1], base_dfs[2], step_sec, "Baseline", DEFAULT_CONFIG), use_container_width=True)
    elif mode == "Pulse":
        st.plotly_chart(build_city_map(stores, pulse_dfs[0], pulse_dfs[1], pulse_dfs[2], step_sec, "Pulse", DEFAULT_CONFIG), use_container_width=True)
    else:
        st.plotly_chart(build_side_by_side_maps(stores, base_dfs[:3], pulse_dfs[:3], step_sec, DEFAULT_CONFIG), use_container_width=True)

    col_late, col_journey = st.columns([1.0, 1.2])
    with col_late:
        st.markdown("**Active Late Orders (> SLA)**")
        late_src = base_dfs[0] if mode == "Baseline" else pulse_dfs[0]
        late_df = late_orders_at_step(late_src, step_sec, DEFAULT_CONFIG)
        if late_df.empty:
            st.info("No active late orders at this timestamp.")
        else:
            st.dataframe(late_df[["id", "store_id", "elapsed_min"]].head(12).round(1), use_container_width=True, hide_index=True)

    with col_journey:
        st.markdown("**Order Journey Timeline**")
        order_ids = [o.id for o in pulse_res.order_logs[:200]]
        selected_id = st.selectbox("Select Order ID", order_ids, index=0)
        b_map = {o.id: o for o in base_res.order_logs}
        p_map = {o.id: o for o in pulse_res.order_logs}
        st.plotly_chart(order_journey_chart(b_map[selected_id], p_map[selected_id]), use_container_width=True)

    if st.session_state["live_playing"]:
        step_inc = 1 if speed == 1 else (5 if speed == 10 else 20)
        if idx + step_inc < len(steps):
            st.session_state["live_step_idx"] = idx + step_inc
            time.sleep(0.45)
            st.rerun()
        else:
            st.session_state["live_playing"] = False


def _render_scenario_lab(seed: int) -> None:
    st.markdown("**Stress Test & Live Disruption Injection**")
    c1, c2, c3, c4 = st.columns([1, 1, 1, 1.2])
    surge_on = c1.checkbox("Surge 1.8x (19:00-20:00)", value=True)
    rain_on = c2.checkbox("Rain x0.65 (17:00-18:30)", value=True)
    shortage_on = c3.checkbox("8 Riders Offline (13:00-15:00)", value=True)
    if c4.button("Run Scenario Lab", type="primary", use_container_width=True) or "lab_state" not in st.session_state:
        st.session_state["lab_state"] = (seed, surge_on, rain_on, shortage_on)

    s_seed, s_surge, s_rain, s_short = st.session_state["lab_state"]
    with st.spinner("Running scenario comparison..."):
        _, _, _, bk, pk, _, _ = run_cached_simulation(s_seed, s_surge, s_rain, s_short)
    rows = [
        {"Metric": c.metric, "Baseline": round(c.baseline, 2), "Pulse": round(c.pulse, 2), "% Change": "n/a" if c.pct_change is None else f"{c.pct_change:+.1f}%", "Outcome": "-" if c.better is None else ("Improved" if c.better else "Worse")}
        for c in compare(bk, pk)
    ]
    st.dataframe(pd.DataFrame(rows).style.apply(_style_table_row, axis=1), use_container_width=True, hide_index=True)


def main() -> None:
    st.set_page_config(page_title="Pulse Dispatch", layout="wide")
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    demo_param = st.query_params.get("demo") == "1"
    with st.sidebar:
        demo_mode = st.toggle("Demo mode", value=demo_param)
        if demo_mode:
            seed_val = DEFAULT_CONFIG.default_seed
            st.session_state["active_seed"] = seed_val
            if not st.session_state.get("demo_initialized"):
                st.session_state["active_tab"] = "Live Operations"
                st.session_state["live_mode"] = "Side-by-side"
                target_19h = int((19.0 - DEFAULT_CONFIG.sim_start_hour) * 3600 / DEFAULT_CONFIG.time_step_seconds) - 1
                st.session_state["live_step_idx"] = max(0, target_19h)
                st.session_state["demo_initialized"] = True
        else:
            st.session_state["demo_initialized"] = False
            seed_val = int(st.number_input("Seed", min_value=0, max_value=100000, value=DEFAULT_CONFIG.default_seed, step=1))
            if st.button("Run both policies", type="primary", use_container_width=True):
                st.session_state["active_seed"] = seed_val
            st.session_state.setdefault("active_seed", seed_val)

    active_seed = int(st.session_state["active_seed"])
    try:
        with st.spinner(f"Loading simulation results for seed {active_seed}..."):
            stores, base_res, pulse_res, base_kpis, pulse_kpis, base_dfs, pulse_dfs = run_cached_simulation(active_seed)
    except Exception as exc:
        st.error(f"Simulation failed to load for seed {active_seed}: {exc}")
        return

    _render_header(active_seed, base_kpis.total_orders, demo_mode)

    st.session_state.setdefault("active_tab", "Results")
    selected_tab = st.radio("Navigation", TABS, index=TABS.index(st.session_state["active_tab"]), horizontal=True, label_visibility="collapsed")
    st.session_state["active_tab"] = selected_tab

    if selected_tab == "Results":
        _render_results_tab(base_kpis, pulse_kpis, base_dfs, pulse_dfs)
    elif selected_tab == "Live Operations":
        _render_live_tab(stores or create_stores(DEFAULT_CONFIG), base_res, pulse_res, base_dfs, pulse_dfs)
    elif selected_tab == "Scenario Lab":
        _render_scenario_lab(active_seed)
    else:
        st.markdown("**Simulation Parameters & Assumptions (`pulse/config.py`)**")
        st.dataframe(load_config_assumptions(), use_container_width=True, hide_index=True)

    st.divider()
    st.caption("Synthetic simulation. Results depend on stated assumptions and do not by themselves prove real-world performance.")


if __name__ == "__main__":
    main()
