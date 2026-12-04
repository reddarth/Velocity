"""Thin Streamlit dashboard for PULSE DISPATCH."""

from pathlib import Path
import time

import pandas as pd
import streamlit as st

from pulse.baseline import BaselinePolicy
from pulse.config import DEFAULT_CONFIG
from pulse.engine import run_simulation
from pulse.generator import generate_scenario
from pulse.metrics import PolicyKPIs, compare, compute_kpis, save_outputs
from pulse.pulse_policy import PulsePolicy
from pulse.ui.charts import (
    delivery_histogram,
    hourly_on_time_chart,
    order_journey_chart,
    store_queue_chart,
)
from pulse.ui.live_map import (
    build_city_map,
    build_side_by_side_maps,
    extract_replay_data,
    late_orders_at_step,
    load_config_assumptions,
    step_live_summary,
)
from pulse.ui.loader import load_initial_bundle
from pulse.ui.theme import CUSTOM_CSS, format_clock
from pulse.ui.views import (
    build_config,
    comparison_dataframe,
    header_html,
    history_entry,
    kpi_card_html,
    style_comparison_row,
    why_improved_html,
)

NAV_PAGES = ["Command Center", "Live Operations", "Simulation Lab", "Experiment History", "Assumptions"]
OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"


@st.cache_resource(show_spinner=False)
def run_backend_simulation(seed: int, surge: bool, rain: bool, shortage: bool, sla_min: float):
    """Run real Baseline and Pulse simulations on identical scenario and cache."""
    cfg = build_config(sla_min)
    scenario = generate_scenario(
        seed=seed, cfg=cfg, include_surge=surge, include_rain=rain, include_shortage=shortage
    )
    base_res = run_simulation(scenario, BaselinePolicy(cfg), cfg)
    pulse_res = run_simulation(scenario, PulsePolicy(cfg), cfg)
    if surge and rain and shortage and abs(sla_min - DEFAULT_CONFIG.sla_minutes) < 1e-9:
        save_outputs(base_res, OUTPUTS_DIR)
        save_outputs(pulse_res, OUTPUTS_DIR)
    return {
        "source": "Live backend run",
        "seed": seed,
        "surge": surge,
        "rain": rain,
        "shortage": shortage,
        "sla_min": sla_min,
        "cfg": cfg,
        "stores": scenario.stores,
        "base_res": base_res,
        "pulse_res": pulse_res,
        "base_kpis": compute_kpis(base_res, cfg),
        "pulse_kpis": compute_kpis(pulse_res, cfg),
        "base_dfs": extract_replay_data(base_res),
        "pulse_dfs": extract_replay_data(pulse_res),
    }


def _record_history(bundle: dict) -> None:
    history = st.session_state.setdefault("experiment_history", [])
    entry = history_entry(
        bundle["source"], bundle["seed"], bundle["surge"], bundle["rain"],
        bundle["shortage"], bundle["sla_min"], bundle["base_kpis"], bundle["pulse_kpis"],
    )
    sig = (entry["Source"], entry["Seed"], entry["SLA (m)"], entry["Events"])
    if not history or (history[-1]["Source"], history[-1]["Seed"], history[-1]["SLA (m)"], history[-1]["Events"]) != sig:
        history.append(entry)


def _render_command_center(bundle: dict) -> None:
    base_kpis: PolicyKPIs = bundle["base_kpis"]
    pulse_kpis: PolicyKPIs = bundle["pulse_kpis"]
    base_dfs, pulse_dfs, cfg = bundle["base_dfs"], bundle["pulse_dfs"], bundle["cfg"]
    comp_map = {c.key: c for c in compare(base_kpis, pulse_kpis)}

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(kpi_card_html("Avg Delivery Time", f"{base_kpis.avg_delivery_min:.2f}m", f"{pulse_kpis.avg_delivery_min:.2f}m", comp_map["avg_delivery_min"].pct_change, True), unsafe_allow_html=True)
    c2.markdown(kpi_card_html("On-Time Rate", f"{base_kpis.on_time_pct:.1f}%", f"{pulse_kpis.on_time_pct:.1f}%", comp_map["on_time_pct"].pct_change, False), unsafe_allow_html=True)
    c3.markdown(kpi_card_html("Avg Rider Store Wait", f"{base_kpis.avg_rider_wait_min:.2f}m", f"{pulse_kpis.avg_rider_wait_min:.2f}m", comp_map["avg_rider_wait_min"].pct_change, True), unsafe_allow_html=True)
    c4.markdown(kpi_card_html("Store Queue Imbalance", f"{base_kpis.store_queue_imbalance:.2f}", f"{pulse_kpis.store_queue_imbalance:.2f}", comp_map["store_queue_imbalance"].pct_change, True), unsafe_allow_html=True)

    st.markdown(why_improved_html(comp_map), unsafe_allow_html=True)

    st.subheader("Baseline vs PULSE Policy Comparison")
    comp_df = comparison_dataframe(base_kpis, pulse_kpis)
    st.dataframe(comp_df.style.apply(style_comparison_row, axis=1, subset=["% Change", "Outcome"]), use_container_width=True, hide_index=True)

    st.plotly_chart(hourly_on_time_chart(base_kpis, pulse_kpis, cfg), use_container_width=True)
    col_l, col_r = st.columns(2)
    with col_l:
        st.plotly_chart(store_queue_chart(base_dfs[2], pulse_dfs[2]), use_container_width=True)
    with col_r:
        st.plotly_chart(delivery_histogram(base_dfs[0], pulse_dfs[0], cfg), use_container_width=True)


def _render_live_operations(bundle: dict) -> None:
    stores, cfg = bundle["stores"], bundle["cfg"]
    base_res, pulse_res = bundle["base_res"], bundle["pulse_res"]
    base_dfs, pulse_dfs = bundle["base_dfs"], bundle["pulse_dfs"]
    steps = sorted(base_dfs[3]["step_sec"].unique().tolist())
    if not steps:
        st.warning("No replay steps recorded for this run.")
        return

    st.session_state.setdefault("live_step_idx", 0)
    st.session_state.setdefault("live_playing", False)
    ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([2.2, 1.0, 1.2, 3.0])
    mode_options = ["Baseline", "Pulse", "Side-by-side"]
    mode = ctrl1.radio("Policy View", mode_options, index=mode_options.index(st.session_state.get("live_mode", "Side-by-side")), horizontal=True)
    st.session_state["live_mode"] = mode

    if ctrl2.button("Pause" if st.session_state["live_playing"] else "Play", use_container_width=True):
        st.session_state["live_playing"] = not st.session_state["live_playing"]
        st.rerun()

    speed = ctrl3.selectbox("Speed", [1, 10, 60], index=1, format_func=lambda s: f"{s}x")
    idx = ctrl4.select_slider("Simulation Clock", options=list(range(len(steps))), value=min(st.session_state["live_step_idx"], len(steps) - 1), format_func=lambda i: format_clock(steps[i]))
    st.session_state["live_step_idx"] = idx
    step_sec = float(steps[idx])

    ev_row = base_dfs[3][base_dfs[3]["step_sec"] == step_sec].iloc[0]
    active_tags = [n for n, f in (("Rain x0.65", ev_row["rain_active"]), ("Surge 1.8x", ev_row["surge_active"]), ("Rider Shortage", ev_row["shortage_active"])) if bool(f)]
    st.caption(f"Clock: {format_clock(step_sec)} | Active events: {', '.join(active_tags) if active_tags else 'None'}")

    b_live = step_live_summary(base_dfs[0], base_dfs[2], step_sec, cfg)
    p_live = step_live_summary(pulse_dfs[0], pulse_dfs[2], step_sec, cfg)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Delivered by Clock", f"{int(p_live['delivered_count'])}", f"{int(p_live['delivered_count'] - b_live['delivered_count']):+d} vs Baseline")
    m2.metric("On-Time So Far", f"{p_live['on_time_pct']:.1f}%", f"{p_live['on_time_pct'] - b_live['on_time_pct']:+.1f} pp")
    m3.metric("Active Late Orders", f"{int(p_live['late_active_count'])}", f"{int(p_live['late_active_count'] - b_live['late_active_count']):+d}", delta_color="inverse")
    m4.metric("Avg Store Queue", f"{p_live['avg_store_queue']:.1f}", f"{p_live['avg_store_queue'] - b_live['avg_store_queue']:+.1f}", delta_color="inverse")

    if mode == "Baseline":
        st.plotly_chart(build_city_map(stores, *base_dfs[:3], step_sec, "Baseline", cfg), use_container_width=True)
    elif mode == "Pulse":
        st.plotly_chart(build_city_map(stores, *pulse_dfs[:3], step_sec, "Pulse", cfg), use_container_width=True)
    else:
        st.plotly_chart(build_side_by_side_maps(stores, base_dfs[:3], pulse_dfs[:3], step_sec, cfg), use_container_width=True)

    col_late, col_journey = st.columns([1.0, 1.2])
    with col_late:
        st.markdown("**Active Late Orders (> SLA)**")
        late_df = late_orders_at_step(base_dfs[0] if mode == "Baseline" else pulse_dfs[0], step_sec, cfg)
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
        st.session_state["live_playing"] = False


def _render_simulation_lab(seed: int, surge: bool, rain: bool, shortage: bool, sla_min: float) -> None:
    st.subheader("Simulation Lab — Stress Test & Live Disruption Injection")
    st.caption("Configure disruptions and run the Python simulation engine for both policies.")
    c1, c2, c3, c4, c5 = st.columns([1, 1, 1, 1, 1.2])
    l_seed = int(c1.number_input("Lab Seed", min_value=0, max_value=100000, value=seed, step=1))
    l_sla = float(c2.slider("Lab SLA (min)", min_value=10, max_value=30, value=int(sla_min)))
    l_surge = c3.checkbox("Surge 1.8x (19-20h)", value=surge)
    l_rain = c4.checkbox("Rain x0.65 (17-18:30)", value=rain)
    l_short = c4.checkbox("8 Riders Offline (13-15h)", value=shortage)

    if c5.button("Run Simulation Lab", type="primary", use_container_width=True):
        with st.spinner(f"Executing Baseline & Pulse for seed {l_seed}..."):
            new_bundle = run_backend_simulation(l_seed, l_surge, l_rain, l_short, l_sla)
            st.session_state["active_bundle"] = new_bundle
            _record_history(new_bundle)

    active = st.session_state.get("active_bundle")
    if active is None:
        st.info("No simulation run loaded yet. Click Run Simulation Lab above to run Baseline and Pulse.")
        return
    comp_df = comparison_dataframe(active["base_kpis"], active["pulse_kpis"])
    st.dataframe(comp_df.style.apply(style_comparison_row, axis=1, subset=["% Change", "Outcome"]), use_container_width=True, hide_index=True)


def main() -> None:
    st.set_page_config(page_title="PULSE DISPATCH", layout="wide")
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    if "active_bundle" not in st.session_state:
        initial = load_initial_bundle(OUTPUTS_DIR)
        st.session_state["active_bundle"] = initial
        if initial is not None:
            _record_history(initial)

    demo_param = st.query_params.get("demo") == "1"
    with st.sidebar:
        st.markdown("### PULSE DISPATCH")
        demo_mode = st.toggle("Demo mode", value=demo_param)
        if demo_mode:
            if not st.session_state.get("demo_initialized"):
                st.session_state["nav_page"] = "Live Operations"
                st.session_state["live_mode"] = "Side-by-side"
                target_19h = int((19.0 - DEFAULT_CONFIG.sim_start_hour) * 3600 / DEFAULT_CONFIG.time_step_seconds) - 1
                st.session_state["live_step_idx"] = max(0, target_19h)
                st.session_state["demo_initialized"] = True
            page = st.radio("Navigation", NAV_PAGES, index=NAV_PAGES.index(st.session_state.get("nav_page", "Live Operations")))
            st.session_state["nav_page"] = page
            seed_val, sla_val, surge_on, rain_on, shortage_on = DEFAULT_CONFIG.default_seed, DEFAULT_CONFIG.sla_minutes, True, True, True
        else:
            st.session_state["demo_initialized"] = False
            page = st.radio("Navigation", NAV_PAGES, index=NAV_PAGES.index(st.session_state.get("nav_page", "Command Center")))
            st.session_state["nav_page"] = page
            st.divider()
            st.markdown("#### Simulation Controls")
            seed_val = int(st.number_input("Seed", min_value=0, max_value=100000, value=DEFAULT_CONFIG.default_seed, step=1))
            sla_val = float(st.slider("SLA Target (min)", min_value=10, max_value=30, value=int(DEFAULT_CONFIG.sla_minutes)))
            surge_on = st.checkbox("Surge 1.8x (19:00-20:00)", value=True)
            rain_on = st.checkbox("Rain x0.65 (17:00-18:30)", value=True)
            shortage_on = st.checkbox("Rider Shortage -8 (13:00-15:00)", value=True)
            if st.button("Run Simulation", type="primary", use_container_width=True):
                try:
                    with st.spinner(f"Running Baseline & Pulse simulation for seed {seed_val}..."):
                        bundle = run_backend_simulation(seed_val, surge_on, rain_on, shortage_on, sla_val)
                        st.session_state["active_bundle"] = bundle
                        _record_history(bundle)
                except Exception as exc:
                    st.error(f"Simulation execution failed: {exc}")

    bundle = st.session_state.get("active_bundle")
    if demo_mode and bundle is None:
        with st.spinner("Preloading Demo mode simulation (seed 42)..."):
            bundle = run_backend_simulation(DEFAULT_CONFIG.default_seed, True, True, True, DEFAULT_CONFIG.sla_minutes)
            st.session_state["active_bundle"] = bundle
            _record_history(bundle)

    st.markdown(header_html(bundle, demo_mode), unsafe_allow_html=True)

    if page == "Command Center":
        if bundle is None:
            st.info("No saved simulation logs found in outputs/. Click **Run Simulation** in the sidebar to execute the backend.")
        else:
            _render_command_center(bundle)
    elif page == "Live Operations":
        if bundle is None:
            st.info("Run a simulation first to replay rider and store positions.")
        else:
            _render_live_operations(bundle)
    elif page == "Simulation Lab":
        _render_simulation_lab(seed_val, surge_on, rain_on, shortage_on, sla_val)
    elif page == "Experiment History":
        st.subheader("Experiment History")
        hist = st.session_state.get("experiment_history", [])
        if not hist:
            st.info("No simulation runs recorded in this session yet.")
        else:
            st.dataframe(pd.DataFrame(hist), use_container_width=True, hide_index=True)
    else:
        st.subheader("Simulation Assumptions (`pulse/config.py`)")
        st.dataframe(load_config_assumptions(), use_container_width=True, hide_index=True)

    st.divider()
    st.caption("Synthetic simulation. Results depend on stated assumptions and do not by themselves prove real-world performance.")


if __name__ == "__main__":
    main()
