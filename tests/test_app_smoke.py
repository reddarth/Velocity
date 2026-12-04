"""UI component, saved-log loader, and Streamlit app smoke tests."""

import ast
from pathlib import Path

from pulse.metrics import compare, compute_kpis
from pulse.ui.charts import delivery_histogram, hourly_on_time_chart, order_journey_chart, store_queue_chart
from pulse.ui.live_map import build_city_map, build_side_by_side_maps, extract_replay_data, load_config_assumptions, step_live_summary
from pulse.ui.loader import load_saved_pair
from pulse.ui.views import comparison_dataframe, history_entry

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"
OUTPUTS_DIR = Path(__file__).resolve().parent.parent / "outputs"


def test_app_parses_and_stays_under_300_lines():
    """app.py parses cleanly and stays under ~300 lines."""
    source = APP_PATH.read_text(encoding="utf-8")
    ast.parse(source)
    assert len(source.splitlines()) <= 300


def test_ui_charts_maps_and_views_render_from_seed42_logs(seed42_scenario, seed42_results):
    """All Plotly charts, live maps, tables, and history helpers run from logs."""
    base_res, pulse_res = seed42_results
    base_kpis = compute_kpis(base_res)
    pulse_kpis = compute_kpis(pulse_res)
    base_dfs = extract_replay_data(base_res)
    pulse_dfs = extract_replay_data(pulse_res)

    assert len(hourly_on_time_chart(base_kpis, pulse_kpis).data) == 2
    assert len(store_queue_chart(base_dfs[2], pulse_dfs[2]).data) == 6
    assert len(delivery_histogram(base_dfs[0], pulse_dfs[0]).data) == 2
    assert len(order_journey_chart(base_res.order_logs[0], pulse_res.order_logs[0]).data) == 2

    comp_df = comparison_dataframe(base_kpis, pulse_kpis)
    assert len(comp_df) == len(compare(base_kpis, pulse_kpis))
    hist = history_entry("Test", 42, True, True, True, 15.0, base_kpis, pulse_kpis)
    assert hist["Orders"] == base_kpis.total_orders

    step_19h = 19.0 * 3600.0
    summary = step_live_summary(pulse_dfs[0], pulse_dfs[2], step_19h)
    assert summary["delivered_count"] > 0
    assert len(build_city_map(seed42_scenario.stores, *pulse_dfs[:3], step_19h, "Pulse").data) >= 8
    assert len(build_side_by_side_maps(seed42_scenario.stores, base_dfs[:3], pulse_dfs[:3], step_19h).data) >= 16

    assumptions_df = load_config_assumptions()
    assert len(assumptions_df) >= 20
    assert all(assumptions_df["Assumption"].str.len() > 0)


def test_saved_outputs_loader_reconstructs_seed42_if_present():
    """If outputs/ has seed 42 logs, loader reconstructs valid KPIs."""
    loaded = load_saved_pair(42, OUTPUTS_DIR)
    if loaded is not None:
        base_res, pulse_res = loaded
        bk = compute_kpis(base_res)
        pk = compute_kpis(pulse_res)
        assert bk.total_orders == pk.total_orders == 2729
        assert pk.delivered_orders > bk.delivered_orders
