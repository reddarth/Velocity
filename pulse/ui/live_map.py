"""Live replay map builders, step summaries, and config assumption reader."""

import ast
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from pulse.config import DEFAULT_CONFIG, SimConfig
from pulse.data_source import Store
from pulse.models import OrderLog, SimulationResult
from pulse.ui.theme import (
    BAD_COLOR,
    BORDER_COLOR,
    GRID_COLOR,
    LOAD_COLORS,
    RIDER_STATUS_COLORS,
    SURFACE_BG,
    TEXT_PRIMARY,
    apply_chart_theme,
    format_clock,
)


def extract_replay_data(
    result: SimulationResult,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Extract compact DataFrames directly from SimulationResult logs."""
    orders_df = pd.DataFrame(
        [
            (o.id, o.created_at, o.customer_x, o.customer_y, o.store_id, o.rider_id, o.delivered_at, o.on_time, o.cancelled)
            for o in result.order_logs
        ],
        columns=["id", "created_at", "customer_x", "customer_y", "store_id", "rider_id", "delivered_at", "on_time", "cancelled"],
    )
    riders_df = pd.DataFrame(
        [(r.step_sec, r.rider_id, r.x, r.y, r.status, r.order_id) for r in result.rider_steps],
        columns=["step_sec", "rider_id", "x", "y", "status", "order_id"],
    )
    stores_df = pd.DataFrame(
        [(s.step_sec, s.store_id, s.queue_length, s.busy_pickers, s.low_stock_sku_count) for s in result.store_steps],
        columns=["step_sec", "store_id", "queue_length", "busy_pickers", "low_stock_sku_count"],
    )
    events_df = pd.DataFrame(
        [(e.step_sec, e.rain_active, e.surge_active, e.shortage_active) for e in result.event_steps],
        columns=["step_sec", "rain_active", "surge_active", "shortage_active"],
    )
    return orders_df, riders_df, stores_df, events_df


def _store_load_bucket(queue_length: int) -> tuple[str, str]:
    if queue_length <= 2:
        return "Low (0-2)", LOAD_COLORS["low"]
    if queue_length <= 6:
        return "Medium (3-6)", LOAD_COLORS["medium"]
    return "High (7+)", LOAD_COLORS["high"]


def late_orders_at_step(
    orders_df: pd.DataFrame,
    step_sec: float,
    cfg: SimConfig = DEFAULT_CONFIG,
) -> pd.DataFrame:
    """Return active orders at step_sec whose elapsed time exceeds SLA."""
    sla_sec = cfg.sla_minutes * 60.0
    active = orders_df[
        (orders_df["created_at"] <= step_sec)
        & (~orders_df["cancelled"])
        & (orders_df["delivered_at"].isna() | (orders_df["delivered_at"] > step_sec))
    ].copy()
    if active.empty:
        active["elapsed_min"] = []
        return active
    active["elapsed_min"] = (step_sec - active["created_at"]) / 60.0
    return active[(step_sec - active["created_at"]) > sla_sec].sort_values("elapsed_min", ascending=False)


def step_live_summary(
    orders_df: pd.DataFrame,
    stores_df: pd.DataFrame,
    step_sec: float,
    cfg: SimConfig = DEFAULT_CONFIG,
) -> dict[str, float]:
    """Compute live KPIs up to step_sec strictly from logs."""
    delivered = orders_df[orders_df["delivered_at"].notna() & (orders_df["delivered_at"] <= step_sec)]
    late_df = late_orders_at_step(orders_df, step_sec, cfg)
    s_step = stores_df[stores_df["step_sec"] == step_sec]
    avg_q = float(s_step["queue_length"].mean()) if not s_step.empty else 0.0
    on_time = 100.0 * float(delivered["on_time"].mean()) if not delivered.empty else 0.0
    return {
        "delivered_count": float(len(delivered)),
        "on_time_pct": on_time,
        "late_active_count": float(len(late_df)),
        "avg_store_queue": avg_q,
    }


def _add_map_traces(
    fig: go.Figure,
    stores: tuple[Store, ...],
    riders_step: pd.DataFrame,
    stores_step: pd.DataFrame,
    late_df: pd.DataFrame,
    col: int,
    show_legend: bool,
) -> None:
    store_q_map = {int(r["store_id"]): int(r["queue_length"]) for _, r in stores_step.iterrows()}
    store_x = [s.x_km for s in stores]
    store_y = [s.y_km for s in stores]
    store_sizes = [18 + min(26, store_q_map.get(s.store_id, 0) * 1.5) for s in stores]
    store_colors = [_store_load_bucket(store_q_map.get(s.store_id, 0))[1] for s in stores]
    store_text = [
        f"{s.name} | Queue: {store_q_map.get(s.store_id, 0)}" for s in stores
    ]
    fig.add_trace(
        go.Scatter(
            x=store_x,
            y=store_y,
            mode="markers+text",
            text=[f"S{s.store_id + 1} ({store_q_map.get(s.store_id, 0)})" for s in stores],
            textposition="top center",
            hovertext=store_text,
            hoverinfo="text",
            name="Stores",
            showlegend=show_legend,
            marker=dict(symbol="square", size=store_sizes, color=store_colors, line=dict(width=1.5, color=TEXT_PRIMARY)),
        ),
        row=1,
        col=col,
    )

    for status, color in RIDER_STATUS_COLORS.items():
        sub = riders_step[riders_step["status"] == status]
        hover = [
            f"Rider {int(r['rider_id'])} | {status}" + (f" | Order #{int(r['order_id'])}" if pd.notna(r["order_id"]) else "")
            for _, r in sub.iterrows()
        ]
        fig.add_trace(
            go.Scatter(
                x=sub["x"] if not sub.empty else [None],
                y=sub["y"] if not sub.empty else [None],
                mode="markers",
                name=status,
                legendgroup=status,
                showlegend=show_legend,
                hovertext=hover if not sub.empty else None,
                hoverinfo="text",
                marker=dict(size=9, color=color, line=dict(width=0.8, color="#FFFFFF")),
            ),
            row=1,
            col=col,
        )

    if not late_df.empty:
        fig.add_trace(
            go.Scatter(
                x=late_df["customer_x"],
                y=late_df["customer_y"],
                mode="markers",
                name="Late orders (>SLA)",
                legendgroup="late",
                showlegend=show_legend,
                hovertext=[f"Late Order #{int(r['id'])} ({r['elapsed_min']:.1f}m)" for _, r in late_df.iterrows()],
                hoverinfo="text",
                marker=dict(symbol="x", size=8, color=BAD_COLOR),
            ),
            row=1,
            col=col,
        )


def build_city_map(
    stores: tuple[Store, ...],
    orders_df: pd.DataFrame,
    riders_df: pd.DataFrame,
    stores_df: pd.DataFrame,
    step_sec: float,
    policy_label: str,
    cfg: SimConfig = DEFAULT_CONFIG,
) -> go.Figure:
    """Single-policy spatial map at step_sec."""
    fig = make_subplots(rows=1, cols=1)
    r_step = riders_df[riders_df["step_sec"] == step_sec]
    s_step = stores_df[stores_df["step_sec"] == step_sec]
    late_df = late_orders_at_step(orders_df, step_sec, cfg)
    _add_map_traces(fig, stores, r_step, s_step, late_df, col=1, show_legend=True)

    apply_chart_theme(
        fig,
        f"{policy_label} Live Map at {format_clock(step_sec)} | Late active orders: {len(late_df)}",
        height=490,
    )
    fig.update_xaxes(range=[-0.3, cfg.zone_width_km + 0.3], title_text="Zone X (km)", gridcolor=GRID_COLOR, linecolor=BORDER_COLOR)
    fig.update_yaxes(range=[-0.3, cfg.zone_height_km + 0.3], title_text="Zone Y (km)", gridcolor=GRID_COLOR, linecolor=BORDER_COLOR, scaleanchor="x", scaleratio=1)
    return fig


def build_side_by_side_maps(
    stores: tuple[Store, ...],
    base_dfs: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    pulse_dfs: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    step_sec: float,
    cfg: SimConfig = DEFAULT_CONFIG,
) -> go.Figure:
    """Side-by-side Baseline vs Pulse spatial maps on a shared clock."""
    b_orders, b_riders, b_stores = base_dfs
    p_orders, p_riders, p_stores = pulse_dfs
    b_late = late_orders_at_step(b_orders, step_sec, cfg)
    p_late = late_orders_at_step(p_orders, step_sec, cfg)

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(f"Baseline (late: {len(b_late)})", f"Pulse (late: {len(p_late)})"),
        shared_yaxes=True,
    )
    _add_map_traces(fig, stores, b_riders[b_riders["step_sec"] == step_sec], b_stores[b_stores["step_sec"] == step_sec], b_late, col=1, show_legend=True)
    _add_map_traces(fig, stores, p_riders[p_riders["step_sec"] == step_sec], p_stores[p_stores["step_sec"] == step_sec], p_late, col=2, show_legend=False)

    apply_chart_theme(fig, f"Side-by-Side Live Operations at {format_clock(step_sec)}", height=500)
    for col in (1, 2):
        fig.update_xaxes(range=[-0.3, cfg.zone_width_km + 0.3], title_text="Zone X (km)", row=1, col=col, gridcolor=GRID_COLOR, linecolor=BORDER_COLOR)
    fig.update_yaxes(range=[-0.3, cfg.zone_height_km + 0.3], title_text="Zone Y (km)", row=1, col=1, gridcolor=GRID_COLOR, linecolor=BORDER_COLOR)
    return fig


def load_config_assumptions(config_path: Path | None = None) -> pd.DataFrame:
    """Parse SimConfig field values and # ASSUMPTION comments directly from config.py."""
    path = config_path or (Path(__file__).resolve().parent.parent / "config.py")
    source = path.read_text(encoding="utf-8")
    lines = source.splitlines()
    tree = ast.parse(source)

    rows: list[dict[str, str]] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "SimConfig":
            for stmt in node.body:
                if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                    name = stmt.target.id
                    val = repr(getattr(DEFAULT_CONFIG, name))
                    end_line = stmt.end_lineno or stmt.lineno
                    comment = ""
                    for idx in range(stmt.lineno - 1, end_line):
                        if "# ASSUMPTION:" in lines[idx]:
                            comment = lines[idx].split("# ASSUMPTION:", 1)[1].strip()
                            break
                    rows.append({"Parameter": name, "Value": val, "Assumption": comment})
    return pd.DataFrame(rows)
