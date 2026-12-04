"""Plotly chart builders with data-driven takeaway titles."""

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from pulse.config import DEFAULT_CONFIG, SimConfig
from pulse.metrics import PolicyKPIs
from pulse.models import OrderLog
from pulse.ui.theme import (
    BASELINE_COLOR,
    BORDER_COLOR,
    GRID_COLOR,
    PULSE_COLOR,
    SURFACE_BG,
    TEXT_PRIMARY,
    add_event_bands,
    apply_chart_theme,
    format_clock,
)


def hourly_on_time_chart(
    base_kpis: PolicyKPIs,
    pulse_kpis: PolicyKPIs,
    cfg: SimConfig = DEFAULT_CONFIG,
) -> go.Figure:
    """Hourly on-time rate for Baseline vs Pulse with shaded disruption bands."""
    hours = [h for h, _ in base_kpis.hourly_on_time_pct]
    base_vals = [v for _, v in base_kpis.hourly_on_time_pct]
    pulse_vals = [v for _, v in pulse_kpis.hourly_on_time_pct]

    diff_pp = pulse_kpis.on_time_pct - base_kpis.on_time_pct
    takeaway = (
        f"Pulse achieves {pulse_kpis.on_time_pct:.1f}% on-time vs Baseline {base_kpis.on_time_pct:.1f}% "
        f"({diff_pp:+.1f} pp)"
    )

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=hours,
            y=base_vals,
            mode="lines+markers",
            name="Baseline",
            line=dict(color=BASELINE_COLOR, width=2.2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=hours,
            y=pulse_vals,
            mode="lines+markers",
            name="Pulse",
            line=dict(color=PULSE_COLOR, width=2.8),
        )
    )
    add_event_bands(fig, cfg)
    apply_chart_theme(fig, takeaway)
    fig.update_xaxes(title_text="Hour of Day", dtick=1)
    fig.update_yaxes(title_text="On-Time Rate (%)", range=[0, 105])
    return fig


def store_queue_chart(base_stores: pd.DataFrame, pulse_stores: pd.DataFrame) -> go.Figure:
    """Per-store queue length trajectories for Baseline and Pulse."""
    base_peak = int(base_stores["queue_length"].max()) if not base_stores.empty else 0
    pulse_peak = int(pulse_stores["queue_length"].max()) if not pulse_stores.empty else 0
    takeaway = f"Peak store queue: Baseline {base_peak} orders vs Pulse {pulse_peak} orders"

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Baseline Store Queues", "Pulse Store Queues"),
        shared_yaxes=True,
    )
    store_palette = ["#2563EB", "#D97706", "#0D9488"]
    store_ids = sorted(base_stores["store_id"].unique())

    for col_idx, df in ((1, base_stores), (2, pulse_stores)):
        for s_idx, sid in enumerate(store_ids):
            sub = df[df["store_id"] == sid]
            fig.add_trace(
                go.Scatter(
                    x=sub["step_sec"] / 3600.0,
                    y=sub["queue_length"],
                    mode="lines",
                    name=f"Store-{sid + 1}",
                    legendgroup=f"Store-{sid + 1}",
                    showlegend=(col_idx == 1),
                    line=dict(color=store_palette[s_idx % len(store_palette)], width=1.8),
                ),
                row=1,
                col=col_idx,
            )

    apply_chart_theme(fig, takeaway)
    fig.update_xaxes(title_text="Hour of Day", gridcolor=GRID_COLOR, linecolor=BORDER_COLOR)
    fig.update_yaxes(title_text="Queued Orders", row=1, col=1, gridcolor=GRID_COLOR, linecolor=BORDER_COLOR)
    fig.update_yaxes(gridcolor=GRID_COLOR, linecolor=BORDER_COLOR, row=1, col=2)
    return fig


def delivery_histogram(
    base_orders: pd.DataFrame,
    pulse_orders: pd.DataFrame,
    cfg: SimConfig = DEFAULT_CONFIG,
) -> go.Figure:
    """Overlaid delivery time distribution for completed orders."""
    base_deliv = base_orders[base_orders["delivered_at"].notna()]
    pulse_deliv = pulse_orders[pulse_orders["delivered_at"].notna()]
    base_mins = (base_deliv["delivered_at"] - base_deliv["created_at"]) / 60.0
    pulse_mins = (pulse_deliv["delivered_at"] - pulse_deliv["created_at"]) / 60.0

    b_med = float(base_mins.median()) if not base_mins.empty else 0.0
    p_med = float(pulse_mins.median()) if not pulse_mins.empty else 0.0
    takeaway = f"Median delivery drops from {b_med:.1f} min (Baseline) to {p_med:.1f} min (Pulse)"

    fig = go.Figure()
    fig.add_trace(
        go.Histogram(x=base_mins, name="Baseline", opacity=0.55, marker_color=BASELINE_COLOR, nbinsx=40)
    )
    fig.add_trace(
        go.Histogram(x=pulse_mins, name="Pulse", opacity=0.65, marker_color=PULSE_COLOR, nbinsx=40)
    )
    fig.add_vline(
        x=cfg.sla_minutes,
        line_dash="dash",
        line_color=TEXT_PRIMARY,
        annotation_text=f"SLA {cfg.sla_minutes:.0f}m",
    )
    apply_chart_theme(fig, takeaway)
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(title_text="Delivery Time (minutes)")
    fig.update_yaxes(title_text="Order Count")
    return fig


def order_journey_chart(base_log: OrderLog, pulse_log: OrderLog) -> go.Figure:
    """Compare stage timestamps for a single order ID across Baseline and Pulse."""
    stages = [
        ("Assigned", "assigned_at"),
        ("Pick Start", "pick_start"),
        ("Pick End", "pick_end"),
        ("Rider at Store", "rider_arrive_store"),
        ("Depart Store", "depart_store"),
        ("Delivered", "delivered_at"),
    ]
    fig = go.Figure()
    for label, olog, color in (
        ("Baseline", base_log, BASELINE_COLOR),
        ("Pulse", pulse_log, PULSE_COLOR),
    ):
        xs = []
        ys = []
        texts = []
        for s_label, attr in stages:
            val = getattr(olog, attr)
            if val is not None:
                xs.append((val - olog.created_at) / 60.0)
                ys.append(s_label)
                texts.append(f"{s_label}: {format_clock(val)} (+{(val - olog.created_at)/60.0:.1f}m)")
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines+markers",
                name=label,
                text=texts,
                hoverinfo="text",
                line=dict(color=color, width=2.4),
                marker=dict(size=8),
            )
        )

    b_dur = f"{(base_log.delivered_at - base_log.created_at)/60.0:.1f}m" if base_log.delivered_at else "pending/cancelled"
    p_dur = f"{(pulse_log.delivered_at - pulse_log.created_at)/60.0:.1f}m" if pulse_log.delivered_at else "pending/cancelled"
    apply_chart_theme(fig, f"Order #{base_log.id} Journey: Baseline {b_dur} vs Pulse {p_dur}", height=310)
    fig.update_xaxes(title_text="Minutes Since Order Created")
    fig.update_layout(paper_bgcolor=SURFACE_BG, plot_bgcolor=SURFACE_BG)
    return fig
