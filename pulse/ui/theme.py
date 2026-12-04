"""Shared design system: colour tokens, CSS, and Plotly template."""

import plotly.graph_objects as go

from pulse.config import DEFAULT_CONFIG, SimConfig

# Core brand and policy colour tokens
BASELINE_COLOR = "#D97706"  # Amber
PULSE_COLOR = "#0D9488"     # Teal

TEXT_PRIMARY = "#0F172A"
TEXT_MUTED = "#475569"
BORDER_COLOR = "#E2E8F0"
SURFACE_BG = "#FFFFFF"
PAGE_BG = "#F8FAFC"
GRID_COLOR = "#E2E8F0"

GOOD_COLOR = "#16A34A"
WARN_COLOR = "#D97706"
BAD_COLOR = "#DC2626"

# Store load thresholds & colours
LOAD_COLORS = {
    "low": "#16A34A",     # Green (0-2 queued)
    "medium": "#D97706",  # Amber (3-6 queued)
    "high": "#DC2626",    # Red (7+ queued)
}

# Fixed colour per rider status
RIDER_STATUS_COLORS = {
    "idle": "#64748B",
    "to_store": "#2563EB",
    "waiting": "#D97706",
    "delivering": "#0D9488",
    "returning": "#7C3AED",
    "break": "#0891B2",
    "offline": "#DC2626",
}

EVENT_BAND_COLORS = {
    "shortage": "#D97706",
    "rain": "#2563EB",
    "surge": "#DC2626",
}

CUSTOM_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {{
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    font-variant-numeric: tabular-nums;
    color: {TEXT_PRIMARY};
}}

.block-container {{
    padding-top: 1.25rem;
    padding-bottom: 2rem;
}}

.pd-header {{
    background: {SURFACE_BG};
    border: 1px solid {BORDER_COLOR};
    border-radius: 6px;
    padding: 0.85rem 1.1rem;
    margin-bottom: 0.9rem;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 0.75rem;
}}

.pd-title {{
    font-size: 1.15rem;
    font-weight: 700;
    letter-spacing: 0.03em;
    color: {TEXT_PRIMARY};
}}

.pd-subtitle {{
    font-size: 0.84rem;
    color: {TEXT_MUTED};
    margin-top: 0.1rem;
}}

.pd-chips {{
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
    align-items: center;
}}

.pd-chip {{
    font-size: 0.76rem;
    font-weight: 500;
    color: {TEXT_PRIMARY};
    background: {PAGE_BG};
    border: 1px solid {BORDER_COLOR};
    border-radius: 4px;
    padding: 0.2rem 0.55rem;
}}

.pd-chip-tag {{
    font-size: 0.76rem;
    font-weight: 600;
    color: {PULSE_COLOR};
    background: #F0FDFA;
    border: 1px solid #99F6E4;
    border-radius: 4px;
    padding: 0.2rem 0.55rem;
}}

.pd-kpi-card {{
    background: {SURFACE_BG};
    border: 1px solid {BORDER_COLOR};
    border-radius: 6px;
    padding: 0.85rem 1rem;
}}

.pd-kpi-label {{
    font-size: 0.78rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    color: {TEXT_MUTED};
    margin-bottom: 0.35rem;
}}

.pd-kpi-main {{
    font-size: 1.45rem;
    font-weight: 700;
    color: {TEXT_PRIMARY};
    line-height: 1.2;
}}

.pd-kpi-sub {{
    font-size: 0.8rem;
    color: {TEXT_MUTED};
    margin-top: 0.3rem;
    display: flex;
    justify-content: space-between;
    gap: 0.5rem;
}}

.pd-delta-good {{
    color: {GOOD_COLOR};
    font-weight: 600;
}}

.pd-delta-bad {{
    color: {BAD_COLOR};
    font-weight: 600;
}}

.pd-box {{
    background: {SURFACE_BG};
    border: 1px solid {BORDER_COLOR};
    border-left: 3px solid {PULSE_COLOR};
    border-radius: 6px;
    padding: 0.85rem 1rem;
    margin: 0.75rem 0;
    font-size: 0.9rem;
}}
</style>
"""


def format_clock(step_sec: float) -> str:
    """Format seconds from midnight as HH:MM:SS."""
    total = int(round(step_sec))
    hours = total // 3600
    minutes = (total % 3600) // 60
    seconds = total % 60
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def apply_chart_theme(
    fig: go.Figure,
    title: str,
    height: int = 380,
) -> go.Figure:
    """Apply consistent typography, grid, border, and top-legend styling."""
    fig.update_layout(
        title=dict(text=title, font=dict(family="Inter, sans-serif", size=15, color=TEXT_PRIMARY), x=0.01),
        font=dict(family="Inter, sans-serif", size=12, color=TEXT_PRIMARY),
        paper_bgcolor=SURFACE_BG,
        plot_bgcolor=SURFACE_BG,
        height=height,
        margin=dict(l=48, r=24, t=72, b=44),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(255,255,255,0)",
        ),
        xaxis=dict(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR, linecolor=BORDER_COLOR),
        yaxis=dict(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR, linecolor=BORDER_COLOR),
    )
    return fig


def add_event_bands(fig: go.Figure, cfg: SimConfig = DEFAULT_CONFIG) -> go.Figure:
    """Shade rider shortage, rain, and surge windows on hourly charts."""
    fig.add_vrect(
        x0=cfg.shortage_start_hour,
        x1=cfg.shortage_end_hour,
        fillcolor=EVENT_BAND_COLORS["shortage"],
        opacity=0.10,
        line_width=0,
        annotation_text="Shortage",
        annotation_position="top left",
    )
    fig.add_vrect(
        x0=cfg.rain_start_hour,
        x1=cfg.rain_end_hour,
        fillcolor=EVENT_BAND_COLORS["rain"],
        opacity=0.10,
        line_width=0,
        annotation_text="Rain",
        annotation_position="top left",
    )
    fig.add_vrect(
        x0=cfg.surge_start_hour,
        x1=cfg.surge_end_hour,
        fillcolor=EVENT_BAND_COLORS["surge"],
        opacity=0.10,
        line_width=0,
        annotation_text="Surge",
        annotation_position="top right",
    )
    return fig
