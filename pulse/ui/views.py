"""Pure-Python view helpers for KPI cards, comparison tables, and history."""

from dataclasses import replace

import pandas as pd

from pulse.config import DEFAULT_CONFIG, SimConfig
from pulse.metrics import PolicyKPIs, compare


def build_config(sla_minutes: float) -> SimConfig:
    """Return SimConfig overriding SLA minutes while keeping all other defaults."""
    return replace(DEFAULT_CONFIG, sla_minutes=float(sla_minutes))


def kpi_card_html(
    label: str,
    base_val: str,
    pulse_val: str,
    pct: float | None,
    lower_is_better: bool,
) -> str:
    """Render HTML for a 1px-bordered KPI comparison card with no gradients."""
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


def comparison_dataframe(base_kpis: PolicyKPIs, pulse_kpis: PolicyKPIs) -> pd.DataFrame:
    """Build comparison DataFrame directly from metrics.compare()."""
    rows = []
    for item in compare(base_kpis, pulse_kpis):
        pct = "n/a" if item.pct_change is None else f"{item.pct_change:+.1f}%"
        outcome = "-" if item.better is None else ("Improved" if item.better else "Worse")
        rows.append(
            {
                "Metric": item.metric,
                "Baseline": round(item.baseline, 2),
                "Pulse": round(item.pulse, 2),
                "% Change": pct,
                "Outcome": outcome,
            }
        )
    return pd.DataFrame(rows)


def style_comparison_row(row: pd.Series) -> list[str]:
    """Highlight % Change and Outcome cells without touching other columns."""
    if row["Outcome"] == "Improved":
        cell = "background-color: #F0FDFA; color: #0F766E; font-weight: 600;"
    elif row["Outcome"] == "Worse":
        cell = "background-color: #FEF2F2; color: #DC2626; font-weight: 600;"
    else:
        cell = "color: #475569;"
    return [cell, cell]


def history_entry(
    source: str,
    seed: int,
    surge: bool,
    rain: bool,
    shortage: bool,
    sla_min: float,
    base_kpis: PolicyKPIs,
    pulse_kpis: PolicyKPIs,
) -> dict[str, object]:
    """Create one Experiment History row strictly from computed KPIs."""
    flags = [
        name for name, on in (("Surge", surge), ("Rain", rain), ("Shortage", shortage)) if on
    ]
    return {
        "Source": source,
        "Seed": seed,
        "SLA (m)": round(sla_min, 1),
        "Events": ", ".join(flags) if flags else "None",
        "Orders": pulse_kpis.total_orders,
        "Base Avg (m)": round(base_kpis.avg_delivery_min, 2),
        "Pulse Avg (m)": round(pulse_kpis.avg_delivery_min, 2),
        "Base On-Time %": round(base_kpis.on_time_pct, 2),
        "Pulse On-Time %": round(pulse_kpis.on_time_pct, 2),
        "Base Cost/Order": round(base_kpis.cost_per_order_inr, 2),
        "Pulse Cost/Order": round(pulse_kpis.cost_per_order_inr, 2),
    }


def header_html(bundle: dict | None, demo_mode: bool) -> str:
    """Build top header strip HTML with scenario chips and synthetic tag."""
    if bundle is not None:
        chips = (
            f'<span class="pd-chip">Seed {bundle["seed"]}</span>'
            f'<span class="pd-chip">3 Stores / 30 Riders</span>'
            f'<span class="pd-chip">{bundle["base_kpis"].total_orders} Orders</span>'
            f'<span class="pd-chip">SLA {bundle["sla_min"]:.0f} min</span>'
            f'<span class="pd-chip">{bundle["source"]}</span>'
        )
    else:
        chips = '<span class="pd-chip">Ready to simulate</span>'
    chips += '<span class="pd-chip-tag">Synthetic simulation</span>'
    if demo_mode:
        chips += '<span class="pd-chip-tag">Demo mode</span>'
    return (
        f'<div class="pd-header">'
        f'<div><div class="pd-title">PULSE DISPATCH</div>'
        f'<div class="pd-subtitle">Joint dark-store selection and rider matching (simulation results)</div></div>'
        f'<div class="pd-chips">{chips}</div></div>'
    )


def why_improved_html(comp_map: dict) -> str:
    """Build log-backed explanation box from computed metrics.compare() items."""
    wait_c, imb_c = comp_map["avg_rider_wait_min"], comp_map["store_queue_imbalance"]
    deliv_c, cost_c = comp_map["delivered_orders"], comp_map["cost_per_order_inr"]
    return (
        f'<div class="pd-box"><strong>Why it improved (computed from logs):</strong> '
        f'Rider store wait changed from {wait_c.baseline:.2f}m to {wait_c.pulse:.2f}m ({wait_c.pct_change:+.1f}%), '
        f'store queue imbalance is {imb_c.baseline:.3f} vs {imb_c.pulse:.3f} ({imb_c.pct_change:+.1f}%), '
        f'delivered orders went from {int(deliv_c.baseline)} to {int(deliv_c.pulse)} ({deliv_c.pct_change:+.1f}%), '
        f'and cost/order changed from INR {cost_c.baseline:.2f} to INR {cost_c.pulse:.2f} ({cost_c.pct_change:+.1f}%).</div>'
    )
