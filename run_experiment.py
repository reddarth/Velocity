"""CLI runner for single-seed and multi-seed Pulse Dispatch experiments."""

import argparse
import logging
from pathlib import Path

import numpy as np

from pulse.baseline import BaselinePolicy
from pulse.config import DEFAULT_CONFIG
from pulse.engine import run_simulation
from pulse.generator import generate_scenario
from pulse.metrics import PolicyKPIs, check_sanity, compare, compute_kpis, save_outputs
from pulse.pulse_policy import PulsePolicy


def _parse_seeds(spec: str) -> list[int]:
    if "-" in spec:
        start_s, end_s = spec.split("-", maxsplit=1)
        start, end = int(start_s), int(end_s)
        if end < start:
            raise ValueError(f"Invalid seed range: {spec}")
        return list(range(start, end + 1))
    return [int(part.strip()) for part in spec.split(",") if part.strip()]


def _format_single_kpi_table(kpis: PolicyKPIs) -> str:
    rows = [
        ("Policy", kpis.policy_name),
        ("Seed", str(kpis.seed)),
        ("Total orders", str(kpis.total_orders)),
        ("Delivered orders", str(kpis.delivered_orders)),
        ("Cancelled (stock-out)", str(kpis.cancelled_orders)),
        ("Uncompleted at 24:00", str(kpis.uncompleted_orders)),
        ("Avg delivery time (min)", f"{kpis.avg_delivery_min:.2f}"),
        ("Median delivery time (min)", f"{kpis.median_delivery_min:.2f}"),
        ("P90 delivery time (min)", f"{kpis.p90_delivery_min:.2f}"),
        ("On-time rate (%)", f"{kpis.on_time_pct:.2f}%"),
        ("ETA MAE (min)", f"{kpis.eta_mae_min:.2f}"),
        ("Orders per rider-hour", f"{kpis.orders_per_rider_hour:.2f}"),
        ("Rider utilization (%)", f"{kpis.rider_utilization_pct:.1f}%"),
        ("Cost per order (INR)", f"{kpis.cost_per_order_inr:.2f}"),
        ("Total cost (INR)", f"{kpis.total_cost_inr:.2f}"),
        ("Avg rider wait at store (min)", f"{kpis.avg_rider_wait_min:.2f}"),
        ("Store queue imbalance", f"{kpis.store_queue_imbalance:.2f}"),
        ("Decision time (ms/order)", f"{kpis.decision_ms_per_order:.3f}"),
    ]
    width = max(len(label) for label, _ in rows) + 2
    lines = ["=== Simulation Results ==="]
    for label, val in rows:
        lines.append(f"{label:<{width}} {val}")
    return "\n".join(lines)


def _format_comparison_table(base: PolicyKPIs, pulse: PolicyKPIs) -> str:
    rows = compare(base, pulse)
    lines = [f"=== Side-by-Side Simulation Results (seed={base.seed}) ==="]
    lines.append(f"{'Metric':<30} {'Baseline':>12} {'Pulse':>12} {'% Change':>12} {'Better?':>10}")
    lines.append("-" * 78)
    for r in rows:
        pct_str = "n/a" if r.pct_change is None else f"{r.pct_change:+.1f}%"
        better_str = "-" if r.better is None else ("YES" if r.better else "NO")
        lines.append(
            f"{r.metric:<30} {r.baseline:>12.2f} {r.pulse:>12.2f} {pct_str:>12} {better_str:>10}"
        )
    return "\n".join(lines)


def _run_multi_seed(seeds: list[int]) -> None:
    base_list: list[PolicyKPIs] = []
    pulse_list: list[PolicyKPIs] = []
    for seed in seeds:
        scenario = generate_scenario(seed=seed, cfg=DEFAULT_CONFIG)
        base_res = run_simulation(scenario, BaselinePolicy(DEFAULT_CONFIG), DEFAULT_CONFIG)
        pulse_res = run_simulation(scenario, PulsePolicy(DEFAULT_CONFIG), DEFAULT_CONFIG)
        assert [o.id for o in base_res.order_logs] == [o.id for o in pulse_res.order_logs]
        base_list.append(compute_kpis(base_res, DEFAULT_CONFIG))
        pulse_list.append(compute_kpis(pulse_res, DEFAULT_CONFIG))

    b_avg = [k.avg_delivery_min for k in base_list]
    p_avg = [k.avg_delivery_min for k in pulse_list]
    b_ot = [k.on_time_pct for k in base_list]
    p_ot = [k.on_time_pct for k in pulse_list]

    avg_wins = sum(1 for b, p in zip(b_avg, p_avg) if p < b)
    ot_wins = sum(1 for b, p in zip(b_ot, p_ot) if p > b)
    both_wins = sum(1 for b1, p1, b2, p2 in zip(b_avg, p_avg, b_ot, p_ot) if p1 < b1 and p2 > b2)

    print(f"=== Multi-Seed Simulation Summary (seeds {seeds[0]}-{seeds[-1]}, n={len(seeds)}) ===")
    print(f"{'Metric':<28} {'Baseline (mean / min / max)':>32} {'Pulse (mean / min / max)':>32}")
    print("-" * 94)
    print(
        f"{'Avg delivery time (min)':<28} "
        f"{np.mean(b_avg):>8.2f} / {np.min(b_avg):>8.2f} / {np.max(b_avg):>8.2f} "
        f"{np.mean(p_avg):>10.2f} / {np.min(p_avg):>8.2f} / {np.max(p_avg):>8.2f}"
    )
    print(
        f"{'On-time rate (%)':<28} "
        f"{np.mean(b_ot):>8.2f} / {np.min(b_ot):>8.2f} / {np.max(b_ot):>8.2f} "
        f"{np.mean(p_ot):>10.2f} / {np.min(p_ot):>8.2f} / {np.max(p_ot):>8.2f}"
    )
    print(f"\nPulse wins on avg delivery time: {avg_wins}/{len(seeds)} seeds")
    print(f"Pulse wins on on-time rate:      {ot_wins}/{len(seeds)} seeds")
    print(f"Pulse wins on BOTH metrics:      {both_wins}/{len(seeds)} seeds")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Pulse Dispatch simulation.")
    parser.add_argument("--seed", type=int, default=DEFAULT_CONFIG.default_seed)
    parser.add_argument("--seeds", type=str, default=None, help="Range like 1-10 or list 1,2,3")
    parser.add_argument("--policy", type=str, choices=["baseline", "pulse", "both"], default="both")
    parser.add_argument("--output-dir", type=str, default="outputs")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    if args.seeds:
        _run_multi_seed(_parse_seeds(args.seeds))
        return

    scenario = generate_scenario(seed=args.seed, cfg=DEFAULT_CONFIG)
    out_dir = Path(args.output_dir)

    if args.policy in ("baseline", "pulse"):
        pol = BaselinePolicy(DEFAULT_CONFIG) if args.policy == "baseline" else PulsePolicy(DEFAULT_CONFIG)
        res = run_simulation(scenario, pol, DEFAULT_CONFIG)
        save_outputs(res, out_dir)
        kpis = compute_kpis(res, DEFAULT_CONFIG)
        print(_format_single_kpi_table(kpis))
        print("\n=== Sanity Checks (HACKATHON.md Section 6) ===")
        for label, passed, detail in check_sanity(kpis, DEFAULT_CONFIG):
            print(f"[{'PASS' if passed else 'FLAG'}] {label}: {detail}")
        return

    base_res = run_simulation(scenario, BaselinePolicy(DEFAULT_CONFIG), DEFAULT_CONFIG)
    pulse_res = run_simulation(scenario, PulsePolicy(DEFAULT_CONFIG), DEFAULT_CONFIG)
    save_outputs(base_res, out_dir)
    save_outputs(pulse_res, out_dir)

    base_ids = [o.id for o in base_res.order_logs]
    pulse_ids = [o.id for o in pulse_res.order_logs]
    assert base_ids == pulse_ids, "Order IDs must match between policies"

    base_kpis = compute_kpis(base_res, DEFAULT_CONFIG)
    pulse_kpis = compute_kpis(pulse_res, DEFAULT_CONFIG)
    print(_format_comparison_table(base_kpis, pulse_kpis))

    print("\n=== Sanity Checks ===")
    print(f"[PASS] Identical order counts & IDs: {len(base_ids)} == {len(pulse_ids)}")
    for name, kpis in (("Baseline", base_kpis), ("Pulse", pulse_kpis)):
        print(f"-- {name} --")
        for label, passed, detail in check_sanity(kpis, DEFAULT_CONFIG):
            print(f"[{'PASS' if passed else 'FLAG'}] {label}: {detail}")


if __name__ == "__main__":
    main()
