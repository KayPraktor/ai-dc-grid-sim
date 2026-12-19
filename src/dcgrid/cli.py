"""Command-line interface: ``dcgrid run`` and ``dcgrid compare``."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .scenario import STRATEGIES, Scenario, SimulationResult, compare, simulate

TABLE_ROWS = [
    ("mean_mw", "Mean grid power (MW)", "{:.1f}"),
    ("peak_mw", "Peak grid power (MW)", "{:.1f}"),
    ("pue", "PUE", "{:.3f}"),
    ("oscillation_rms_mw", "Oscillation RMS 0.1-2 Hz (MW)", "{:.2f}"),
    ("oscillation_freq_hz", "Dominant oscillation (Hz)", "{:.2f}"),
    ("max_ramp_mw_per_s", "Max ramp (MW/s)", "{:.2f}"),
    ("max_swing_1min_mw", "Max 1-min swing (MW)", "{:.1f}"),
    ("time_over_ramp_limit_pct", "Time over ramp limit (%)", "{:.1f}"),
    ("max_voltage_step_pct", "Max voltage step (%)", "{:.2f}"),
    ("voltage_steps_over_limit", "Voltage steps over limit", "{:d}"),
    ("energy_mwh", "Grid energy (MWh)", "{:.2f}"),
    ("energy_overhead_pct", "Extra energy vs baseline* (%)", "{:+.2f}"),
    ("demand_charge_usd_month", "Demand charge ($/month)", "{:,.0f}"),
    ("battery_cycles", "Battery equivalent cycles", "{:.2f}"),
    ("battery_shortfall_pct", "Battery shortfall (% of time)", "{:.1f}"),
]


def format_table(results: dict[str, SimulationResult]) -> str:
    names = list(results)
    width = max(len(label) for _, label, _ in TABLE_ROWS) + 2
    col = max(14, *(len(n) + 2 for n in names))
    lines = ["".ljust(width) + "".join(n.rjust(col) for n in names)]
    lines.append("-" * len(lines[0]))
    for key, label, fmt in TABLE_ROWS:
        if not any(key in r.metrics for r in results.values()):
            continue
        cells = []
        for n in names:
            v = results[n].metrics.get(key)
            cells.append(("—" if v is None else fmt.format(int(v) if fmt == "{:d}" else v)).rjust(col))
        lines.append(label.ljust(width) + "".join(cells))
    return "\n".join(lines)


def write_outputs(results: dict[str, SimulationResult], out: Path, scn: Scenario) -> list[Path]:
    from .plots import plot_comparison, plot_spectrum, plot_timeseries

    out.mkdir(parents=True, exist_ok=True)
    written = []

    metrics_path = out / "metrics.json"
    metrics_path.write_text(json.dumps({n: r.metrics for n, r in results.items()}, indent=2))
    written.append(metrics_path)

    # 1-second time series CSV (keeps files small even for fine time steps)
    csv_path = out / "timeseries_1s.csv"
    first = next(iter(results.values()))
    k = max(1, int(round(1.0 / scn.dt_s)))
    m = first.t.size // k
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "it_mw", "site_mw"] + [f"grid_{n}_mw" for n in results])
        cols = [first.t[: m * k : k], first.parts["it"], first.parts["total"]] + [r.grid_mw for r in results.values()]
        cols = [cols[0]] + [c[: m * k].reshape(m, k).mean(axis=1) for c in cols[1:]]
        for row in np.column_stack(cols):
            w.writerow([f"{v:.3f}" for v in row])
    written.append(csv_path)

    written.append(plot_timeseries(results, out / "timeseries.png"))
    written.append(plot_spectrum(results, out / "spectrum.png"))
    if len(results) > 1:
        written.append(plot_comparison(results, out / "comparison.png"))
    return written


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="dcgrid", description="AI datacenter grid-impact simulator")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="simulate one strategy")
    r.add_argument("scenario", type=Path)
    r.add_argument("--strategy", choices=STRATEGIES, default="baseline")
    r.add_argument("--out", type=Path, default=None, help="folder for plots, CSV and metrics.json")

    c = sub.add_parser("compare", help="simulate every mitigation strategy defined in the scenario")
    c.add_argument("scenario", type=Path)
    c.add_argument("--out", type=Path, default=None)

    args = p.parse_args(argv)
    scn = Scenario.from_toml(args.scenario)
    if args.cmd == "run":
        results = {args.strategy: simulate(scn, args.strategy)}
    else:
        results = compare(scn)

    print(f"Scenario: {scn.name}  |  {scn.cluster.num_gpus:,} GPUs  |  peak IT {scn.cluster.peak_it_mw:.1f} MW")
    print(f"Duration {scn.duration_s / 60:.0f} min at dt = {scn.dt_s} s\n")
    print(format_table(results))
    if any(r.battery is not None for r in results.values()):
        print("* corrected for the battery's change in state of charge over the run")
    if args.out:
        files = write_outputs(results, args.out, scn)
        print("\nWrote:", ", ".join(str(f) for f in files))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
