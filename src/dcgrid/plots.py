"""Figures for simulation results."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .scenario import SimulationResult  # noqa: E402

COLORS = {
    "baseline": "#d1495b",
    "gpu_smoothing": "#edae49",
    "battery": "#00798c",
    "combined": "#30638e",
}
SHORT = {
    "baseline": "None",
    "gpu_smoothing": "GPU\nsmoothing",
    "battery": "BESS",
    "combined": "GPU smoothing\n+ BESS",
}
LABELS = {
    "baseline": "No mitigation",
    "gpu_smoothing": "GPU power smoothing",
    "battery": "Battery (BESS)",
    "combined": "GPU smoothing + BESS",
}


def plot_timeseries(results: dict[str, SimulationResult], out: Path, zoom: tuple[float, float] | None = None) -> Path:
    """Grid power over the whole run plus a zoomed window; battery SOC if present."""
    first = next(iter(results.values()))
    t = first.t
    if zoom is None:
        zoom = (t[-1] * 0.1, t[-1] * 0.1 + 20)
    has_bat = any(r.battery is not None for r in results.values())
    nrows = 3 if has_bat else 2
    fig, axes = plt.subplots(nrows, 1, figsize=(12, 3.1 * nrows))

    for name, r in results.items():
        step = max(1, int(1.0 / (t[1] - t[0])))  # plot the overview at ~1 s resolution
        axes[0].plot(t[::step] / 60, r.grid_mw[::step], lw=0.8, color=COLORS.get(name), label=LABELS.get(name, name))
        m = (t >= zoom[0]) & (t <= zoom[1])
        axes[1].plot(t[m], r.grid_mw[m], lw=1.2, color=COLORS.get(name), label=LABELS.get(name, name))
    axes[0].axvspan(zoom[0] / 60, zoom[1] / 60, color="grey", alpha=0.15)
    axes[0].set_xlabel("time (min)")
    axes[0].set_ylabel("grid power (MW)")
    axes[0].set_title("Power drawn from the grid: checkpoints and a job failure show up as deep drops")
    axes[0].legend(loc="lower left", fontsize=8, ncol=4)
    axes[1].set_xlabel("time (s)")
    axes[1].set_ylabel("grid power (MW)")
    axes[1].set_title(f"Zoom {zoom[0]:.0f}–{zoom[1]:.0f} s: every GPU swings in lock-step with each training iteration")

    if has_bat:
        for name, r in results.items():
            if r.battery is not None:
                axes[2].plot(t / 60, 100 * r.battery.soc, color=COLORS.get(name), label=LABELS.get(name, name))
        axes[2].set_xlabel("time (min)")
        axes[2].set_ylabel("battery SOC (%)")
        axes[2].set_title("Battery state of charge")
        axes[2].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def plot_spectrum(results: dict[str, SimulationResult], out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, r in results.items():
        dt = r.t[1] - r.t[0]
        x = r.grid_mw - r.grid_mw.mean()
        amp = 2 * np.abs(np.fft.rfft(x)) / x.size
        f = np.fft.rfftfreq(x.size, dt)
        m = (f > 0.01) & (f < 3)
        ax.semilogy(f[m], amp[m] + 1e-6, lw=0.8, color=COLORS.get(name), label=LABELS.get(name, name))
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("amplitude (MW)")
    ax.set_title("Spectrum of grid power")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def plot_comparison(results: dict[str, SimulationResult], out: Path) -> Path:
    keys = [
        ("oscillation_rms_mw", "Oscillation RMS (MW)"),
        ("max_swing_1min_mw", "Max 1-min swing (MW)"),
        ("max_voltage_step_pct", "Max voltage step (%)"),
        ("energy_overhead_pct", "Extra energy (%)"),
    ]
    names = list(results)
    fig, axes = plt.subplots(1, len(keys), figsize=(14, 3.6))
    for ax, (k, title) in zip(axes, keys, strict=True):
        vals = [results[n].metrics.get(k, 0.0) for n in names]
        bars = ax.bar(range(len(names)), vals, color=[COLORS.get(n) for n in names])
        ax.set_xticks(range(len(names)), [SHORT.get(n, n) for n in names], fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.bar_label(bars, fmt="%.2f", fontsize=7)
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out
