"""Grid-side metrics: ramps, oscillations, voltage steps, demand and cost."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class GridConnection:
    short_circuit_mva: float = 2000.0
    """Short-circuit capacity at the point of connection (grid strength)."""
    x_over_r: float = 10.0
    ramp_limit_mw_per_min: float = 10.0
    voltage_step_limit_pct: float = 3.0
    oscillation_band_hz: tuple[float, float] = (0.1, 2.0)


@dataclass
class Tariff:
    energy_usd_per_mwh: float = 80.0
    demand_usd_per_kw_month: float = 15.0


def resample_mean(x: np.ndarray, dt_s: float, window_s: float) -> np.ndarray:
    """Average ``x`` over consecutive windows of ``window_s`` (drops a partial tail)."""
    k = max(1, int(round(window_s / dt_s)))
    m = x.size // k
    if m == 0:
        return np.array([x.mean()])
    return x[: m * k].reshape(m, k).mean(axis=1)


def band_rms(x: np.ndarray, dt_s: float, band_hz: tuple[float, float]) -> tuple[float, float]:
    """RMS of the signal content inside ``band_hz`` and the dominant frequency there."""
    n = x.size
    spec = np.fft.rfft(x - x.mean())
    freqs = np.fft.rfftfreq(n, dt_s)
    lo, hi = band_hz
    hi = min(hi, 0.5 / dt_s)
    mask = (freqs >= lo) & (freqs <= hi)
    if not mask.any():
        return 0.0, float("nan")
    power = np.abs(spec[mask]) ** 2
    # Parseval: sum over one-sided spectrum ×2 / n² gives the variance contribution.
    rms = np.sqrt(2 * power.sum()) / n
    return float(rms), float(freqs[mask][np.argmax(power)])


def voltage_step_pct(delta_p_mw: np.ndarray, power_factor: float, conn: GridConnection) -> np.ndarray:
    """First-order voltage change at the connection point for a load step.

    ``dV ≈ (R·dP + X·dQ) / V²``; on the short-circuit base this is
    ``(dP·cosθ + dQ·sinθ) / S_sc`` with ``θ = atan(X/R)``.
    """
    theta = np.arctan(conn.x_over_r)
    tan_phi = np.tan(np.arccos(power_factor))
    delta_q = delta_p_mw * tan_phi
    return 100 * (delta_p_mw * np.cos(theta) + delta_q * np.sin(theta)) / conn.short_circuit_mva


def compute_metrics(
    grid_mw: np.ndarray,
    dt_s: float,
    conn: GridConnection,
    tariff: Tariff,
    power_factor: float = 0.95,
) -> dict[str, float]:
    duration_s = grid_mw.size * dt_s
    p1 = resample_mean(grid_mw, dt_s, 1.0)
    swing_1min = np.abs(p1[60:] - p1[:-60]) if p1.size > 60 else np.array([0.0])
    ramp_limit = conn.ramp_limit_mw_per_min
    step = np.abs(np.diff(grid_mw))
    vstep = voltage_step_pct(step, power_factor, conn)
    osc_rms, osc_freq = band_rms(grid_mw, dt_s, conn.oscillation_band_hz)
    p15 = resample_mean(grid_mw, dt_s, 900.0) if duration_s >= 900 else np.array([grid_mw.mean()])
    energy = float(grid_mw.sum() * dt_s / 3600)

    return {
        "energy_mwh": energy,
        "mean_mw": float(grid_mw.mean()),
        "peak_mw": float(grid_mw.max()),
        "min_mw": float(grid_mw.min()),
        "load_factor": float(grid_mw.mean() / grid_mw.max()),
        "max_ramp_mw_per_s": float(np.abs(np.diff(p1)).max()) if p1.size > 1 else 0.0,
        "max_swing_1min_mw": float(swing_1min.max()),
        "time_over_ramp_limit_pct": float(100 * np.mean(swing_1min > ramp_limit)),
        "oscillation_rms_mw": osc_rms,
        "oscillation_freq_hz": osc_freq,
        "max_voltage_step_pct": float(vstep.max()) if vstep.size else 0.0,
        "voltage_steps_over_limit": int(np.sum(vstep > conn.voltage_step_limit_pct)),
        "peak_15min_mw": float(p15.max()),
        "energy_cost_usd": energy * tariff.energy_usd_per_mwh,
        "demand_charge_usd_month": float(p15.max()) * 1000 * tariff.demand_usd_per_kw_month,
    }
