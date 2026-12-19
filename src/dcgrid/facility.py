"""Facility model: UPS losses, cooling with thermal inertia, and auxiliary loads."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Facility:
    ambient_c: float = 25.0
    cop_ref: float = 6.0
    """Cooling coefficient of performance at 20 °C ambient."""
    cop_slope_per_c: float = 0.12
    """COP drop per °C above 20 °C (chillers work harder on hot days)."""
    cop_min: float = 2.0
    cooling_tau_s: float = 120.0
    """Thermal inertia: cooling power follows heat load with this time constant."""
    ups_rated_mw: float | None = None
    """UPS rating; defaults to 1.15 x peak IT power."""
    aux_fraction: float = 0.02
    """Lighting, offices, security etc. as a fraction of peak IT power."""
    power_factor: float = 0.95

    def cop(self) -> float:
        return max(self.cop_min, self.cop_ref - self.cop_slope_per_c * (self.ambient_c - 20.0))


def ups_efficiency(load_fraction: np.ndarray) -> np.ndarray:
    """Typical double-conversion UPS curve: ~97% near full load, worse at light load."""
    lf = np.clip(load_fraction, 0.02, 1.0)
    return 0.975 - 0.08 * (1 - lf) ** 4


def first_order_lag(x: np.ndarray, dt_s: float, tau_s: float) -> np.ndarray:
    """Discrete first-order low-pass filter, initialised at the first sample."""
    if tau_s <= 0:
        return x.copy()
    a = 1 - np.exp(-dt_s / tau_s)
    y = np.empty_like(x)
    y[0] = x[0]
    for i in range(1, x.size):
        y[i] = y[i - 1] + a * (x[i] - y[i - 1])
    return y


def facility_power(it_mw: np.ndarray, dt_s: float, fac: Facility, peak_it_mw: float) -> dict[str, np.ndarray]:
    """Break total site power into IT, UPS losses, cooling and auxiliary loads (MW)."""
    rated = fac.ups_rated_mw or 1.15 * peak_it_mw
    eta = ups_efficiency(it_mw / rated)
    ups_loss = it_mw / eta - it_mw
    heat = it_mw + ups_loss
    cooling = first_order_lag(heat / fac.cop(), dt_s, fac.cooling_tau_s)
    aux = np.full_like(it_mw, fac.aux_fraction * peak_it_mw)
    total = it_mw + ups_loss + cooling + aux
    return {"it": it_mw, "ups_loss": ups_loss, "cooling": cooling, "aux": aux, "total": total}


def pue(parts: dict[str, np.ndarray]) -> float:
    """Power usage effectiveness = total energy / IT energy."""
    return float(parts["total"].sum() / parts["it"].sum())
