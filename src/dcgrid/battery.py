"""Battery energy storage (BESS) controller for grid-side smoothing.

The controller decides each step how much power to draw from the grid:

1. low-pass filter the site load (``smoothing_tau_s``),
2. limit how fast grid power may change (``ramp_limit_mw_per_s``),
3. cap grid import (``peak_cap_mw``),
4. slowly steer the state of charge back to ``soc_target``,

and the battery supplies or absorbs the difference, within its power and
energy limits. If the battery hits a limit, the grid takes the remainder and
the step is counted as a "shortfall".
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Battery:
    power_mw: float = 40.0
    energy_mwh: float = 20.0
    round_trip_efficiency: float = 0.9
    soc_init: float = 0.5
    soc_min: float = 0.1
    soc_max: float = 0.9
    soc_target: float = 0.5
    ramp_limit_mw_per_s: float | None = 0.2
    smoothing_tau_s: float = 0.0
    peak_cap_mw: float | None = None
    recharge_gain: float = 0.02
    """How strongly the controller pulls the SOC back to target (fraction of power rating)."""

    def __post_init__(self) -> None:
        if self.power_mw <= 0 or self.energy_mwh <= 0:
            raise ValueError("power_mw and energy_mwh must be positive")
        if not 0 < self.round_trip_efficiency <= 1:
            raise ValueError("round_trip_efficiency must be in (0, 1]")
        if not 0 <= self.soc_min < self.soc_max <= 1:
            raise ValueError("need 0 <= soc_min < soc_max <= 1")
        if not self.soc_min <= self.soc_init <= self.soc_max:
            raise ValueError("soc_init must lie between soc_min and soc_max")


@dataclass
class BatteryResult:
    grid_mw: np.ndarray
    battery_mw: np.ndarray
    """Positive = discharging (supplying the site), negative = charging."""
    soc: np.ndarray
    shortfall: np.ndarray
    """True where the battery could not deliver what the controller asked for."""
    throughput_mwh: float
    equivalent_cycles: float
    losses_mwh: float


def dispatch(load_mw: np.ndarray, dt_s: float, bat: Battery) -> BatteryResult:
    n = load_mw.size
    dt_h = dt_s / 3600.0
    eta = np.sqrt(bat.round_trip_efficiency)  # split losses between charge and discharge
    ramp = np.inf if bat.ramp_limit_mw_per_s is None else bat.ramp_limit_mw_per_s * dt_s
    alpha = 1.0 if bat.smoothing_tau_s <= 0 else 1 - np.exp(-dt_s / bat.smoothing_tau_s)

    grid = np.empty(n)
    batt = np.empty(n)
    soc = np.empty(n)
    short = np.zeros(n, dtype=bool)
    s = bat.soc_init
    prev = load_mw[0]
    filt = load_mw[0]
    losses = 0.0

    for i in range(n):
        load = load_mw[i]
        filt += alpha * (load - filt)
        target = filt + bat.recharge_gain * bat.power_mw * (bat.soc_target - s) / 0.5
        target = min(max(target, prev - ramp), prev + ramp)
        if bat.peak_cap_mw is not None:
            target = min(target, bat.peak_cap_mw)

        want = load - target  # battery power needed (+ discharge)
        b = min(max(want, -bat.power_mw), bat.power_mw)
        if b > 0:
            max_dis = (s - bat.soc_min) * bat.energy_mwh * eta / dt_h
            b = min(b, max_dis)
        else:
            max_ch = (bat.soc_max - s) * bat.energy_mwh / (eta * dt_h)
            b = max(b, -max_ch)
        if abs(b - want) > 1e-9:
            short[i] = True

        if b >= 0:
            drawn = b / eta * dt_h
            losses += drawn - b * dt_h
            s -= drawn / bat.energy_mwh
        else:
            stored = -b * eta * dt_h
            losses += -b * dt_h - stored
            s += stored / bat.energy_mwh
        s = min(max(s, bat.soc_min), bat.soc_max)

        grid[i] = load - b
        batt[i] = b
        soc[i] = s
        prev = grid[i]

    throughput = float(np.abs(batt).sum() * dt_h)
    return BatteryResult(
        grid_mw=grid,
        battery_mw=batt,
        soc=soc,
        shortfall=short,
        throughput_mwh=throughput,
        equivalent_cycles=throughput / (2 * bat.energy_mwh),
        losses_mwh=losses,
    )
