"""GPU-side power smoothing: a power floor plus ramp-rate limits.

Recent datacenter GPUs can hold a minimum power draw (burning extra energy
during communication phases) and limit how fast power may rise or fall. This
flattens the load seen by the grid at the cost of wasted energy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


@dataclass
class PowerSmoothing:
    floor_fraction: float = 0.0
    """Minimum GPU power as a fraction of TDP."""
    ramp_up_per_s: float | None = None
    """Maximum increase of the power fraction per second (None = unlimited)."""
    ramp_down_per_s: float | None = None
    hold_s: float = 3.0
    """The floor stays engaged only while power exceeded it within the last ``hold_s``
    seconds, so a crashed or paused job can still ramp down to idle."""

    def __post_init__(self) -> None:
        if not 0 <= self.floor_fraction <= 1:
            raise ValueError("floor_fraction must be in [0, 1]")
        for r in (self.ramp_up_per_s, self.ramp_down_per_s):
            if r is not None and r <= 0:
                raise ValueError("ramp limits must be positive")


def apply_power_smoothing(util: np.ndarray, dt_s: float, cfg: PowerSmoothing) -> np.ndarray:
    """Return the smoothed utilisation.

    Falling edges are held up (extra energy is burned); rising edges limited by
    ``ramp_up_per_s`` are delayed, which in practice means the GPU is briefly
    throttled. Without an up-limit the result is never below the input.
    """
    out = util.copy()
    if cfg.floor_fraction > 0:
        h = max(1, int(round(cfg.hold_s / dt_s)))
        padded = np.concatenate([np.full(h - 1, util[0]), util])
        recent_max = sliding_window_view(padded, h).max(axis=1)
        floor = np.where(recent_max > cfg.floor_fraction, cfg.floor_fraction, 0.0)
        out = np.maximum(util, floor)
    if cfg.ramp_up_per_s is None and cfg.ramp_down_per_s is None:
        return out
    up = np.inf if cfg.ramp_up_per_s is None else cfg.ramp_up_per_s * dt_s
    down = np.inf if cfg.ramp_down_per_s is None else cfg.ramp_down_per_s * dt_s
    smoothed = out.copy()
    for i in range(1, out.size):
        prev = smoothed[i - 1]
        target = out[i]
        if target > prev:
            smoothed[i] = min(target, prev + up)
        else:
            smoothed[i] = max(target, prev - down)
    return smoothed
