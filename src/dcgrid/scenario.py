"""Scenario loading (TOML) and the end-to-end simulation pipeline."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np

from .battery import Battery, BatteryResult, dispatch
from .facility import Facility, facility_power, pue
from .grid import GridConnection, Tariff, compute_metrics
from .smoothing import PowerSmoothing, apply_power_smoothing
from .workload import GPUCluster, InferenceService, TrainingJob, gpu_utilisation, it_power_mw, time_axis

STRATEGIES = ("baseline", "gpu_smoothing", "battery", "combined")


def _build(cls, data: dict[str, Any] | None):
    """Instantiate a dataclass from a dict, rejecting unknown keys (catches typos)."""
    data = dict(data or {})
    allowed = {f.name for f in fields(cls)}
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(f"unknown key(s) for {cls.__name__}: {', '.join(sorted(unknown))}")
    if "oscillation_band_hz" in data:
        data["oscillation_band_hz"] = tuple(data["oscillation_band_hz"])
    return cls(**data)


@dataclass
class Scenario:
    name: str = "scenario"
    duration_s: float = 3600.0
    dt_s: float = 0.1
    seed: int | None = 42
    cluster: GPUCluster = field(default_factory=GPUCluster)
    training: list[TrainingJob] = field(default_factory=list)
    inference: list[InferenceService] = field(default_factory=list)
    facility: Facility = field(default_factory=Facility)
    grid: GridConnection = field(default_factory=GridConnection)
    tariff: Tariff = field(default_factory=Tariff)
    gpu_smoothing: PowerSmoothing | None = None
    battery: Battery | None = None

    @classmethod
    def from_dict(cls, d: dict[str, Any], name: str = "scenario") -> Scenario:
        sim = d.get("simulation", {})
        wl = d.get("workload", {})
        mit = d.get("mitigation", {})
        return cls(
            name=sim.get("name", name),
            duration_s=float(sim.get("duration_s", 3600)),
            dt_s=float(sim.get("dt_s", 0.1)),
            seed=sim.get("seed", 42),
            cluster=_build(GPUCluster, d.get("cluster")),
            training=[_build(TrainingJob, j) for j in wl.get("training", [])],
            inference=[_build(InferenceService, s) for s in wl.get("inference", [])],
            facility=_build(Facility, d.get("facility")),
            grid=_build(GridConnection, d.get("grid")),
            tariff=_build(Tariff, d.get("tariff")),
            gpu_smoothing=_build(PowerSmoothing, mit["gpu_smoothing"]) if "gpu_smoothing" in mit else None,
            battery=_build(Battery, mit["battery"]) if "battery" in mit else None,
        )

    @classmethod
    def from_toml(cls, path: str | Path) -> Scenario:
        path = Path(path)
        with path.open("rb") as f:
            return cls.from_dict(tomllib.load(f), name=path.stem)

    def available_strategies(self) -> list[str]:
        out = ["baseline"]
        if self.gpu_smoothing:
            out.append("gpu_smoothing")
        if self.battery:
            out.append("battery")
        if self.gpu_smoothing and self.battery:
            out.append("combined")
        return out


@dataclass
class SimulationResult:
    strategy: str
    t: np.ndarray
    gpu_util: np.ndarray
    parts: dict[str, np.ndarray]
    grid_mw: np.ndarray
    battery: BatteryResult | None
    metrics: dict[str, float]


def simulate(scn: Scenario, strategy: str = "baseline") -> SimulationResult:
    """Run the full chain: workload -> GPU smoothing -> facility -> battery -> grid metrics."""
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; choose from {STRATEGIES}")
    use_smoothing = strategy in ("gpu_smoothing", "combined")
    use_battery = strategy in ("battery", "combined")
    if use_smoothing and scn.gpu_smoothing is None:
        raise ValueError("scenario has no [mitigation.gpu_smoothing] section")
    if use_battery and scn.battery is None:
        raise ValueError("scenario has no [mitigation.battery] section")
    if not scn.training and not scn.inference:
        raise ValueError("scenario defines no workload")

    t = time_axis(scn.duration_s, scn.dt_s)
    util = gpu_utilisation(scn.cluster, t, scn.training, scn.inference, seed=scn.seed)
    if use_smoothing:
        util = apply_power_smoothing(util, scn.dt_s, scn.gpu_smoothing)

    it = it_power_mw(scn.cluster, util)
    parts = facility_power(it, scn.dt_s, scn.facility, scn.cluster.peak_it_mw)
    site = parts["total"]

    bat_res = dispatch(site, scn.dt_s, scn.battery) if use_battery else None
    grid_mw = bat_res.grid_mw if bat_res else site

    metrics = compute_metrics(grid_mw, scn.dt_s, scn.grid, scn.tariff, scn.facility.power_factor)
    metrics["pue"] = pue(parts)
    metrics["site_energy_mwh"] = float(site.sum() * scn.dt_s / 3600)
    # Energy taken out of (or put into) the battery must be counted, otherwise a
    # battery that simply ends the run emptier would look like it "saved" energy.
    adjusted = metrics["energy_mwh"]
    if bat_res:
        b = scn.battery
        d_soc_mwh = (b.soc_init - bat_res.soc[-1]) * b.energy_mwh
        eta = np.sqrt(b.round_trip_efficiency)
        adjusted += d_soc_mwh / eta if d_soc_mwh > 0 else d_soc_mwh * eta
    metrics["energy_soc_adjusted_mwh"] = float(adjusted)
    if bat_res:
        metrics["battery_cycles"] = bat_res.equivalent_cycles
        metrics["battery_losses_mwh"] = bat_res.losses_mwh
        metrics["battery_shortfall_pct"] = float(100 * bat_res.shortfall.mean())
        metrics["battery_soc_min"] = float(bat_res.soc.min())
    return SimulationResult(strategy, t, util, parts, grid_mw, bat_res, metrics)


def compare(scn: Scenario, strategies: list[str] | None = None) -> dict[str, SimulationResult]:
    strategies = strategies or scn.available_strategies()
    results = {s: simulate(scn, s) for s in strategies}
    base = results.get("baseline")
    if base:
        e0 = base.metrics["energy_soc_adjusted_mwh"]
        for r in results.values():
            r.metrics["energy_overhead_pct"] = 100 * (r.metrics["energy_soc_adjusted_mwh"] - e0) / e0
    return results
