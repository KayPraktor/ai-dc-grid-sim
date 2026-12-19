import json
from pathlib import Path

import pytest

from dcgrid import Scenario, compare, simulate
from dcgrid.cli import main

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = sorted((ROOT / "scenarios").glob("*.toml"))


def small(path: Path) -> Scenario:
    """Load a shipped scenario but shorten it so tests stay fast."""
    scn = Scenario.from_toml(path)
    scn.duration_s = 1200
    scn.dt_s = 0.2
    return scn


@pytest.mark.parametrize("path", SCENARIOS, ids=lambda p: p.stem)
def test_shipped_scenarios_load_and_run(path):
    results = compare(small(path))
    assert set(results) == {"baseline", "gpu_smoothing", "battery", "combined"}
    for r in results.values():
        assert r.metrics["pue"] > 1.0
        assert r.grid_mw.min() > 0


def test_mitigations_reduce_oscillation():
    res = compare(small(SCENARIOS[0]))
    base = res["baseline"].metrics["oscillation_rms_mw"]
    for name in ("gpu_smoothing", "battery", "combined"):
        assert res[name].metrics["oscillation_rms_mw"] < 0.2 * base


def test_battery_respects_ramp_limit_in_full_chain():
    scn = small(SCENARIOS[0])
    r = simulate(scn, "battery")
    assert r.metrics["max_ramp_mw_per_s"] <= scn.battery.ramp_limit_mw_per_s * 1.0 + 1e-6
    assert r.metrics["battery_shortfall_pct"] == 0


def test_gpu_smoothing_costs_energy_battery_does_not():
    res = compare(small(SCENARIOS[0]))
    assert res["gpu_smoothing"].metrics["energy_overhead_pct"] > 5
    assert abs(res["battery"].metrics["energy_overhead_pct"]) < 2


def test_unknown_key_is_reported():
    with pytest.raises(ValueError, match="unknown key"):
        Scenario.from_dict({"cluster": {"num_gpu": 10}, "workload": {"training": [{}]}})


def test_missing_mitigation_section():
    scn = Scenario.from_dict({"workload": {"training": [{}]}, "simulation": {"duration_s": 60}})
    assert scn.available_strategies() == ["baseline"]
    with pytest.raises(ValueError):
        simulate(scn, "battery")


def test_cli_writes_outputs(tmp_path, capsys):
    scn_file = tmp_path / "tiny.toml"
    scn_file.write_text(
        """
[simulation]
duration_s = 600
dt_s = 0.2
[[workload.training]]
checkpoint_every_s = 200
[mitigation.battery]
power_mw = 40
energy_mwh = 10
"""
    )
    out = tmp_path / "out"
    assert main(["compare", str(scn_file), "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "Oscillation RMS" in printed
    for f in ("metrics.json", "timeseries_1s.csv", "timeseries.png", "spectrum.png", "comparison.png"):
        assert (out / f).exists()
    metrics = json.loads((out / "metrics.json").read_text())
    assert set(metrics) == {"baseline", "battery"}
