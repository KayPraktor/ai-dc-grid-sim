import numpy as np
import pytest

from dcgrid import (
    Battery,
    Facility,
    GPUCluster,
    GridConnection,
    InferenceService,
    PowerSmoothing,
    Tariff,
    TrainingJob,
    apply_power_smoothing,
    compute_metrics,
    dispatch,
    facility_power,
    pue,
)
from dcgrid.facility import first_order_lag
from dcgrid.grid import band_rms, resample_mean, voltage_step_pct
from dcgrid.workload import gpu_utilisation, it_power_mw, time_axis, training_utilisation

DT = 0.1


# ---------------------------------------------------------------------- workload
def test_training_alternates_between_compute_and_comm_power():
    job = TrainingJob(checkpoint_every_s=0, noise=0, jitter=0, startup_ramp_s=1e-9)
    t = time_axis(60, DT)
    u = training_utilisation(job, t, idle=0.15, rng=np.random.default_rng(0))
    u = u[1:]  # the first sample is still in the (instant) startup ramp
    assert set(np.round(u, 6)) == {job.compute_power, job.comm_power}
    assert np.mean(u == job.compute_power) == pytest.approx(job.compute_fraction, abs=0.02)


def test_checkpoints_and_failures_drop_to_idle():
    job = TrainingJob(checkpoint_every_s=100, checkpoint_duration_s=10, failures_at_s=[250], restart_s=30)
    t = time_axis(400, DT)
    u = training_utilisation(job, t, idle=0.15, rng=np.random.default_rng(1))
    assert np.allclose(u[(t >= 100.5) & (t < 109.5)], 0.15)  # checkpoint
    assert np.allclose(u[(t >= 250.5) & (t < 279.5)], 0.15)  # crash
    assert u[(t >= 150) & (t < 190)].mean() > 0.6  # running normally in between


def test_inference_stays_within_bounds_and_near_mean():
    t = time_axis(3600, 1.0)
    svc = InferenceService(share=1.0, mean_util=0.5, volatility=0.1)
    u = gpu_utilisation(GPUCluster(), t, inference=[svc], seed=3)
    assert u.min() >= 0.15 and u.max() <= 1.0
    assert u.mean() == pytest.approx(0.5, abs=0.03)


def test_shares_over_one_rejected():
    with pytest.raises(ValueError):
        gpu_utilisation(GPUCluster(), time_axis(10, DT), [TrainingJob(share=0.8)], [InferenceService(share=0.3)])


def test_it_power_scales_with_cluster():
    c = GPUCluster(num_gpus=1000, gpu_tdp_w=1000, server_overhead=0.3)
    assert it_power_mw(c, np.array([1.0]))[0] == pytest.approx(c.peak_it_mw)
    assert it_power_mw(c, np.array([0.0]))[0] == pytest.approx(0.15)  # half the overhead is fixed


def test_same_seed_same_profile():
    t = time_axis(120, DT)
    a = gpu_utilisation(GPUCluster(), t, [TrainingJob()], seed=5)
    b = gpu_utilisation(GPUCluster(), t, [TrainingJob()], seed=5)
    assert np.array_equal(a, b)


# ---------------------------------------------------------------------- smoothing
def test_floor_and_ramp_limits_are_respected():
    t = time_axis(60, DT)
    raw = np.where(np.sin(2 * np.pi * t / 2) > 0, 0.95, 0.4)
    cfg = PowerSmoothing(floor_fraction=0.7, ramp_up_per_s=0.5, ramp_down_per_s=0.05)
    out = apply_power_smoothing(raw, DT, cfg)
    assert out[50:].min() >= 0.7 - 1e-9
    d = np.diff(out)
    assert d.max() <= 0.5 * DT + 1e-9
    assert -d.max() <= 0.05 * DT + 1e-9 or (-d).max() <= 0.05 * DT + 1e-9


def test_floor_releases_when_job_stops():
    t = time_axis(120, DT)
    raw = np.where(t < 30, 0.95, 0.15)
    out = apply_power_smoothing(raw, DT, PowerSmoothing(floor_fraction=0.7, ramp_down_per_s=0.1, hold_s=3))
    assert out[-1] == pytest.approx(0.15)


# ---------------------------------------------------------------------- facility
def test_first_order_lag_step_response():
    x = np.ones(2000)
    x[0] = 0
    y = first_order_lag(x, DT, tau_s=10.0)
    assert y[100] == pytest.approx(1 - np.exp(-1), abs=0.01)  # 63% after one time constant


def test_pue_rises_on_hot_days():
    it = np.full(1000, 50.0)
    cool = pue(facility_power(it, 1.0, Facility(ambient_c=15), 60))
    hot = pue(facility_power(it, 1.0, Facility(ambient_c=40), 60))
    assert 1.0 < cool < hot < 2.0


# ---------------------------------------------------------------------- battery
def test_battery_energy_balance_and_soc_bounds():
    rng = np.random.default_rng(0)
    load = 60 + 15 * np.sign(np.sin(np.arange(20000) * DT * np.pi)) + rng.normal(0, 1, 20000)
    bat = Battery(power_mw=40, energy_mwh=10, ramp_limit_mw_per_s=0.2)
    r = dispatch(load, DT, bat)
    assert np.allclose(r.grid_mw + r.battery_mw, load)
    assert r.soc.min() >= bat.soc_min - 1e-12 and r.soc.max() <= bat.soc_max + 1e-12


def test_battery_enforces_ramp_limit_when_large_enough():
    load = np.concatenate([np.full(500, 30.0), np.full(500, 70.0), np.full(500, 30.0)])
    r = dispatch(load, DT, Battery(power_mw=60, energy_mwh=20, ramp_limit_mw_per_s=0.5, recharge_gain=0))
    assert np.abs(np.diff(r.grid_mw)).max() <= 0.5 * DT + 1e-9
    assert not r.shortfall.any()


def test_undersized_battery_reports_shortfall():
    load = np.concatenate([np.full(100, 10.0), np.full(3000, 90.0)])
    r = dispatch(load, DT, Battery(power_mw=5, energy_mwh=1, ramp_limit_mw_per_s=0.1))
    assert r.shortfall.any()
    assert np.allclose(r.grid_mw + r.battery_mw, load)


def test_peak_cap():
    load = np.full(1000, 50.0)
    load[400:600] = 80
    r = dispatch(load, DT, Battery(power_mw=40, energy_mwh=10, ramp_limit_mw_per_s=None, peak_cap_mw=60))
    assert r.grid_mw.max() <= 60 + 1e-9


def test_round_trip_losses_positive():
    load = 50 + 20 * np.sign(np.sin(np.arange(10000) * DT))
    r = dispatch(load, DT, Battery(round_trip_efficiency=0.85))
    assert r.losses_mwh > 0


@pytest.mark.parametrize("kwargs", [{"power_mw": 0}, {"round_trip_efficiency": 1.2}, {"soc_init": 0.95}])
def test_battery_validation(kwargs):
    with pytest.raises(ValueError):
        Battery(**kwargs)


# ---------------------------------------------------------------------- grid metrics
def test_band_rms_of_pure_sine():
    t = time_axis(600, DT)
    x = 10 + 3 * np.sin(2 * np.pi * 0.5 * t)
    rms, freq = band_rms(x, DT, (0.1, 2.0))
    assert rms == pytest.approx(3 / np.sqrt(2), rel=1e-3)
    assert freq == pytest.approx(0.5)


def test_resample_mean():
    assert np.allclose(resample_mean(np.arange(10.0), 1.0, 5.0), [2.0, 7.0])


def test_voltage_step_scales_inversely_with_grid_strength():
    strong = voltage_step_pct(np.array([10.0]), 0.95, GridConnection(short_circuit_mva=2000))
    weak = voltage_step_pct(np.array([10.0]), 0.95, GridConnection(short_circuit_mva=500))
    assert weak[0] == pytest.approx(4 * strong[0])
    # 10 MW step at unity-ish PF on 500 MVA must be a fraction of 2%
    assert 0 < weak[0] < 2.0


def test_compute_metrics_on_constant_load():
    m = compute_metrics(np.full(36000, 40.0), DT, GridConnection(), Tariff(energy_usd_per_mwh=100))
    assert m["energy_mwh"] == pytest.approx(40.0)
    assert m["load_factor"] == pytest.approx(1.0)
    assert m["max_swing_1min_mw"] == pytest.approx(0.0)
    assert m["energy_cost_usd"] == pytest.approx(4000.0)
