"""GPU workload models that turn AI jobs into IT power time series.

Large synchronous training jobs are the interesting case for the grid: every GPU
in the job alternates between a compute phase (near TDP) and a communication
phase (all-reduce, much lower power) in lock-step, so a cluster of tens of
thousands of GPUs swings by tens of megawatts every one or two seconds.
Checkpoints and job failures add deeper, longer drops.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class GPUCluster:
    num_gpus: int = 50_000
    gpu_tdp_w: float = 1000.0
    idle_fraction: float = 0.15
    """GPU power when idle, as a fraction of TDP."""
    server_overhead: float = 0.35
    """CPUs, memory, NICs and fans, as a fraction of peak GPU power."""

    def __post_init__(self) -> None:
        if self.num_gpus <= 0 or self.gpu_tdp_w <= 0:
            raise ValueError("num_gpus and gpu_tdp_w must be positive")
        if not 0 <= self.idle_fraction < 1:
            raise ValueError("idle_fraction must be in [0, 1)")

    @property
    def peak_gpu_mw(self) -> float:
        return self.num_gpus * self.gpu_tdp_w / 1e6

    @property
    def peak_it_mw(self) -> float:
        return self.peak_gpu_mw * (1 + self.server_overhead)


@dataclass
class TrainingJob:
    share: float = 1.0
    """Fraction of the cluster's GPUs used by this job."""
    iteration_s: float = 2.0
    compute_fraction: float = 0.7
    """Share of each iteration spent in the compute phase."""
    compute_power: float = 0.95
    comm_power: float = 0.45
    jitter: float = 0.05
    """Relative standard deviation of iteration duration."""
    checkpoint_every_s: float = 900.0
    checkpoint_duration_s: float = 40.0
    failures_at_s: list[float] = field(default_factory=list)
    restart_s: float = 180.0
    """Time the job stays idle after a failure before it restarts."""
    startup_ramp_s: float = 20.0
    noise: float = 0.01


@dataclass
class InferenceService:
    share: float = 0.2
    mean_util: float = 0.55
    volatility: float = 0.08
    """Standard deviation of the utilisation fluctuations."""
    correlation_s: float = 5.0
    """Time constant of the fluctuations (Ornstein–Uhlenbeck process)."""


def time_axis(duration_s: float, dt_s: float) -> np.ndarray:
    if duration_s <= 0 or dt_s <= 0:
        raise ValueError("duration_s and dt_s must be positive")
    return np.arange(0.0, duration_s, dt_s)


def training_utilisation(job: TrainingJob, t: np.ndarray, idle: float, rng: np.random.Generator) -> np.ndarray:
    """Per-GPU power as a fraction of TDP for one synchronous training job."""
    duration = float(t[-1]) + (t[1] - t[0] if t.size > 1 else 0.0)

    # Iteration boundaries with random jitter.
    n_est = int(duration / job.iteration_s * 1.5) + 10
    durs = job.iteration_s * np.clip(1 + job.jitter * rng.standard_normal(n_est), 0.5, 1.5)
    starts = np.concatenate([[0.0], np.cumsum(durs)[:-1]])
    while starts[-1] + durs[-1] < duration:  # very unlikely, but be safe
        extra = job.iteration_s * np.ones(n_est)
        starts = np.concatenate([starts, starts[-1] + durs[-1] + np.cumsum(extra) - extra])
        durs = np.concatenate([durs, extra])

    idx = np.searchsorted(starts, t, side="right") - 1
    phase = (t - starts[idx]) / durs[idx]
    util = np.where(phase < job.compute_fraction, job.compute_power, job.comm_power)
    util = util + job.noise * rng.standard_normal(t.size)

    # Checkpoints: the whole job pauses while weights are written to storage.
    if job.checkpoint_every_s > 0:
        since = np.mod(t, job.checkpoint_every_s)
        in_ckpt = (t >= job.checkpoint_every_s) & (since < job.checkpoint_duration_s)
        util[in_ckpt] = idle

    # Startup ramp at t=0 and after every failure.
    ramp = np.clip(t / max(job.startup_ramp_s, 1e-9), 0, 1)
    for f in job.failures_at_s:
        down = (t >= f) & (t < f + job.restart_s)
        util[down] = idle
        after = t >= f + job.restart_s
        ramp = np.where(after, np.minimum(ramp, np.clip((t - f - job.restart_s) / job.startup_ramp_s, 0, 1)), ramp)
    util = idle + (util - idle) * ramp
    return np.clip(util, idle, 1.0)


def inference_utilisation(svc: InferenceService, t: np.ndarray, idle: float, rng: np.random.Generator) -> np.ndarray:
    """Mean-reverting random utilisation for an inference fleet."""
    dt = t[1] - t[0] if t.size > 1 else 1.0
    a = np.exp(-dt / svc.correlation_s)
    sigma = svc.volatility * np.sqrt(1 - a**2)
    noise = rng.standard_normal(t.size) * sigma
    x = np.empty(t.size)
    x[0] = 0.0
    for i in range(1, t.size):
        x[i] = a * x[i - 1] + noise[i]
    return np.clip(svc.mean_util + x, idle, 1.0)


def gpu_utilisation(
    cluster: GPUCluster,
    t: np.ndarray,
    training: list[TrainingJob] = (),
    inference: list[InferenceService] = (),
    seed: int | None = None,
) -> np.ndarray:
    """Average GPU power fraction (of TDP) across the whole cluster."""
    shares = sum(j.share for j in training) + sum(s.share for s in inference)
    if shares > 1 + 1e-9:
        raise ValueError(f"workload shares add up to {shares:.2f} > 1")
    rng = np.random.default_rng(seed)
    idle = cluster.idle_fraction
    util = np.full(t.size, idle * (1 - shares))
    for job in training:
        util += job.share * training_utilisation(job, t, idle, rng)
    for svc in inference:
        util += svc.share * inference_utilisation(svc, t, idle, rng)
    return util


def it_power_mw(cluster: GPUCluster, util: np.ndarray) -> np.ndarray:
    """IT power: GPUs plus server overhead (half fixed, half load-proportional)."""
    gpu = cluster.peak_gpu_mw * util
    overhead = cluster.server_overhead * cluster.peak_gpu_mw * (0.5 + 0.5 * util)
    return gpu + overhead
