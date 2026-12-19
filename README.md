# ai-dc-grid-sim

**How does an AI datacenter look from the power grid's side, and what is the cheapest way to make it a
better-behaved load?**

Large AI training jobs run tens of thousands of GPUs in lock-step. Every GPU switches between a
compute phase near full power and a communication phase (all-reduce) at much lower power, all at the same
moment, every one or two seconds. To the grid, a campus that averages 60 MW can look like a load swinging
by **±15 MW at 0.5 Hz**, with 40 MW drops whenever the job checkpoints or crashes. Those swings
cause voltage steps, stress local equipment and can violate grid-code ramp limits.

This project simulates the whole chain at 0.1 s resolution:

```
AI workloads ─► GPU power ─► (GPU power smoothing) ─► IT power ─► UPS + cooling + aux ─► site power
                                                                                    │
                                                         (battery storage controller)
                                                                                    ▼
                                                    grid power ─► ramps, oscillations, voltage, cost
```

It then compares four strategies: **no mitigation**, **GPU-side power smoothing**, a **battery (BESS)**,
and **both combined**.

## Key results

The default scenario is 50,000 B200-class GPUs and one large training job plus inference, on a 1,500 MVA
grid connection, for one hour with two checkpoints and one job crash:

| | No mitigation | GPU smoothing | Battery (60 MW / 30 MWh) | Combined |
|---|---:|---:|---:|---:|
| Oscillation RMS, 0.1–2 Hz (MW) | 11.5 | 1.1 | **0.45** | 0.57 |
| Max ramp (MW/s) | 37.2 | 23.0 | **0.15** | 0.15 |
| Max 1-min swing (MW) | 43.4 | 44.1 | **9.0** | 9.0 |
| Time over 10 MW/min ramp limit | 31.5 % | 10.8 % | **0 %** | 0 % |
| Extra energy vs. baseline\* | — | +14.8 % | **+1.2 %** | +15.4 % |

\* adjusted for the battery's change in state of charge

![Strategy comparison](docs/img/comparison.png)

What the results show:

1. **GPU power smoothing removes the fast oscillation**, from 11.5 to 1.1 MW RMS, **but it burns about
   15 % more energy**, because GPUs are held at a power floor during communication phases. It also
   **does nothing for job crashes**: once the job stops, power has to fall to idle, and the 1-minute swing
   stays at 44 MW.
2. **A battery handles both fast oscillations and crashes**. It keeps grid ramps inside the limit 100 % of
   the time, and it costs only about 1 % in round-trip losses. It does need large power electronics
   (60 MW) relative to its energy capacity.
3. On a **weak grid during a heat wave** (500 MVA, 42 °C, `scenarios/weak_grid_hot_day.toml`), the
   unmitigated site produces **3,946 voltage steps above the 3 % limit in one hour**. Both mitigations
   remove all of them.

![Time series](docs/img/timeseries.png)

The spectrum of grid power shows the training iteration as a 0.5 Hz line with its harmonics, and how
much each strategy suppresses it:

![Spectrum](docs/img/spectrum.png)

## Install and run

Requires Python ≥ 3.11.

```bash
git clone https://github.com/KayPraktor/ai-dc-grid-sim.git
cd ai-dc-grid-sim
pip install -e ".[dev]"

dcgrid compare scenarios/training_cluster.toml --out results/
dcgrid run scenarios/weak_grid_hot_day.toml --strategy battery
pytest
```

`--out` writes `metrics.json`, a 1-second `timeseries_1s.csv`, and three figures. A one-hour run at
0.1 s resolution (36,000 steps × 4 strategies) takes about 1.5 s.

### Writing a scenario

Scenarios are TOML files. Each section maps to a dataclass, and unknown keys raise an error, so typos
don't fail silently:

```toml
[cluster]
num_gpus = 50000
gpu_tdp_w = 1000

[[workload.training]]
share = 0.85             # fraction of GPUs in this job
iteration_s = 2.0
comm_power = 0.40        # GPU power during all-reduce (fraction of TDP)
checkpoint_every_s = 900
failures_at_s = [2280]

[grid]
short_circuit_mva = 1500
ramp_limit_mw_per_min = 10

[mitigation.battery]
power_mw = 60
energy_mwh = 30
ramp_limit_mw_per_s = 0.15
```

### Using it as a library

```python
from dcgrid import Scenario, compare

scn = Scenario.from_toml("scenarios/training_cluster.toml")
scn.battery.power_mw = 30               # what if we buy a smaller battery?
results = compare(scn)
print(results["battery"].metrics["time_over_ramp_limit_pct"])
```

## Model

| Component | Model |
|---|---|
| Training job | Iterations with jitter. Compute phase at `compute_power`, communication phase at `comm_power`. Checkpoints and crashes drop to idle, followed by a restart ramp. |
| Inference | Ornstein–Uhlenbeck (mean-reverting) utilisation. |
| IT power | GPU power plus server overhead (half fixed, half load-proportional). |
| UPS | Load-dependent efficiency curve, about 97.5 % at full load and worse at light load. |
| Cooling | Heat ÷ COP, where COP falls with ambient temperature. Cooling follows the heat load through a first-order lag (thermal inertia). |
| GPU smoothing | Power floor with a hold time, plus ramp-up and ramp-down limits. |
| Battery | Rule-based controller: low-pass target → ramp limit → peak cap → SOC recovery. Power and SOC limits, round-trip losses, shortfall tracking. |
| Grid | 1-min ramp, FFT band RMS, first-order voltage step `ΔV ≈ (ΔP·cosθ + ΔQ·sinθ)/S_sc`, 15-min demand, tariff. |

### Limitations

These are first-order models, made to compare strategies, not to sign off a grid connection study.

- Voltage is a single-bus sensitivity estimate. There is no load-flow, no dynamic voltage regulation and
  no flicker (Pst) calculation.
- GPU power transitions are treated as instantaneous at 0.1 s resolution. Real sub-cycle dynamics and
  power supply behaviour are not modelled.
- The battery controller is rule-based. An MPC controller would size the battery more tightly.
- Parameters such as GPU TDP, phase powers and COP are plausible values, not vendor data.

## Project structure

```
src/dcgrid/
  workload.py   training / inference power profiles
  smoothing.py  GPU-side power floor and ramp limits
  facility.py   UPS, cooling with thermal lag, PUE
  battery.py    BESS dispatch controller
  grid.py       ramp, oscillation, voltage and cost metrics
  scenario.py   TOML loading, simulate() and compare()
  plots.py      figures
  cli.py        `dcgrid run` / `dcgrid compare`
scenarios/      ready-to-run TOML scenarios
tests/          pytest suite (30 tests)
```

## Roadmap

- [ ] Battery sizing optimiser: smallest MW and MWh that meets the grid code
- [ ] Model-predictive battery control that uses the known checkpoint schedule
- [ ] Flicker (IEC 61000-4-15 Pst) estimate
- [ ] 24-hour runs with time-of-use prices and solar on site

## License

MIT
