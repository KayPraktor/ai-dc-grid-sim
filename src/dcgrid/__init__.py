"""dcgrid: simulate how AI training and inference workloads load the power grid."""

from .battery import Battery, BatteryResult, dispatch
from .facility import Facility, facility_power, pue
from .grid import GridConnection, Tariff, compute_metrics
from .scenario import STRATEGIES, Scenario, SimulationResult, compare, simulate
from .smoothing import PowerSmoothing, apply_power_smoothing
from .workload import GPUCluster, InferenceService, TrainingJob

__version__ = "0.1.0"

__all__ = [
    "STRATEGIES",
    "Battery",
    "BatteryResult",
    "Facility",
    "GPUCluster",
    "GridConnection",
    "InferenceService",
    "PowerSmoothing",
    "Scenario",
    "SimulationResult",
    "Tariff",
    "TrainingJob",
    "apply_power_smoothing",
    "compare",
    "compute_metrics",
    "dispatch",
    "facility_power",
    "pue",
    "simulate",
]
