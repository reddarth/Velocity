"""Shared pytest fixtures for fast simulation verification."""

import pytest

from pulse.baseline import BaselinePolicy
from pulse.config import DEFAULT_CONFIG
from pulse.engine import run_simulation
from pulse.generator import Scenario, generate_scenario
from pulse.models import SimulationResult
from pulse.pulse_policy import PulsePolicy


@pytest.fixture(scope="session")
def seed42_scenario() -> Scenario:
    """Pre-generated scenario for seed 42."""
    return generate_scenario(seed=42, cfg=DEFAULT_CONFIG)


@pytest.fixture(scope="session")
def seed42_results(seed42_scenario: Scenario) -> tuple[SimulationResult, SimulationResult]:
    """Cached Baseline and Pulse runs on seed 42."""
    base_res = run_simulation(seed42_scenario, BaselinePolicy(DEFAULT_CONFIG), DEFAULT_CONFIG)
    pulse_res = run_simulation(seed42_scenario, PulsePolicy(DEFAULT_CONFIG), DEFAULT_CONFIG)
    return base_res, pulse_res
