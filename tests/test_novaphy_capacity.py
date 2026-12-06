"""Tests for the NovaPhy constraint-capacity guard without a GPU runtime."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def capacity_module(monkeypatch):
    monkeypatch.setitem(sys.modules, "novaphy", SimpleNamespace())
    path = Path(__file__).resolve().parents[1] / "adapters/novaphy/substeps.py"
    spec = importlib.util.spec_from_file_location("novaphy_substeps_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Solver:
    def __init__(self, capacity, counts):
        self.settings = SimpleNamespace(njmax=capacity)
        self.diagnostics = SimpleNamespace(nefc=SimpleNamespace(numpy=lambda: np.array(counts)))
        self.steps = 0

    def step(self):
        self.steps += 1


def test_capacity_checks_all_worlds_and_rejects_full_buffer(capacity_module):
    solver = Solver(10, [2, 9])
    capacity_module.check_constraint_capacity(solver, 1)
    solver.diagnostics.nefc = SimpleNamespace(numpy=lambda: np.array([2, 10]))
    with pytest.raises(ValueError, match=r"substep 2, world 1: requested 10, capacity 10"):
        capacity_module.check_constraint_capacity(solver, 2)
    solver.settings.njmax = None
    capacity_module.check_constraint_capacity(solver, 3)


def test_monitor_restores_step_after_failure(capacity_module):
    solver = Solver(3, [0])
    with pytest.raises(ValueError, match="substep 2"):
        with capacity_module.monitor_constraint_capacity(solver):
            solver.step()
            solver.diagnostics.nefc = SimpleNamespace(numpy=lambda: np.array([3]))
            solver.step()
    solver.step()
    assert solver.steps == 3
