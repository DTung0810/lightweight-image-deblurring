"""Fixtures use small inputs unless a target-GPU acceptance test is selected."""

from pathlib import Path

import pytest

from deblur.config import resolve_machine


def pytest_addoption(parser):
    parser.addoption("--machine-config", type=Path)
    parser.addoption("--gate-evidence", action="store_true")
    parser.addoption("--pilot-run", type=Path)
    parser.addoption("--vif-reference", type=Path)


@pytest.fixture
def target(request):
    from deblur.provenance import collect, configure_torch

    path = request.config.getoption("--machine-config")
    if path is None:
        pytest.skip("Supply --machine-config to run target GPU acceptance")
    machine = resolve_machine(path)
    device = configure_torch(machine)
    return machine, device, collect(device, machine=machine)


@pytest.fixture
def evidence(request):
    def publish(target, gate, checks, *, details=None, coverage=None):
        from deblur.tools.doctor import report

        if request.config.getoption("--gate-evidence"):
            machine, _, execution = target
            result = report(
                machine,
                gate,
                execution,
                dict.fromkeys(checks, "PASS"),
                details=details,
                coverage=coverage,
                command=f"pytest {request.node.nodeid}",
            )
            print(result)

    return publish
