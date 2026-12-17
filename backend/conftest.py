"""Pytest conftest for the GeoLens backend.

Mirrors `main.py`'s own `sys.path.insert(HERE)` so `from services import …`
works in the tests the same way it does in the running app.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


def pytest_addoption(parser):
    parser.addoption(
        "--runslow", action="store_true", default=False,
        help="Also run tests marked @pytest.mark.slow",
    )
    parser.addoption(
        "--runnet", action="store_true", default=False,
        help="Also run tests marked @pytest.mark.network (hits real services)",
    )


def pytest_collection_modifyitems(config, items):
    import pytest

    skip_slow = pytest.mark.skip(reason="need --runslow")
    skip_net  = pytest.mark.skip(reason="need --runnet")
    runslow   = config.getoption("--runslow")
    runnet    = config.getoption("--runnet")

    for item in items:
        if "slow" in item.keywords and not runslow:
            item.add_marker(skip_slow)
        if "network" in item.keywords and not runnet:
            item.add_marker(skip_net)
