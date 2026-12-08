"""Shared pytest config. Registers the `slow` marker (large shape-zoo cases).

Slow tests are skipped unless `--runslow` is given or RUNBRIEF_SLOW=1 is set, so the default
`uv run pytest -q` stays fast.
"""
import os

import pytest


def pytest_addoption(parser):
    parser.addoption("--runslow", action="store_true", default=False,
                     help="run tests marked @pytest.mark.slow (large shape-zoo cases)")


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: large shape-zoo case, run with --runslow")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--runslow") or os.environ.get("RUNBRIEF_SLOW") == "1":
        return
    skip = pytest.mark.skip(reason="slow: use --runslow or RUNBRIEF_SLOW=1")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)
