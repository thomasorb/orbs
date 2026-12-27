"""Configuration of the ORBS test suite.

Run with::

    pytest tests                      # check against the reference values
    pytest tests --runslow            # also run the reduction chain (minutes)
    pytest tests --update-reference   # rewrite the reference values
"""
import os
import sys
import warnings

import matplotlib
matplotlib.use('Agg')

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from refcheck import (  # noqa: E402,F401
    add_option, ref, _reference_store, check_fit)


def pytest_addoption(parser):
    add_option(parser)
    parser.addoption('--runslow', action='store_true', default=False,
                     help='also run the slow tests')


def pytest_configure(config):
    config.addinivalue_line('markers', 'slow: slow test (run with --runslow)')


def pytest_collection_modifyitems(config, items):
    if config.getoption('--runslow'):
        return
    skip_slow = pytest.mark.skip(reason='slow test: use --runslow to run it')
    for item in items:
        if 'slow' in item.keywords:
            item.add_marker(skip_slow)


@pytest.fixture(autouse=True)
def _quiet_and_seeded():
    """Seed the legacy numpy generator (its stream is stable across numpy
    versions) and silence the numerous runtime warnings."""
    np.random.seed(12345)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        yield
