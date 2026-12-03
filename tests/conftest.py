"""Suite-wide test configuration."""

import sys

import pytest


def pytest_configure(config: pytest.Config) -> None:
    """Turn the slow-test watchdog off where printing its report crashes Python.

    ``faulthandler_timeout`` prints where a test is after five minutes. The
    printing is done by a second thread that reads the running thread's frames
    while they change, and on CPython 3.12 that read crashes the interpreter
    with a segmentation fault (20 of 30 single reports on 3.12.3, none of 30 on
    3.13; the suite's own crashes were on 3.12.16). A slow test then failed the
    whole run with exit code 139. From 3.13 the report is safe and stays on.
    """
    if sys.version_info < (3, 13):
        plugin = config.pluginmanager.get_plugin("faulthandler")
        if plugin is not None:
            config.pluginmanager.unregister(plugin)
