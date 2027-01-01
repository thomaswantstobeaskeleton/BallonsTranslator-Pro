"""Pytest configuration for this repository.

Some files named `test_*.py` are utility scripts/helpers rather than pytest
test modules and require runtime parameters (not pytest fixtures). Exclude them
from pytest collection so CI/local `pytest` runs execute only real tests.
"""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="session", autouse=True)
def qt_application():
    """Keep Qt alive for widgets and font metrics, including headless CI."""
    from qtpy.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


collect_ignore = [
    "scripts/test_manga_sources.py",
    "utils/translator_test.py",
]
