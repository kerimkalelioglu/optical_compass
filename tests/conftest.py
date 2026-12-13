"""Test set-up: the app runs headless, with a private settings folder (real settings are never touched)."""
import os
import sys
import tempfile

import pytest

# must be set before main.py is imported: it reads APPDATA at import time
os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")
os.environ["APPDATA"] = tempfile.mkdtemp(prefix="opticalcompass-test-")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))
sys.path.insert(0, os.path.dirname(__file__))


@pytest.fixture(scope="session")
def qapp():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture
def clean_settings():
    """Each test starts without a settings file."""
    import main
    for suffix in ("", ".damaged", ".tmp"):
        try:
            os.remove(main.SETTINGS_FILE + suffix)
        except FileNotFoundError:
            pass
    return main.SETTINGS_FILE
