import sys
import types
from pathlib import Path

import pytest

# verifiers imports two Unix-only modules (fcntl, termios) for its sandbox runtimes.
# The task code never calls them, so on Windows we stub them just so the taskset
# module can be imported and its reward methods tested.
if sys.platform == "win32":
    for _name in ("fcntl", "termios"):
        sys.modules.setdefault(_name, types.ModuleType(_name))

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"


@pytest.fixture(scope="session")
def dataset():
    if not (RAW / "spectra.rda").exists():
        pytest.skip("run scripts/fetch_data.py first")
    from mutsig_env import data

    return data.load(RAW, download=False)
