"""The UI is optional. M1–M4 stay installable without third-party packages."""

import unittest
from importlib.util import find_spec

if not all(find_spec(name) for name in ("streamlit", "httpx", "plotly")):
    raise unittest.SkipTest("Install .[ui] to run client tests")
