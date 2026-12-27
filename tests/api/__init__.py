"""Optional integration suite; keep standard-library-only core discovery usable."""

import unittest
from importlib.util import find_spec

if find_spec("fastapi") is None:
    raise unittest.SkipTest("Install .[api,test] to run the service tests")
