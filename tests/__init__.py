"""Makes `python -m unittest tests.test_xxx` work: the test modules import `_common` as a top-level module."""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
