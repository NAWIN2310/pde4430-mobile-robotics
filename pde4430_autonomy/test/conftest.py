"""Make the source package and this test folder importable without a colcon install."""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for path in (os.path.normpath(os.path.join(HERE, '..')), HERE):
    if path not in sys.path:
        sys.path.insert(0, path)
