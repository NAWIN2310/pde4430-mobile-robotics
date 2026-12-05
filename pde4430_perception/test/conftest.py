"""Make sibling source packages importable when tests run from the source tree (no colcon install)."""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for pkg in ('pde4430_perception', 'pde4430_tools'):
    path = os.path.normpath(os.path.join(HERE, '..', '..', pkg))
    if os.path.isdir(path) and path not in sys.path:
        sys.path.insert(0, path)
