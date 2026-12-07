#!/usr/bin/env python
# the facetselfcal command: a small parent process that runs facetselfcal in a child process
from facetselfcal.supervisor import main as run_facetselfcal
import os
import sys

if __name__ == "__main__":
    # Required for running with relative imports
    current_dir = os.path.dirname(os.path.abspath(__file__))
    sys.path.append(current_dir)

    run_facetselfcal()
