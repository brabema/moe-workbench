"""python3 -m moeatlas: the headless command line (see moeatlas.cli)."""
import sys

from .cli import main

sys.exit(main())
