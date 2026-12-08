"""Folders of the installed package, computed from this one file.

Every other module takes the folders it needs from here, so a module can move to another subpackage
without its paths changing.
"""

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
ML_DIR = PACKAGE_DIR / "ml"
WORKERS_DIR = ML_DIR / "workers"
FAMILIES_DIR = ML_DIR / "families"
COMPONENTS_DIR = ML_DIR / "components"
EXAMPLES_DIR = ML_DIR / "examples"
WEB_DIR = PACKAGE_DIR / "web"
