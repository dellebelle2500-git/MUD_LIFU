"""Repository root for the figure scripts. Run every script from the repository root, for example
    python scripts/fig3a_craving_vas.py
so that the relative folders figs/, maps/, nas/ and assets/ resolve there."""
from pathlib import Path
ROOT = str(Path(__file__).resolve().parents[1])
DATA = f"{ROOT}/data"
