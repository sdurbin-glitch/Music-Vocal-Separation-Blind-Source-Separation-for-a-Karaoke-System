"""Repository-relative locations shared by the experiment commands."""
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent
DATA = DATA_DIR / "musdb18hq"
RESULTS = DATA_DIR.parent / "results"
CACHE = RESULTS / "cache"
MANIFEST = DATA_DIR / "test_subset.json"
ICA_LOG = RESULTS / "ica.txt"
