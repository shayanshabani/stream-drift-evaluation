# CS533 Information Retrieval Systems, Fall 2026, Assignment No. 3
# Mohammadshayan Shabani (22601496), m.shabani@bilkent.edu.tr

"""Shared settings for all parts of the assignment.

Every script imports this module first. It also sets CAPYMOA_DATASETS_DIR so
the real datasets are always downloaded into <repo>/data, no matter which
folder the scripts are started from.
"""

import os
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"                 # real datasets (auto-downloaded)
SYNTHETIC_DIR = DATA_DIR / "synthetic"       # generated ARFF + drift JSON files
REPORT_DIR = ROOT_DIR / "report"             # one folder per part: README + tables + figures

# Must be set before capymoa.datasets is used.
os.environ.setdefault("CAPYMOA_DATASETS_DIR", str(DATA_DIR))

# ---------------------------------------------------------------- streams
N_INSTANCES = 100_000                        # every stream is cut to this length
DRIFT_POSITIONS = [20_000, 40_000, 60_000, 80_000]
GRADUAL_WIDTH = 5_000

REAL_STREAMS = ["CovtypeNorm", "Airlines"]
SYNTHETIC_STREAMS = ["S1_AGR_Abrupt", "S2_SEA_Gradual", "S3_LED_Mixed"]
ALL_STREAMS = REAL_STREAMS + SYNTHETIC_STREAMS

# ---------------------------------------------------------------- evaluation
WINDOW_SIZE = 5_000                          # N / 20 windows for prequential accuracy
RANDOM_SEED = 1
ENSEMBLE_SIZE = 10
MAX_DETECTION_DELAY = 1_000                  # acceptance window after a drift ends


def ensure_dirs():
    """Create the data folders if they do not exist yet."""
    for d in (DATA_DIR, SYNTHETIC_DIR):
        d.mkdir(parents=True, exist_ok=True)


def part_dirs(part):
    """Output folders of one part, e.g. part_dirs("part3_1").

    Returns (tables_dir, figures_dir) inside report/<part>/, next to the
    write-up of that part. The tables folder is created here; the figures
    folder is created when the first figure is saved.
    """
    tables = REPORT_DIR / part / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    return tables, REPORT_DIR / part / "figures"
