"""Shared configuration for the Dunnhumby survival analysis pipeline."""
from pathlib import Path
import sys

# Shared daily-clock and forecasting helpers live in the repository scripts folder.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))

ROOT = Path(__file__).resolve().parent.parent
# Parent of the repo clone: raw files live in a `data/`
# folder NEXT TO the repository (kept out of version control by location).
WORKSPACE_DIR = ROOT.parent.parent

DATA_DIR = WORKSPACE_DIR / "data" / "dunnhumby"
PROCESSED_DIR = ROOT / "processed"
ARTIFACTS_DIR = ROOT / "artifacts"

PROCESSED_DIR.mkdir(exist_ok=True, parents=True)
ARTIFACTS_DIR.mkdir(exist_ok=True, parents=True)

SYNTHETIC_EPOCH = "2017-01-01"
MAX_DAY = 711
# Fixed two-week operational allowance, not a claim about permanent loss.
CHURN_WINDOW = 14
RANDOM_STATE = 42

# Landmark for the survival analysis. Features are built from DAY <= LANDMARK_DAY only;
# the survival target is measured from LANDMARK_DAY forward. Chosen to leave
# MAX_DAY - LANDMARK_DAY = 211 days of follow-up, which is comfortably > CHURN_WINDOW.
LANDMARK_DAY = 500
