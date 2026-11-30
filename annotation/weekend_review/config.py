"""config.py - fixed parameters of weekend review package v1 (lab-side scripts only).

Changing any value here after the frame is frozen changes the sampling design: bump DATASET_VERSION.
The review app does NOT import this file (it is stdlib-only and ships alone); the values it
needs travel inside the package manifests.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent            # annotation/weekend_review/
REPO = HERE.parents[1]
SOURCING = REPO / "sourcing"
APP_DIR = HERE / "app"
if str(SOURCING) not in sys.path:                 # common.py, category_rules.py, s10_speaker_link.py
    sys.path.insert(0, str(SOURCING))
if str(APP_DIR) not in sys.path:                  # backend.schema (shared validation, stdlib-only)
    sys.path.insert(0, str(APP_DIR))

DATASET_VERSION = "weekend_review_v1"
PACKAGE_NAME = "weekend_review_v1"

SR = 16000
WINDOW_S = 20.0          # scoring region length
CONTEXT_S = 5.0          # up to this much context on each side (less at recording boundaries)
SEED = 20261126          # all random draws derive from this (see rng_for)

# ---------------------------------------------------------------- Queue A (statistical)
OV_HIGH_S = 2.0          # predicted overlap >= this inside a window -> density 'ov_high'
MIN_PER_OV_SUBSTRATUM = 3
ALLOC_A = {              # category: (overlap windows, non-overlap windows)
    "main_overlap": (120, 40),
    "secondary_overlap": (70, 30),
    "diversity": (60, 30),
    "review": (30, 10),
    "release_anchor": (5, 5),
}
N_DOUBLE_CODE = 40       # first N clips of the prefix-safe order are double-coded
N_GOLD = 10              # stratified random subset of Queue A for detailed (gold) annotation
REPORT_SUBSET_CSV = "categories_2026-11-26.csv"   # the 245-recording report, for domain estimates

# ---------------------------------------------------------------- Queue B (targeted, NOT a probability sample)
QUEUE_B_QUOTAS = {       # selection_reason: target clips (order = priority when filling)
    "new_source_tpr": 20,
    "new_source_triple_trouble": 20,
    "independent_programme": 20,
    "difficult_acoustics": 15,
    "high_concurrency": 15,
    "code_switching": 10,
}
QUEUE_B_TOTAL = 100
TPR_CHANNEL_HINTS = ("TPR",)                 # channel title substrings identifying TPR Pod
TRIPLE_TROUBLE_HINTS = ("Triple Trouble",)

# ---------------------------------------------------------------- Queue C (speaker verification)
QUEUE_C_MIX = {
    "reference": 15,         # clean single-speaker reference clips
    "cross_session": 15,     # high-similarity candidate match in a different recording
    "uncertain": 10,         # borderline similarity
    "overlap_pair": 10,      # two candidate speakers active during predicted overlap
}
QUEUE_C_TOTAL = 50
EMB_MIN_TURN_S = 1.5
EMB_MAX_PER_SPEAKER_S = 30.0
SIM_HIGH = 0.70          # starting points; recorded in the design file, calibrated by Queue C itself
SIM_BORDER = (0.50, 0.70)

# ---------------------------------------------------------------- analytics
BOOTSTRAP_B = 2000
SMALL_STRATUM_RECORDINGS = 5     # fewer distinct recordings than this -> CI flagged unreliable
AGREEMENT_GRID_S = 0.01


def rng_for(tag):
    """Independent, reproducible random generator per named purpose (e.g. 'sample_a:S03')."""
    import hashlib
    import random
    h = int.from_bytes(hashlib.sha256(f"{SEED}:{tag}".encode()).digest()[:8], "big")
    return random.Random(h)


def review_root():
    """<corpus>/review/v1 on the lab PC. Imports common lazily (common creates corpus folders on import)."""
    from common import ROOT
    p = ROOT / "review" / "v1"
    for sub in ("frame", "selection", "package", "import", "reports"):
        (p / sub).mkdir(parents=True, exist_ok=True)
    return p
