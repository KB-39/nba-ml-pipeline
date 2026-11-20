import os
from pathlib import Path

# --- DIRECTORY STRUCTURE ---
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

for directory in [RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, REPORTS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# --- REAL NBA SEASON SETTINGS (100% Real Box Scores) ---
TRAIN_SEASONS = ["2024-25"]
TEST_SEASONS = ["2025-26"]
CURRENT_SEASON = ["2026-27"]

ALL_SEASONS = TRAIN_SEASONS + TEST_SEASONS + CURRENT_SEASON

# --- FEATURES ---
ROLLING_WINDOW_SIZE = 10

ADVANCED_METRICS = [
    "ORtg", 
    "DRtg", 
    "eFG_pct", 
    "PACE"
]
