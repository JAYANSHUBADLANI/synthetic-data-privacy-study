"""Repository-relative locations."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
CACHE = ROOT / "data" / "cache"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
CONFIG = ROOT / "config" / "study.yaml"
