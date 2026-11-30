"""
Generate test/dummy data for WIM Framework testing.
Maak CSV files met minimale test data voor notebooks.

Run dit script uit de project root:
    python generate_test_data.py
"""

import sys
from pathlib import Path

# Setup path
PROJECT_ROOT = Path.cwd()
SRC_PATH = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_PATH))

import polars as pl

# ============================================================
# CREATE DATA DIRECTORY
# ============================================================

DATA_DIR = PROJECT_ROOT / "data" / "test"
DATA_DIR.mkdir(parents=True, exist_ok=True)

print(f"Test data directory: {DATA_DIR}\n")

# ============================================================
# 1. COREBESTAND (geldige data met acadplan en subplan_id)
# ============================================================

print("Genereren: corebestand.csv")

corebestand = pl.DataFrame({
    "vcode": [1, 5, 10, 15, 20, 25, 30, 35, 40, 45],
    "study_year": [2024, 2024, 2024, 2024, 2024, 2025, 2025, 2025, 2025, 2026],
    "institution_id": ["UvA"] * 10,
    "faculty": ["FEB", "FEB", "FEB", "FNWI", "FNWI", "FEB", "FNWI", "LAW", "LAW", "FEB"],
    "type_he": ["B", "M", "B", "M", "B", "B", "M", "B", "M", "B"],
    "program_id": [1001, 1002, 1001, 2001, 2002, 1003, 2003, 3001, 3002, 1004],
    "program": [
        "Bedrijfskunde",
        "MBA",
        "Bedrijfskunde",
        "Informatica",
        "Physics",
        "Commerciële Economie",
        "AI Master",
        "Law",
        "Corporate Law",
        "Economics",
    ],
    "fixus": [False, True, False, True, False, False, True, False, True, False],
    "origin": ["NL", "EEA", "nonEEA", "NL", "EEA", "nonEEA", "NL", "EEA", "nonEEA", "NL"],
    "status": ["enrolled"] * 10,
    "count": [100, 50, 95, 75, 30, 120, 80, 60, 40, 110],
    "acadplan": ["ACAD001", "ACAD002", "ACAD001", "ACAD003", "ACAD004", "ACAD005", "ACAD006", "ACAD007", "ACAD008", "ACAD009"],
    "subplan_id": [101, 201, 101, 301, 401, 501, 601, 701, 801, 901],
})

corebestand.write_csv(DATA_DIR / "corebestand.csv")
print(f"  ✓ {len(corebestand)} rijen\n")

# ============================================================
# 2. PRIOR TABLE
# ============================================================

print("Genereren: prior_table.csv")

prior_table = pl.DataFrame({
    "study_year": [2024, 2024, 2024, 2024, 2024, 2024, 2024, 2024, 2025, 2026],
    "type_he": ["B", "M", "B", "M", "B", "B", "M", "B", "M", "B"],
    "faculty": ["FEB", "FEB", "FEB", "FNWI", "FNWI", "FEB", "FNWI", "LAW", "LAW", "FEB"],
    "program_id": [1001, 1002, 1001, 2001, 2002, 1003, 2003, 3001, 3002, 1004],
    "program": [
        "Bedrijfskunde",
        "MBA",
        "Business Analytics",
        "Informatica",
        "Physics",
        "Commerciële Economie",
        "AI Master",
        "Law",
        "Corporate Law",
        "Economics",
    ],
    "track_id_type": ["acadplan", "acadplan", "acadplan", "acadplan", "acadplan", "acadplan", "acadplan", "acadplan", "acadplan", "acadplan"],
    "track_id": ["NL;NL_2", "ACAD002", "EN", "ACAD003", "ACAD004", "ACAD005", "ACAD006", "ACAD007", "ACAD008", "ACAD009"],
    "track": ["Track A", "Track B", "Track A", "Track C", "Track D", "Track E", "Track F", "Track G", "Track H", "Track I"],
    "fixus": [False, True, False, True, False, False, True, False, True, False],
    "prior_mean": [350.0, 150.0, 350.0, 300.0, 250.0, 300.0, 200.0, 100.0, 120.0, 280.0],
    "prior_var": [50.0, 30.0, 50.0, 40.0, 35.0, 40.0, 30.0, 20.0, 25.0, 45.0],
})

prior_table.write_csv(DATA_DIR / "prior_table.csv")
print(f"  ✓ {len(prior_table)} rijen\n")

# ============================================================
# SUMMARY
# ============================================================

print("=" * 70)
print("TEST DATA GEGENEREERD")
print("=" * 70)
print(f"\nLocatie: {DATA_DIR}\n")
print("Bestanden:")

for file in sorted(DATA_DIR.glob("*.csv")):
    df = pl.read_csv(file)
    print(f"  • {file.name:35} ({df.height} rows, {df.width} cols)")

print(f"\nTotal: {len(list(DATA_DIR.glob('*.csv')))} CSV files\n")
print("Je kan deze files nu laden in notebooks met:")
print("  df = pl.read_csv('data/test/corebestand.csv')")
print("  prior = pl.read_csv('data/test/prior_table.csv')")
