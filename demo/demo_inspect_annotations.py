import wfdb
from collections import Counter
from pathlib import Path

# Get the project and dataset folders
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "dataset"

# Load annotations for record 100
annotations = wfdb.rdann(str(DATASET_DIR / "100"), "atr")

# Count annotation symbols
counts = Counter(annotations.symbol)

print("Heartbeat annotation distribution:")
print("-----------------------------------")

for symbol, count in counts.items():
    print(f"{symbol}: {count}")

print("\nTotal annotations:", len(annotations.sample))