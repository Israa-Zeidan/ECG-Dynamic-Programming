
from pathlib import Path
from src.pipeline import run_pipeline

# Find all ECG records in the dataset folder
PROJECT_DIR = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_DIR / "dataset"

record_files = sorted(DATASET_DIR.glob("*.hea"))
record_ids = [file.stem for file in record_files]

print(f"Found {len(record_ids)} ECG records.")

successful = []
failed = []

# Process every record automatically
for record_id in record_ids:
    print("\n" + "=" * 45)
    print(f"Processing record {record_id}...")

    try:
        run_pipeline(record_id)
        successful.append(record_id)

    except Exception as error:
        print(f"Failed record {record_id}: {error}")
        failed.append(record_id)

print("\n" + "=" * 45)
print("BATCH EXPORT COMPLETED")
print(f"Successfully processed: {len(successful)}")
print(f"Failed: {len(failed)}")

if failed:
    print("Failed record IDs:", failed)

print("\nCheck the results folder for the CSV files.")
