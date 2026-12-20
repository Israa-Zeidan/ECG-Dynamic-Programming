
import csv
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_DIR / "results"


def save_features(record_id, sampling_rate, features):
    RESULTS_DIR.mkdir(exist_ok=True)

    output_path = RESULTS_DIR / f"adaptive_features_{record_id}.csv"

    fieldnames = [
        "record_id",
        "sampling_rate",
        "window_number",
        "mean_rr",
        "std_rr",
        "mean_hr",
        "std_hr",
        "mean_successive_rr_difference"
    ]

    with open(output_path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()

        for index, feature in enumerate(features, start=1):
            writer.writerow({
                "record_id": str(record_id),
                "sampling_rate": sampling_rate,
                "window_number": index,
                **feature
            })

    print(f"Adaptive features saved to: {output_path}")
