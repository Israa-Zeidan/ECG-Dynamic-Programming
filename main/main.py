
from src.pipeline import run_pipeline


def main():

    print("\n======================================")
    print("          ECG RHYTHM ANALYSIS")
    print("======================================")

    print("\nMIT-BIH Arrhythmia Database")

    while True:

        record_id = input(
            "\nEnter ECG record number (or 'exit' to quit): "
        ).strip()

        if record_id.lower() == "exit":
            print("\nExiting program. Goodbye!")
            break

        if not record_id.isdigit():
            print("Invalid input. Please enter a record number.")
            continue

        try:

            print(f"\nProcessing record {record_id}...")

            results = run_pipeline(record_id)

            print("\n======================================")
            print("          PROCESSING RESULTS")
            print("======================================")

            print("Record:", results["record_id"])
            print("Detected R-peaks:", len(results["r_peaks"]))
            print("Feature windows:", len(results["features"]))

            print("\nFeature sequence successfully generated.")
            print("Ready for DP classification.")

        except FileNotFoundError as error:
            print("\nError:", error)

        except Exception as error:
            print("\nProcessing failed:", error)


if __name__ == "__main__":
    main()
