
from src.ecg_loader import load_ecg_record
from src.peak_detection import detect_r_peaks_adaptive
from src.feature_extraction import extract_features
from src.results_saver import save_features

def run_pipeline(record_id):

    print("\n===================================")
    print("       ECG PROCESSING PIPELINE")
    print("===================================")

    print(f"\nSelected record: {record_id}")

    # 1. Load ECG
    ecg_signal, fs, channel_names = load_ecg_record(record_id)

    # 2. Detect R-peaks using the adaptive detector
    # The adaptive detector performs its own bandpass filtering.
    r_peaks = detect_r_peaks_adaptive(
        ecg_signal,
        fs,
        channel_index=0
    )

    # 3. Extract features
    features = extract_features(
        r_peaks,
        fs,
        window_size=10
    )
    save_features(record_id, fs, features)

    # 4. Prepare output for Member 2
    results = {
        "record_id": str(record_id),
        "sampling_rate": fs,
        "channel_names": channel_names,
        "r_peaks": r_peaks,
        "features": features
    }

    print("\n===================================")
    print("       PIPELINE COMPLETED")
    print("===================================")

    print(f"Record: {record_id}")
    print(f"Detected R-peaks: {len(r_peaks)}")
    print(f"Extracted feature windows: {len(features)}")
    print("\nAdaptive detector used.")
    print("Feature sequence is ready for Member 2.")

    return results
