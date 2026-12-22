
import numpy as np


def extract_features(r_peaks, sampling_rate, window_size=10):
    """
    Extract RR interval and heart-rate features in windows.

    Parameters:
        r_peaks: Sample positions of detected R-peaks.
        sampling_rate: ECG sampling frequency in Hz.
        window_size: Number of RR intervals per feature window.

    Returns:
        features: List of dictionaries, one per complete window.
    """

    r_peaks = np.asarray(r_peaks)

    if int(window_size) != window_size or window_size < 1:
        raise ValueError("window_size must be a positive integer.")

    if len(r_peaks) < 2:
        raise ValueError("Not enough R-peaks to calculate RR intervals.")

    # Calculate RR intervals in seconds
    rr_intervals = np.diff(r_peaks) / sampling_rate

    # Calculate instantaneous heart rate in BPM
    heart_rates = 60 / rr_intervals

    features = []

    # Divide RR intervals into non-overlapping windows
    for start in range(0, len(rr_intervals) - window_size + 1, window_size):
        end = start + window_size

        rr_window = rr_intervals[start:end]
        hr_window = heart_rates[start:end]

        # Mean absolute difference between consecutive RR intervals
        successive_rr_diff = np.abs(np.diff(rr_window))

        window_features = {
            "mean_rr": float(np.mean(rr_window)),
            "std_rr": float(np.std(rr_window)),
            "mean_hr": float(np.mean(hr_window)),
            "std_hr": float(np.std(hr_window)),
            "mean_successive_rr_difference": float(
                np.mean(successive_rr_diff)
            )
        }

        features.append(window_features)

    print("Feature extraction completed successfully.")
    print(f"Total RR intervals: {len(rr_intervals)}")
    print(f"Total feature windows: {len(features)}")

    return features
