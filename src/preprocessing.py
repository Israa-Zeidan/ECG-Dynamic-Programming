
import numpy as np
from scipy.signal import butter, filtfilt


def preprocess_ecg(ecg_signal, sampling_rate):
    """
    Apply high-pass and low-pass Butterworth filters to an ECG signal.

    Parameters:
        ecg_signal: ECG signal (samples x channels).
        sampling_rate: Sampling frequency in Hz.

    Returns:
        filtered_signal: Filtered ECG signal.
    """

    ecg_signal = np.asarray(ecg_signal)

    # High-pass filter: remove baseline wander below 0.5 Hz
    b_high, a_high = butter(
        4, 0.5, btype="highpass", fs=sampling_rate
    )
    high_passed = filtfilt(b_high, a_high, ecg_signal, axis=0)

    # Low-pass filter: reduce noise above 40 Hz
    b_low, a_low = butter(
        4, 40, btype="lowpass", fs=sampling_rate
    )
    filtered_signal = filtfilt(
        b_low, a_low, high_passed, axis=0
    )

    print("ECG preprocessing completed successfully.")

    return filtered_signal
