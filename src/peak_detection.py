
# import numpy as np
# from scipy.signal import find_peaks


# def detect_r_peaks(filtered_signal, sampling_rate, channel_index=0):
#     """
#     Detect R-peaks in a filtered ECG signal.

#     Parameters:
#         filtered_signal: Preprocessed ECG signal (samples x channels).
#         sampling_rate: Sampling frequency in Hz.
#         channel_index: ECG channel to use (0 = MLII).

#     Returns:
#         peaks: Sample positions of detected R-peaks.
#     """

#     filtered_signal = np.asarray(filtered_signal)

#     # Select the MLII channel by default
#     ecg_channel = filtered_signal[:, channel_index]

#     # Minimum distance between consecutive peaks: 0.25 seconds
#     min_distance = int(0.25 * sampling_rate)

#     # Detect R-peaks
#     peaks, properties = find_peaks(
#         ecg_channel,
#         distance=min_distance,
#         prominence=0.5
#     )

#     print("R-peak detection completed successfully.")
#     print(f"Number of detected R-peaks: {len(peaks)}")

#     return peaks


import numpy as np
import wfdb
import wfdb.processing

from scipy.signal import butter, sosfiltfilt, find_peaks
from scipy.ndimage import uniform_filter1d

def enforce_refractory(peaks, signal, min_gap):
    """
    Remove peaks closer than min_gap samples to the previous kept peak.
    When two peaks conflict, the one with the larger |signal| is kept.
    """
    kept = []
    for p in np.sort(peaks):
        if not kept or p - kept[-1] >= min_gap:
            kept.append(p)
        elif abs(signal[p]) > abs(signal[kept[-1]]):
            kept[-1] = p
    return np.asarray(kept, dtype=int)

def detect_r_peaks_adaptive(
    ecg_signal,
    sampling_rate,
    channel_index=0
):
    """
    Detect R-peaks using a simplified adaptive QRS detector.

    Steps:
    1. QRS-focused bandpass filtering.
    2. Derivative and squaring.
    3. Moving-window integration.
    4. Adaptive signal/noise thresholding.
    5. R-peak localization.
    """

    ecg_signal = np.asarray(ecg_signal)

    if ecg_signal.ndim == 2:
        ecg_channel = ecg_signal[:, channel_index]
    else:
        ecg_channel = ecg_signal

    # 1. Bandpass filter: 5-18 Hz
    sos = butter(
        2,
        [5, 18],
        btype="bandpass",
        fs=sampling_rate,
        output="sos"
    )

    filtered = sosfiltfilt(sos, ecg_channel)

    # 2. Derivative
    derivative = np.diff(
        filtered,
        prepend=filtered[0]
    )

    # 3. Squaring
    squared = derivative ** 2

    # 4. Moving-window integration (150 ms)
    integration_size = int(0.150 * sampling_rate)

    integrated = uniform_filter1d(
        squared,
        size=integration_size
    )

    # 5. Detect candidate peaks in the energy envelope
    candidate_distance = int(0.20 * sampling_rate)

    candidates, _ = find_peaks(
        integrated,
        distance=candidate_distance
    )

    if len(candidates) == 0:
        return np.array([], dtype=int)

    candidate_amplitudes = integrated[candidates]

    # Initialize adaptive signal/noise levels
    signal_level = np.percentile(
        candidate_amplitudes, 90
    )

    noise_level = np.percentile(
        candidate_amplitudes, 25
    )

    threshold = noise_level + 0.12 * (
        signal_level - noise_level
    )

    detected_qrs = []

    # 6. Adaptive threshold updating
    for candidate in candidates:

        amplitude = integrated[candidate]

        if amplitude > threshold:

            detected_qrs.append(candidate)

            signal_level = (
                0.125 * amplitude
                + 0.875 * signal_level
            )

        else:

            noise_level = (
                0.125 * amplitude
                + 0.875 * noise_level
            )

        threshold = noise_level + 0.12 * (
            signal_level - noise_level
        )

    # 7. Locate actual R-peaks in filtered ECG
    search_radius = int(0.10 * sampling_rate)

    r_peaks = []

    for qrs_candidate in detected_qrs:

        start = max(
            0,
            qrs_candidate - search_radius
        )

        end = min(
            len(filtered),
            qrs_candidate + search_radius + 1
        )

        local_signal = filtered[start:end]

        # Use absolute amplitude to handle polarity
        r_peak = start + np.argmax(
            np.abs(local_signal)
        )

        r_peaks.append(r_peak)

    # Remove duplicate peak locations
    r_peaks = np.unique(r_peaks)
    r_peaks = enforce_refractory(r_peaks, filtered, int(0.20 * sampling_rate))

    print("Adaptive QRS detection completed.")
    print(f"Detected R-peaks: {len(r_peaks)}")

    return r_peaks


def detect_r_peaks_adaptive_searchback(
    ecg_signal,
    sampling_rate,
    channel_index=0
):
    ecg_signal = np.asarray(ecg_signal)

    if ecg_signal.ndim == 2:
        ecg_channel = ecg_signal[:, channel_index]
    else:
        ecg_channel = ecg_signal

    # 1. Bandpass filtering (5–18 Hz)
    sos = butter(
        2,
        [5, 18],
        btype="bandpass",
        fs=sampling_rate,
        output="sos"
    )

    filtered = sosfiltfilt(sos, ecg_channel)

    # 2. Derivative, squaring, and moving-window integration
    derivative = np.diff(filtered, prepend=filtered[0])
    squared = derivative ** 2

    integration_size = int(0.150 * sampling_rate)

    integrated = uniform_filter1d(
        squared,
        size=integration_size
    )

    # 3. Generate candidate peaks
    candidate_distance = int(0.20 * sampling_rate)

    candidates, _ = find_peaks(
        integrated,
        distance=candidate_distance
    )

    if len(candidates) == 0:
        return np.array([], dtype=int)

    candidate_amplitudes = integrated[candidates]

    # 4. Initialize adaptive signal and noise levels
    signal_level = np.percentile(candidate_amplitudes, 90)
    noise_level = np.percentile(candidate_amplitudes, 25)

    threshold = noise_level + 0.25 * (
        signal_level - noise_level
    )

    accepted = []
    rejected = []

    # Store signal/noise estimates for search-back
    candidate_signal_levels = []
    candidate_noise_levels = []

    # 5. Primary adaptive threshold pass
    for i, candidate in enumerate(candidates):

        amplitude = integrated[candidate]

        candidate_signal_levels.append(signal_level)
        candidate_noise_levels.append(noise_level)

        if amplitude > threshold:
            accepted.append(i)

            signal_level = (
                0.125 * amplitude
                + 0.875 * signal_level
            )
        else:
            rejected.append(i)

            noise_level = (
                0.125 * amplitude
                + 0.875 * noise_level
            )

        threshold = noise_level + 0.25 * (
            signal_level - noise_level
        )

    accepted = set(accepted)
    rejected = set(rejected)

    # 6. Search-back parameters
    refractory_period = int(0.20 * sampling_rate)

    # Search-back may be triggered when an RR gap is
    # greater than 1.66 times the recent median RR.
    rr_gap_factor = 1.66

    # Secondary threshold is lower than the primary threshold.
    secondary_threshold_factor = 0.50

    # 7. Recover candidates from unusually long RR gaps
    max_iterations = len(candidates)

    for _ in range(max_iterations):

        accepted_indices = sorted(
            accepted,
            key=lambda i: candidates[i]
        )

        accepted_samples = candidates[accepted_indices]

        if len(accepted_samples) < 2:
            break

        rr_intervals = np.diff(accepted_samples)

        if len(rr_intervals) == 0:
            break

        recovered_this_iteration = False

        for gap_index in range(len(accepted_samples) - 1):

            left_sample = accepted_samples[gap_index]
            right_sample = accepted_samples[gap_index + 1]

            gap = right_sample - left_sample

            # Estimate recent RR using preceding intervals.
            start_rr = max(0, gap_index - 7)

            recent_rr = rr_intervals[start_rr:gap_index + 1]

            if len(recent_rr) == 0:
                recent_rr = rr_intervals[:min(8, len(rr_intervals))]

            median_rr = np.median(recent_rr)

            if gap <= rr_gap_factor * median_rr:
                continue

            # Rejected candidates strictly inside this gap
            candidates_in_gap = [
                i for i in rejected
                if left_sample < candidates[i] < right_sample
            ]

            if not candidates_in_gap:
                continue

            eligible_candidates = []

            for candidate_index in candidates_in_gap:

                amplitude = integrated[
                    candidates[candidate_index]
                ]

                signal_estimate = candidate_signal_levels[
                    candidate_index
                ]

                noise_estimate = candidate_noise_levels[
                    candidate_index
                ]

                secondary_threshold = (
                    noise_estimate
                    + secondary_threshold_factor
                    * (signal_estimate - noise_estimate)
                )

                if amplitude > secondary_threshold:
                    eligible_candidates.append(candidate_index)

            if not eligible_candidates:
                continue

            # Recover the strongest eligible candidate.
            best_candidate = max(
                eligible_candidates,
                key=lambda i: integrated[candidates[i]]
            )

            recovered_sample = candidates[best_candidate]

            # Avoid detections too close to existing accepted beats.
            if all(
                abs(recovered_sample - candidates[i])
                >= refractory_period
                for i in accepted
            ):
                accepted.add(best_candidate)
                rejected.remove(best_candidate)

                recovered_this_iteration = True

        if not recovered_this_iteration:
            break

    # 8. Convert accepted envelope candidates to R-peak locations
    accepted_samples = sorted(
        candidates[i] for i in accepted
    )

    search_radius = int(0.10 * sampling_rate)

    r_peaks = []

    for qrs_candidate in accepted_samples:

        start = max(0, qrs_candidate - search_radius)

        end = min(
            len(filtered),
            qrs_candidate + search_radius + 1
        )

        local_signal = filtered[start:end]

        r_peak = start + np.argmax(np.abs(local_signal))

        r_peaks.append(r_peak)

    r_peaks = np.asarray(sorted(set(r_peaks)), dtype=int)

    print("Adaptive QRS detection with search-back completed.")
    print(f"Detected R-peaks: {len(r_peaks)}")

    return r_peaks


def detect_r_peaks_xqrs(
    ecg_signal,
    sampling_rate,
    channel_index=0
):
    """
    Detect R-peaks using WFDB XQRS.
    """

    ecg_signal = np.asarray(ecg_signal)

    if ecg_signal.ndim == 2:
        ecg_channel = ecg_signal[:, channel_index]
    else:
        ecg_channel = ecg_signal

    peaks = wfdb.processing.xqrs_detect(
        sig=ecg_channel,
        fs=sampling_rate,
        learn=True,
        verbose=False
    )

    peaks = np.asarray(peaks, dtype=int)

    print("WFDB XQRS detection completed.")
    print(f"Detected R-peaks: {len(peaks)}")

    return peaks



# Keep compatibility with the existing pipeline
# Primary R-peak detector: WFDB XQRS
def detect_r_peaks(ecg_signal, sampling_rate, channel_index=0):
    return detect_r_peaks_xqrs(
        ecg_signal,
        sampling_rate,
        channel_index
    )

