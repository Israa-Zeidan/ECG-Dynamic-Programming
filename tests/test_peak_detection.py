import unittest
import numpy as np

from src.peak_detection import detect_r_peaks_adaptive


class TestAdaptivePeakDetection(unittest.TestCase):

    def setUp(self):
        self.sampling_rate = 360
        self.duration_seconds = 10

        # Create a synthetic ECG-like signal
        self.signal = np.zeros(
            self.sampling_rate * self.duration_seconds,
            dtype=float
        )

        sample_numbers = np.arange(len(self.signal))

        # Add one QRS-like peak every second
        for beat_time in range(1, self.duration_seconds):
            center = beat_time * self.sampling_rate

            qrs = np.exp(
                -0.5 * ((sample_numbers - center) / 5.0) ** 2
            )

            self.signal += qrs

    def test_detector_returns_numpy_array(self):
        peaks = detect_r_peaks_adaptive(
            self.signal,
            self.sampling_rate
        )

        self.assertIsInstance(peaks, np.ndarray)

    def test_peaks_are_integer_indices(self):
        peaks = detect_r_peaks_adaptive(
            self.signal,
            self.sampling_rate
        )

        self.assertTrue(
            np.issubdtype(peaks.dtype, np.integer)
        )

    def test_peaks_are_within_signal_bounds(self):
        peaks = detect_r_peaks_adaptive(
            self.signal,
            self.sampling_rate
        )

        self.assertTrue(np.all(peaks >= 0))
        self.assertTrue(np.all(peaks < len(self.signal)))

    def test_peaks_are_sorted_and_unique(self):
        peaks = detect_r_peaks_adaptive(
            self.signal,
            self.sampling_rate
        )

        if len(peaks) > 1:
            self.assertTrue(np.all(np.diff(peaks) > 0))

    def test_refractory_period_is_respected(self):
        peaks = detect_r_peaks_adaptive(
            self.signal,
            self.sampling_rate
        )

        minimum_gap = int(0.20 * self.sampling_rate)

        if len(peaks) > 1:
            self.assertTrue(
                np.all(np.diff(peaks) >= minimum_gap)
            )

    def test_detector_finds_peaks(self):
        peaks = detect_r_peaks_adaptive(
            self.signal,
            self.sampling_rate
        )

        self.assertGreater(len(peaks), 0)

    def test_detector_handles_two_channel_signal(self):
        two_channel_signal = np.column_stack(
            [
                np.zeros_like(self.signal),
                self.signal
            ]
        )

        peaks_1d = detect_r_peaks_adaptive(
            self.signal,
            self.sampling_rate
        )

        peaks_channel_1 = detect_r_peaks_adaptive(
            two_channel_signal,
            self.sampling_rate,
            channel_index=1
        )

        np.testing.assert_array_equal(
            peaks_1d,
            peaks_channel_1
        )


if __name__ == "__main__":
    unittest.main()