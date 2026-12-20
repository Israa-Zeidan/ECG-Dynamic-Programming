
from pathlib import Path
import wfdb


# Project and dataset paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "dataset"


def load_ecg_record(record_id):
    """
    Load an ECG record from the MIT-BIH dataset.

    Parameters:
        record_id: ECG record number, e.g. 100 or 207.

    Returns:
        ecg_signal: ECG signal as a NumPy array.
        sampling_rate: Sampling frequency in Hz.
        channel_names: Names of the ECG channels.
    """

    record_id = str(record_id).strip()
    record_path = DATASET_DIR / record_id

    # Check whether the record exists
    if not (record_path.with_suffix(".hea")).exists():
        raise FileNotFoundError(
            f"Record {record_id} was not found in the dataset folder."
        )

    # Load the ECG record
    record = wfdb.rdrecord(str(record_path))

    ecg_signal = record.p_signal
    sampling_rate = record.fs
    channel_names = record.sig_name

    print(f"\nECG record {record_id} loaded successfully.")
    print(f"Sampling rate: {sampling_rate} Hz")
    print(f"Number of samples: {len(ecg_signal)}")
    print(f"Channels: {channel_names}")

    return ecg_signal, sampling_rate, channel_names
