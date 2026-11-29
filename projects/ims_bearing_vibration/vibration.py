from datetime import datetime
from pathlib import Path

import numpy as np


SAMPLE_RATE = 20_000
BANDS = [(20, 250), (250, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 8000), (8000, 10001)]


def read_snapshot(path):
    signal = np.loadtxt(path, dtype=np.float32, ndmin=2)
    if signal.shape[0] != 20_480:
        raise ValueError(f"Expected 20,480 samples per channel: {path}")
    return signal


def vibration_features(signal):
    centered = signal - signal.mean(axis=0)
    rms = np.sqrt(np.mean(centered ** 2, axis=0))
    frequency = np.fft.rfftfreq(len(centered), d=1 / SAMPLE_RATE)
    window = np.hanning(len(centered))
    power = np.abs(np.fft.rfft(centered * window[:, None], axis=0)) ** 2
    total = np.maximum(power[frequency >= 20].sum(axis=0), 1e-12)
    columns = [np.log(np.maximum(rms, 1e-9))]
    for low, high in BANDS:
        band_power = power[(frequency >= low) & (frequency < high)].sum(axis=0)
        columns.append(np.log(np.maximum(band_power / total, 1e-8)))
    return np.column_stack(columns)


def files_in(run):
    paths, times = [], []
    for path in sorted(Path(run).iterdir()):
        if not path.is_file():
            continue
        try:
            timestamp = datetime.strptime(path.name, "%Y.%m.%d.%H.%M.%S")
        except ValueError:
            continue
        paths.append(path)
        times.append(timestamp)
    if len(paths) < 200:
        raise ValueError(f"Expected a directory with at least 200 timestamped NASA/IMS snapshots: {run}")
    return paths, times


def extract_run(run, cache):
    paths, times = files_in(run)
    names = [str(path.resolve()) for path in paths]
    if cache.exists():
        with np.load(cache, allow_pickle=False) as saved:
            if names == saved["names"].tolist():
                return times, saved["features"]
    rows = []
    for i, path in enumerate(paths, 1):
        rows.append(vibration_features(read_snapshot(path)))
        if i % 500 == 0:
            print(f"{Path(run).name}: {i:,} snapshots", flush=True)
    features = np.stack(rows)
    np.savez(cache, features=features, names=names)
    return times, features
