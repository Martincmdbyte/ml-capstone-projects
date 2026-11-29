from pathlib import Path
import sys

import numpy as np
import pandas as pd

from study import FIT_END, REFERENCE, REFERENCE_END, TEST, WARMUP, first_sustained_alarm, hours_from_start
from vibration import extract_run


def relative_vibration(features):
    log_rms = features[:, :, 0]
    # A change on all four sensors can come from the operating conditions.
    relative = log_rms - np.median(log_rms, axis=1, keepdims=True)
    baseline = relative[:WARMUP]
    center = np.median(baseline, axis=0)
    spread = np.median(np.abs(baseline - center), axis=0)
    scaled = (relative - center) / np.maximum(1.4826 * spread, 0.025)
    # Use only current and preceding measurements to smooth each sensor.
    smooth = pd.DataFrame(scaled).ewm(span=6, adjust=False).mean()
    return smooth.max(axis=1).to_numpy()


def main():
    reference = Path(sys.argv[1]) if len(sys.argv) > 1 else REFERENCE
    test = Path(sys.argv[2]) if len(sys.argv) > 2 else TEST
    if reference.resolve() == test.resolve():
        raise ValueError("Choose two distinct experiments.")
    output = Path("outputs/v2")
    output.mkdir(parents=True, exist_ok=True)
    _, train_features = extract_run(reference, output.parent / "reference.npz")
    times, test_features = extract_run(test, output.parent / "test.npz")
    reference_score = relative_vibration(train_features)
    # Require at least a three-scale change or the reference 99th percentile.
    threshold = max(3.0, np.quantile(reference_score[FIT_END:REFERENCE_END], 0.99))
    scores = relative_vibration(test_features)
    hours = hours_from_start(times)
    crossed = scores > threshold
    early = (hours >= hours[WARMUP]) & (hours < hours[WARMUP] + 24)
    alarm = first_sustained_alarm(crossed)
    row = {"method": "Smoothed relative RMS", "threshold": threshold,
           "first_24h_snapshots": early.sum(), "first_24h_exceedances": crossed[early].sum(),
           "first_24h_exceedance_rate": crossed[early].mean(),
           "first_sustained_alarm_hours": hours[alarm] if alarm is not None else np.nan,
           "hours_from_alarm_to_final_snapshot": hours[-1] - hours[alarm] if alarm is not None else np.nan}
    pd.DataFrame([row]).to_csv(output / "metrics.csv", index=False)


if __name__ == "__main__":
    main()
