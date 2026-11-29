from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from vibration import extract_run


REFERENCE = Path("data/2nd_test")
TEST = Path("data/3rd_test")
OUTPUT = Path("outputs")
WARMUP = 48
FIT_END = 144
REFERENCE_END = 200
REQUIRED_ALERTS = 3


def centered_features(features):
    baseline = features[:WARMUP]
    median = np.median(baseline, axis=0)
    spread = np.median(np.abs(baseline - median), axis=0)
    return (features - median) / np.maximum(1.4826 * spread, 0.025)


def first_sustained_alarm(over_limit):
    streak = 0
    for i in range(WARMUP, len(over_limit)):
        streak = streak + 1 if over_limit[i] else 0
        if streak == REQUIRED_ALERTS:
            return i
    return None


def hours_from_start(times):
    return np.array([(timestamp - times[0]).total_seconds() / 3600 for timestamp in times])


def plot_scores(hours, scores, thresholds, alarms, output):
    fig, axes = plt.subplots(2, 1, figsize=(8.3, 6.0), sharex=True)
    for ax, name in zip(axes, scores):
        ax.plot(hours[WARMUP:], scores[name][WARMUP:], linewidth=1.0)
        ax.axhline(thresholds[name], color="#d95f02", linestyle="--", label="Reference threshold")
        if alarms[name] is not None:
            ax.axvline(hours[alarms[name]], color="#488a53", linestyle=":", label="First sustained alarm")
        ax.set_ylabel(name + " score")
        ax.grid(alpha=0.2)
        ax.legend(loc="upper left")
    axes[-1].set_xlabel("Hours from start of held-out run")
    fig.suptitle("NASA/IMS held-out bearing run")
    fig.tight_layout()
    fig.savefig(output / "alarm_timeline.png", dpi=130)
    plt.close(fig)


def main():
    reference_path = Path(sys.argv[1]) if len(sys.argv) > 1 else REFERENCE
    test_path = Path(sys.argv[2]) if len(sys.argv) > 2 else TEST
    if reference_path.resolve() == test_path.resolve():
        raise ValueError("Use two distinct bearing experiments.")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    reference_times, ref_raw = extract_run(reference_path, OUTPUT / "reference.npz")
    times, test_raw = extract_run(test_path, OUTPUT / "test.npz")
    reference, test = centered_features(ref_raw), centered_features(test_raw)
    training = reference[WARMUP:FIT_END, :, 1:]
    channels = training.shape[1]
    forest = IsolationForest(n_estimators=100, random_state=42, n_jobs=1)
    forest.fit(training.reshape(-1, training.shape[-1]))

    if test.shape[1] != channels:
        raise ValueError("This comparison uses runs with the same number of vibration channels.")

    ref_spectral = -forest.score_samples(reference[:, :, 1:].reshape(-1, training.shape[-1]))
    test_spectral = -forest.score_samples(test[:, :, 1:].reshape(-1, training.shape[-1]))
    reference_scores = {
        "RMS": reference[:, :, 0].max(axis=1),
        "FFT": ref_spectral.reshape(len(reference), channels).max(axis=1),
    }
    test_scores = {
        "RMS": test[:, :, 0].max(axis=1),
        "FFT": test_spectral.reshape(len(test), channels).max(axis=1),
    }

    hours = hours_from_start(times)
    early = (hours >= hours[WARMUP]) & (hours < hours[WARMUP] + 24)
    thresholds, alarms, rows = {}, {}, []
    for name, scores in test_scores.items():
        calibration = reference_scores[name][FIT_END:REFERENCE_END]
        threshold = float(np.quantile(calibration, 0.99))
        exceeded = scores > threshold
        alarm = first_sustained_alarm(exceeded)
        thresholds[name], alarms[name] = threshold, alarm
        rows.append((
            name, threshold, int(early.sum()), int(exceeded[early].sum()),
            float(exceeded[early].mean()), None if alarm is None else float(hours[alarm]),
            None if alarm is None else float(hours[-1] - hours[alarm]),
        ))
    metrics = pd.DataFrame(rows, columns=[
        "method", "threshold", "first_24h_snapshots", "first_24h_exceedances",
        "first_24h_exceedance_rate", "first_sustained_alarm_hours",
        "hours_from_alarm_to_final_snapshot",
    ])
    metrics.to_csv(OUTPUT / "metrics.csv", index=False)
    pd.DataFrame([
        ("reference", len(reference_times), ref_raw.shape[1], float(hours_from_start(reference_times)[-1])),
        ("test", len(times), test_raw.shape[1], float(hours[-1])),
    ], columns=["run", "snapshots", "channels", "duration_hours"]).to_csv(OUTPUT / "split_summary.csv", index=False)
    plot_scores(hours, test_scores, thresholds, alarms, OUTPUT)
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
