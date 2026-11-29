import sys
from pathlib import Path

import joblib

from signals import lead_features, read_record


def main():
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python predict.py record.hea [model.joblib]")
    record_path = Path(sys.argv[1])
    model_path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("outputs/lead_ii.joblib")
    saved = joblib.load(model_path)
    signal = read_record(record_path)[saved["leads"]]
    scores = saved["model"].predict_proba(lead_features(signal).reshape(1, -1))[0]
    for label, score in zip(saved["labels"], scores):
        print(f"{label}: {score:.3f}")


if __name__ == "__main__":
    main()
