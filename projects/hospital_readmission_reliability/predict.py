import sys
from pathlib import Path

import joblib
import pandas as pd

from study import prepare_features


def main():
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python predict.py input.csv [model.joblib]")
    input_path = Path(sys.argv[1])
    model_path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("outputs/readmission_model.joblib")
    save_path = Path("outputs/predictions.csv")
    features = prepare_features(pd.read_csv(input_path, na_values="?", keep_default_na=False))
    scores = joblib.load(model_path).predict_proba(features)[:, 1]
    save_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"estimated_30_day_probability": scores}).to_csv(save_path, index=False)
    print(f"Saved {len(scores):,} research predictions to {save_path}")


if __name__ == "__main__":
    main()
