from pathlib import Path
import sys

import pandas as pd
from catboost import CatBoostClassifier

from study_v2 import EXTRA, features_for_model


def main():
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python predict_v2.py encounters.csv")
    encounters = pd.read_csv(sys.argv[1], dtype={name: str for name in EXTRA},
                             na_values="?", keep_default_na=False)
    model = CatBoostClassifier()
    model.load_model(str(Path("outputs/v2/readmission.cbm")))
    scores = model.predict_proba(features_for_model(encounters))[:, 1]
    output = Path("outputs/v2/predictions.csv")
    pd.DataFrame({"estimated_30_day_probability": scores}).to_csv(output, index=False)
    print(f"Saved {len(scores)} predictions to {output}")


if __name__ == "__main__":
    main()
