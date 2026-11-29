from pathlib import Path
import sys

import pandas as pd
from catboost import CatBoostClassifier
from sklearn.model_selection import GroupShuffleSplit

from study import CATEGORICAL, load_encounters, prepare_features, score_model


EXTRA = ["discharge_disposition_id", "admission_source_id", "medical_specialty",
         "diag_1", "diag_2", "diag_3", "max_glu_serum", "metformin"]


def features_for_model(data):
    features = prepare_features(data)
    for name in EXTRA:
        features[name] = data[name].astype("string").fillna("Missing").astype(str)
    return features


def main():
    source = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/diabetic_data.csv")
    output = Path("outputs/v2")
    output.mkdir(parents=True, exist_ok=True)
    data = load_encounters(source)
    y = data["readmitted"].eq("<30").to_numpy(dtype=int)
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train, test = next(split.split(data, groups=data["patient_nbr"]))
    features = features_for_model(data)
    model = CatBoostClassifier(iterations=450, depth=5, learning_rate=0.055,
                               random_seed=42, thread_count=3, verbose=False, allow_writing_files=False)
    model.fit(features.iloc[train], y[train], cat_features=CATEGORICAL + EXTRA)
    scores = model.predict_proba(features.iloc[test])[:, 1]
    row = score_model("CatBoost with discharge and diagnosis fields", y[test], scores)
    columns = ["model", "average_precision", "roc_auc", "brier_score", "review_slots",
               "readmissions_caught", "precision_at_capacity", "recall_at_capacity"]
    pd.DataFrame([row], columns=columns).to_csv(output / "metrics.csv", index=False)
    model.save_model(str(output / "readmission.cbm"))


if __name__ == "__main__":
    main()
