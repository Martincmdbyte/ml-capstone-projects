from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.multiclass import OneVsRestClassifier
from threadpoolctl import threadpool_limits

from signals import LEADS, read_record
from study import LABELS, load_features, measure_speed, training_metadata


def main():
    data = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/ptb-xl")
    output = Path("outputs/v2")
    output.mkdir(parents=True, exist_ok=True)
    metadata, labels = training_metadata(data)
    folds = metadata["strat_fold"]
    train, valid, test = folds.between(1, 8), folds.eq(9), folds.eq(10)
    features = load_features(data, output.parent, metadata)
    timed_signals = [read_record(data / name) for name in metadata.loc[test, "filename_lr"].head(100)]
    results, details, trials = [], [], []
    for name, leads, filename in [("Lead II", [LEADS.index("II")], "lead_ii"),
                                  ("All 12 leads", list(range(12)), "all_leads")]:
        x = features[:, leads].reshape(len(features), -1)
        best_score = -1
        for leaves in [7, 15]:
            tree = HistGradientBoostingClassifier(max_leaf_nodes=leaves, max_iter=140,
                    learning_rate=0.07, l2_regularization=2, early_stopping=False, random_state=42)
            model = OneVsRestClassifier(tree)
            model.fit(x[train], labels[train])
            score = average_precision_score(labels[valid], model.predict_proba(x[valid]))
            trials.append((name, leaves, score))
            if score > best_score:
                best_score = score
                best_model = model

        probabilities = best_model.predict_proba(x[test])
        ap = average_precision_score(labels[test], probabilities, average=None)
        auc = roc_auc_score(labels[test], probabilities, average=None)
        with threadpool_limits(limits=1):
            extraction, scoring = measure_speed(best_model, timed_signals, leads)
        results.append((name, ap.mean(), auc.mean(), extraction, scoring))
        for label, p, a in zip(LABELS, ap, auc):
            details.append((name, label, p, a))
        joblib.dump({"model": best_model, "leads": leads, "labels": LABELS}, output / f"{filename}.joblib")

    pd.DataFrame(trials, columns=["leads", "max_leaves", "validation_macro_ap"]).to_csv(output / "validation.csv", index=False)
    pd.DataFrame(details, columns=["leads", "label", "average_precision", "roc_auc"]).to_csv(output / "per_label.csv", index=False)
    pd.DataFrame(results, columns=["leads", "macro_average_precision", "macro_roc_auc", "median_feature_ms", "median_model_ms"]).to_csv(output / "metrics.csv", index=False)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
