# One ECG lead versus twelve

This study compares Lead II with the full 12-lead recording on PTB-XL. Both experiments use the same feature calculation for a lead and the same logistic regression setup. The features summarize amplitude, changes over time and energy in frequency bands. An ECG can have more than one diagnostic label.

## Results

The comparison uses the official patient-separated folds from PTB-XL. Folds 1–8 train the models, fold 9 is reserved and fold 10 evaluates them. The test fold had 2,158 eligible recordings from 1,877 patients.

| Input | Macro average precision | Macro ROC AUC |
| --- | ---: | ---: |
| Lead II | 0.466 | 0.708 |
| All 12 leads | 0.679 | 0.854 |

Lead II had the greatest average-precision drop for hypertrophy, from 0.589 to 0.275. The feature calculations were faster for Lead II in the CPU timing run. Timing depends on the computer, and the recorded measurements exclude reading the ECG files from disk.

![Average precision by diagnostic group](results/lead_comparison.png)

PTB-XL groups the labels into normal ECG (NORM), myocardial infarction (MI), ST/T change (STTC), conduction disturbance (CD), and hypertrophy (HYP).

The [per-label scores](results/per_label.csv) include the number of positive recordings for each label. These simple features provide a baseline for this dataset. The predicted scores are for research evaluation.

## Run it

Install Python 3.11 and download [PTB-XL 1.0.3 from PhysioNet](https://physionet.org/content/ptb-xl/1.0.3/). A [Kaggle mirror](https://www.kaggle.com/datasets/khyeh0719/ptb-xl-dataset) is also available. The published experiment used PhysioNet version 1.0.3. The dataset directory should contain `ptbxl_database.csv`, `scp_statements.csv`, and the `records100/` folder with the 100 Hz recordings.

```bash
python -m pip install -r requirements.txt
python study.py data/ptb-xl
python predict.py data/ptb-xl/records100/00000/00001_lr.hea
```

`signals.py` reads the 100 Hz PTB-XL files and computes the features. `study.py` runs both comparisons and writes the fitted models and reports to `outputs/`. `predict.py` prints the model scores for one recording. It uses Lead II by default. Pass `outputs/all_leads.joblib` as the second argument to use all 12 leads.
