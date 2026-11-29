# Hospital readmission within 30 days

The first version compares three ways to rank hospital encounters for a limited follow-up workload. The question was how many early readmissions each approach would flag if a team could review only one in ten encounters.

The dataset covers diabetes-related inpatient encounters at 130 US hospitals from 1999 to 2008. The study uses variables available at discharge and keeps all encounters from a patient in the same split. It removes encounters ending in death or discharge to hospice.

## Version 2

Version 2 fits CatBoost to the original encounter features plus diagnosis codes, discharge destination, admission source, specialty, glucose-test result and metformin use. CatBoost learns from categorical fields directly. Every input is taken at or before discharge.

| Method | Average precision | Brier score (lower is better) | Early returns caught in 1,980 reviews |
| --- | --- | --- | --- |
| V1 gradient boosting | 0.199 | 0.0962 | 465 |
| V2 CatBoost | 0.244 | 0.0936 | 565 |

At the same 10% review budget, version 2 caught 565 early returns and version 1 caught 465. The supplied example is synthetic. Because both the fields and the algorithm changed, this comparison measures their combined effect.

Install the base requirements and follow the dataset instructions below, then run these commands from the project folder.

```bash
python -m pip install -r requirements_v2.txt
python study_v2.py data/diabetic_data.csv
python predict_v2.py example_v2.csv
```

[Version 2 evaluation results](results/v2/)

## Version 1 results

The test set had 19,802 encounters from 13,998 patients. Of those encounters, 2,216 had a recorded readmission within 30 days.

| Model | Average precision | Brier score | Early readmissions flagged in 1,980 reviews |
| --- | ---: | ---: | ---: |
| Prevalence baseline | 0.112 | 0.0994 | 216 |
| Logistic regression | 0.194 | 0.0967 | 463 |
| Gradient boosting | 0.199 | 0.0962 | 465 |

The two fitted models flagged nearly the same number of early returns at this workload. Gradient boosting flagged about 21% of all early returns. Its precision among flagged encounters was 23.5%. The calibration chart compares predicted probabilities with observed readmission rates.

![Test-set calibration](results/calibration.png)

The split measures performance on unseen patients from the same historical data collection. Performance in a new hospital or time period remains unknown. This is a retrospective research exercise.

## Run version 1

Use Python 3.11 and run these commands from this folder. Download and extract the [original UCI dataset](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) or the [Kaggle copy](https://www.kaggle.com/datasets/brandao/diabetes). Place `diabetic_data.csv` under `data/` or pass its path to the study script.

```bash
python -m pip install -r requirements.txt
python study.py
python predict.py example_encounter.csv
```

`study.py` cleans the data, fits the models and writes new results into `outputs/`. `predict.py` uses the fitted gradient boosting model to score the included synthetic encounter and saves the probabilities as a CSV. The committed [metrics](results/metrics.csv) and [split counts](results/split_summary.csv) contain aggregate results.
