# GI organ contouring on radiotherapy MRI

This study trains a small segmentation model to draw the stomach, small bowel and large bowel on individual MRI slices. The experiment asks where the model loses overlap, moves a contour edge or leaves an organ entirely blank.

The source is the [UW–Madison GI Tract Image Segmentation competition](https://www.kaggle.com/competitions/uw-madison-gi-tract-image-segmentation/data). The evaluation splits the competition’s labeled training data by patient. The model uses 55 patients for training, 13 for validation and 17 for testing. Slices from different treatment days for each patient always stay together. The code samples the training and validation slices and evaluates all 8,528 test slices.

## Version 2

Version 2 starts from the version 1 U-Net checkpoint. It fine-tunes with AdamW at a lower learning rate for two more passes, varying image contrast in each batch. Validation Dice selects the checkpoint from the original and the two new candidates.

| Organ | V1 mean patient Dice | V2 mean patient Dice | V1 → V2 median surface distance (mm) |
| --- | --- | --- | --- |
| stomach | 0.655 | 0.706 | 6.2 → 5.5 |
| small bowel | 0.507 | 0.518 | 7.9 → 7.4 |
| large bowel | 0.651 | 0.665 | 6.9 → 5.4 |

Mean Dice across the three organs went from 0.605 to 0.630 on the same 17 patients. The first command creates the original checkpoint. If it already exists for this dataset, start with the second command. Both versions use the same training slices, patient split and mask threshold. Validation selected the first extra epoch. On held-out patients, stomach misses fell from 18.6% to 11.7% of positive slices, while false stomach contours rose from 4.0% to 6.3% of empty slices.

Install the base requirements and follow the dataset instructions below, then run these commands from the project folder.

```bash
python study.py path/to/competition-data
python study_v2.py path/to/competition-data
python predict.py path/to/slice.png outputs/v2/model.pt
```

[Version 2 evaluation results](results/v2/)

## Version 1 results

| Organ | Mean patient Dice | Median surface distance | Missed positive slices | False contours on empty slices |
| --- | ---: | ---: | ---: | ---: |
| Stomach | 0.655 | 6.2 mm | 18.6% | 4.0% |
| Small bowel | 0.507 | 7.9 mm | 0.6% | 27.9% |
| Large bowel | 0.651 | 6.9 mm | 2.1% | 21.5% |

Mean patient Dice ranged from 0.507 for the small bowel to 0.655 for the stomach. The stomach was missed on 18.6% of slices where it was labeled. The small bowel had the most false contours on slices with an empty reference mask, at 27.9%.

![Overlap and empty-mask errors on test patients](results/contour_metrics.png)

Dice is computed per patient by pooling pixels across that patient's slices, then averaging the patient scores. The surface-distance metric measures the average symmetric distance between the two contour edges in millimetres on slices where both masks exist. The table reports the median across patient-level medians. Miss rates show the fraction of positive slices on which the model drew nothing. The false-contour rate uses slices with empty reference masks as its denominator.

The network uses 2D slices and downsamples images before training. Small contours can lose detail at that resolution. The model was evaluated within a single research dataset and has had no clinical validation.

## Run version 1

Use Python 3.11 and keep the competition files in the directory you pass to the script. That directory should contain `train.csv` and `train/`. Read the [competition rules](https://www.kaggle.com/competitions/uw-madison-gi-tract-image-segmentation/rules) before using the dataset.

```bash
python -m pip install -r requirements.txt
python study.py data/uw-madison-gi-tract-image-segmentation
python predict.py path/to/slice.png
```

`data.py` decodes the masks and loads the slices. `model.py` defines a compact U-Net using ordinary PyTorch layers and functions. `study.py` trains for eight epochs, selects a checkpoint using validation Dice, and uses `evaluate.py` to write the test metrics. `predict.py` saves a PNG mask for each organ at the input resolution.

The study also writes a local review figure with examples from the test set. The files in `results/` contain aggregate findings.
