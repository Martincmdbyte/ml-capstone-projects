# Detecting changes in bearing vibration

This study compares two ways of finding changes in bearing vibration before the end of a run-to-failure experiment. The first uses centered RMS, a measure of vibration amplitude. The second uses an isolation forest on relative frequency-band energies. Each method uses the highest score across the four channels. It raises an alarm after three consecutive snapshots above its threshold.

The [NASA IMS Bearings data](https://data.nasa.gov/dataset/ims-bearings) was collected by the University of Cincinnati Center for Intelligent Maintenance Systems. The model and alarm thresholds are set on early snapshots from test 2. Each run uses its own first 48 snapshots to center and scale the features, which models a short setup period when deploying the detector to a new run. The alarm comparison uses later snapshots from the independent test 3.

## Version 2

Version 2 compares each bearing’s log vibration amplitude with the median across the four sensors at that instant. It learns each channel’s normal range from the first 48 snapshots of its run. An exponentially weighted average smooths past and current readings. The alarm threshold is the larger of three robust scale units and the reference calibration period’s 99th percentile.

| Method | Early threshold crossings (144 snapshots) | Hours from confirmed alarm to final snapshot |
| --- | --- | --- |
| RMS | 2 | 729.3 |
| FFT | 31 | 1050.0 |
| Smoothed relative RMS | 0 | 729.1 |

Version 2 crossed its threshold on 0 of the first 144 post-warm-up snapshots. Version 1 recorded 2 for RMS and 31 for the frequency-band model. The version 2 alarm arrived ten minutes after the version 1 RMS alarm. Version 2 changes both the score and the alarm threshold, so the difference reflects both choices. Snapshot-level failure onset is unknown, so these data support an alarm-timing comparison only. The ESP32 sketch benchmarks the original single-channel RMS calculation.

Install the base requirements and follow the dataset instructions below, then run these commands from the project folder.

```bash
python study_v2.py path/to/second-run-snapshots path/to/third-run-snapshots
```

[Version 2 evaluation results](results/v2/)

## Version 1 results

The reference run had 984 snapshots. The held-out run had 6,324 snapshots across 4 channels.

| Method | First sustained alarm before last snapshot | Threshold crossings in first 24 hours after warm-up |
| --- | ---: | ---: |
| Centered RMS | 729.3 hours | 2 of 144 |
| Frequency-band model | 1050.0 hours | 31 of 144 |

On this run the frequency-band model raised a sustained alarm earlier and crossed the threshold more often in the first 24 hours after warm-up. Its score stayed above the reference threshold for much of the experiment, suggesting that the threshold transferred poorly to the new run.

![Alarm scores relative to their thresholds](results/alarm_timeline.png)

An alarm's lead time is measured from the third consecutive above-threshold snapshot, when the alarm becomes available, to the final recorded snapshot. The first 24 hours after warm-up provide a comparison period for early threshold crossings. The dataset has limited independent runs and offers no labels for each individual snapshot, so the alarm timestamps do not establish when a failure began.

## Run version 1

Use Python 3.11. Download the [NASA archive](https://phm-datasets.s3.amazonaws.com/NASA/4.+Bearings.zip) and unpack it and its inner archives. A [Kaggle copy](https://www.kaggle.com/datasets/vinayak123tyagi/bearing-dataset) is also available. Pass the two directories that directly contain the timestamped text files.

```bash
python -m pip install -r requirements.txt
python study.py data/2nd_test data/3rd_test
python export_replay.py path/to/a/snapshot 1
```

`vibration.py` reads the 20 kHz snapshots and computes the features. `study.py` fits the reference models, runs the alarms and saves the chart and CSVs. `export_replay.py` saves one channel to the header used by the Arduino sketch and prints the Python RMS for comparison.

For the ESP32 replay, open `esp32_replay/esp32_replay.ino` after generating the header. Select the ESP32 board in the Arduino IDE and open the serial monitor at 115200 baud after uploading. The sketch prints the RMS and average processing time for the stored block. The Python export was checked on a NASA snapshot. The sketch also compiled for ESP32 Dev Module using a synthetic block of the same length. Measuring processing time requires a physical board. [Compilation log](https://github.com/Martincmdbyte/ml-capstone-projects/actions/runs/46303104639).
