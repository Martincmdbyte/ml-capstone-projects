# Machine learning capstone projects

Eight applied studies with runnable scripts, dataset links and results from held-out evaluations.

## Medical physics, health informatics and ECE

Each study includes its original baseline and a version 2 evaluated on the same held-out data. These comparisons reuse the original test sets.

| Project | Version 2 comparison |
| --- | --- |
| [GI organ contouring on radiotherapy MRI](projects/mri_gi_contouring/#version-2) | Mean Dice across the three organs went from 0.605 to 0.630 on the same 17 patients. |
| [Hospital readmission within 30 days](projects/hospital_readmission_reliability/#version-2) | At the same 10% review budget, version 2 caught 565 early returns and version 1 caught 465. |
| [One ECG lead versus twelve](projects/ptbxl_ecg_leads/#version-2) | With 12 leads, macro average precision went from 0.679 to 0.737. |
| [Bearing vibration and ESP32 replay](projects/ims_bearing_vibration/#version-2) | Version 2 crossed its threshold on 0 of the first 144 post-warm-up snapshots. Version 1 recorded 2 for RMS and 31 for the frequency-band model. |

## Agriculture, audio and housing

| Project | Main result |
| --- | --- |
| [Crop disease detection in Ghana](projects/ghana_crop_disease/) | Tiling increased correctly labeled small-box recall from 2.8% to 15.5%. Overall average precision stayed below 1%. |
| [Voice commands in noisy environments](projects/noisy_voice_commands/) | Mixing both audio conditions in training increased very-noisy accuracy from 96.0% to 97.9%. |
| [Major and minor chord recognition](projects/major_minor_chords/) | Triad-fit features reached 94.0% accuracy on held-out recording families. |
| [Melbourne house price prediction](projects/melbourne_house_prices/) | Gradient boosting reduced mean absolute error from A$300,731 to A$148,517 on later sales. |

Open a project’s README for its dataset requirements and commands. The chord predictor can also run on a single isolated chord WAV.
