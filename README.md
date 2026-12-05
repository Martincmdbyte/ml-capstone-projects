# Machine learning capstone projects

Eight applied studies with runnable scripts, dataset links and results from held-out evaluations.

## Medical physics, health informatics and ECE

| Project | Main result |
| --- | --- |
| [GI organ contouring on radiotherapy MRI](projects/mri_gi_contouring/) | Mean Dice across three organs was 0.605 on 17 held-out patients. Scores were 0.655 for the stomach, 0.507 for the small bowel, and 0.651 for the large bowel. |
| [Hospital readmission within 30 days](projects/hospital_readmission_reliability/) | Gradient boosting flagged 465 of 2,216 early readmissions at a 10% review budget. Logistic regression flagged 463. |
| [One ECG lead versus twelve](projects/ptbxl_ecg_leads/) | Macro average precision was 0.466 with Lead II and 0.679 with all 12 leads. |
| [Bearing vibration and ESP32 replay](projects/ims_bearing_vibration/) | Centered RMS and the frequency-band model triggered 729.3 and 1050.0 hours before the final snapshot, respectively. Early threshold crossings were 2 of 144 for RMS and 31 of 144 for the frequency-band model. |

## Agriculture, audio and housing

| Project | Main result |
| --- | --- |
| [Crop disease detection in Ghana](projects/ghana_crop_disease/) | Tiling increased correctly labeled small-box recall from 2.8% to 15.5%. Overall average precision stayed below 1%. |
| [Voice commands in noisy environments](projects/noisy_voice_commands/) | Mixing both audio conditions in training increased very-noisy accuracy from 96.0% to 97.9%. |
| [Major and minor chord recognition](projects/major_minor_chords/) | Triad-fit features reached 94.0% accuracy on held-out recording families. |
| [Melbourne house price prediction](projects/melbourne_house_prices/) | Gradient boosting reduced mean absolute error from A$300,731 to A$148,517 on later sales. |

Open a project’s README for its dataset requirements and commands. The chord predictor can also run on a single isolated chord WAV.
