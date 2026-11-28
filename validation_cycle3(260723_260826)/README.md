# External validation for Cycle 3

Manuscript Cycle 3 covers 23 July–26 August 2026 and corresponds to research cycle 4. Install the [repository requirements](../requirements.txt). Keep this directory beside the other two cycle folders and the evaluation folder.

## Inputs

Set the paths in `settings.py`. Supply the reviewed 89-target top-view workbook at `TARGET_FILE`, its causal history sheet, the 115-target workbook at `SOURCE115`, the matching crop files and database, the survey workbook and the original minute sensor workbook. Source identity, scale and censoring records follow the study archive.

## Run commands

```text
python "pipeline/1. Run_cycle.py" --check-models
python "pipeline/1. Run_cycle.py" --check
python "pipeline/1. Run_cycle.py" --output "C:/lettuce_outputs/cycle3"
```

The runner prepares the daily environment, checks the reviewed image inputs, runs the reference classifier and five paired stage/weight models, predicts with E05 and applies the fixed harvest rule. Ten of the 12 environment inputs use verified observed temperature, humidity and EC. Both daytime water–air inputs remain `NaN`. Models use previous-day and prior seven-day sensor data at the capture cutoff.

The top-view outputs include `predictions_top89.csv` and `harvest_metrics.json`. A separate front-view assessment covers 26 observations. Use `--skip-front` to omit that assessment and `--device cpu` if needed. Positive-class recall and F1 are reported as unavailable when the evaluated cohort contains zero reference-eligible plants.

## Reviewed preprocessing

The preprocessing branch uses reviewed OCR records, renamed bed crops, ROI manifests, the preserved layout database and the scale/review ledgers specified in `settings.py`.

```text
python "pipeline/1. Run_cycle.py" --start preprocessing --check
python "pipeline/1. Run_cycle.py" --start preprocessing --output "C:/lettuce_outputs/cycle3_preprocessing"
```

This runs reviewed OCR loading, brightness correction, scale, geometry, crop extraction, shared contour features and calibration. After `PREPROCESSING_COMPLETE_REVIEW_REQUIRED`, review survey matching and point the model workflow to the reviewed workbooks. Separate numbered bed segmentation entry points are available for preparing new inputs.
