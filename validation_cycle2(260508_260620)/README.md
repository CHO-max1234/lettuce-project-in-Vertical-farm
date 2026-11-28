# External validation for Cycle 2

Manuscript Cycle 2 covers 8 May–20 June 2026 and corresponds to research cycle 3. Install the [repository requirements](../requirements.txt). Keep this directory beside the main cycle and the evaluation folder.

## Inputs

Set the paths in `settings.py`. Supply the finalized preprocessing SQLite databases, plant crops and completion records under `PREPROCESSED_INPUT`. Supply the reviewed target workbook at `LABEL_FILE`, with the original `feature` and `미매칭_조사` sheets. The reference labels and weights are used during evaluation. Use `OUTPUT_ROOT` for a separate run directory.

The adapter maps relocated paths in memory and retains the approved plant slots, camera assignments and crop masks. Its checks require finalized source databases and the reviewed study cohort.

## Run commands

```text
python "pipeline/1. Run_cycle.py" --check-models
python "pipeline/1. Run_cycle.py" --check
python "pipeline/1. Run_cycle.py" --output "C:/lettuce_outputs/cycle2"
```

The run checks crop and mask evidence, infers the reference heading stage and paired model predictions, builds causal histories, applies the E05 Blend and scores the harvest rule. All 12 E05 environmental features are missing under this validation protocol. History-only observations supply features for targets and are excluded from target metrics. Each run writes `execution.json`, the stage outputs and `predictions.xlsx`.

For raw-image processing, configure `RAW_TOP_ROOT`, `RAW_FRONT_ROOT` and `SURVEY_FILE`.

```text
python "pipeline/1. Run_cycle.py" --start preprocessing --check
python "pipeline/1. Run_cycle.py" --start preprocessing --output "C:/lettuce_outputs/cycle2_raw"
```

The raw route runs bed segmentation, OCR, brightness and scale correction, slot and mask processing, shared contour features and growth QC. It also produces survey-match candidates. Use the reviewed ledger for the model evaluation.
