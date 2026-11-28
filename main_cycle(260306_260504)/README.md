# Main development cycle

Manuscript Cycle 1 covers 6 March–4 May 2026 and corresponds to research cycle 2. Install the [repository requirements](../requirements.txt) and keep the [model artifacts](artifacts/README.md) in place.

## Inputs

Set the paths in `settings.py` or use its environment variables.

| Setting | Study input |
| --- | --- |
| `PREPROCESSED_INPUT` | Final crop list, crop manifest, feature workbook and growth-QC workbook |
| `CROP_ROOT` | Plant crops referenced by the preprocessing records |
| `ENVIRONMENT_FILE` | Released E05 daily records by default. An original minute sensor workbook can be supplied for a fresh aggregation. |
| `GROWTH_FILE` | Survey date, bed, plant slot and measured weight |
| `OUTPUT_ROOT` | Separate output location |

When a saved crop manifest contains a former absolute path, set `LEGACY_PREPROCESSED_ROOT` and `CROP_ROOT` to map the prefix in memory. The runner checks crop identity and checksums. The default E05 location is the repository's `evaluation/data/mva/e5` folder. The bundled daily record preserves the 19 March–4 May sensor coverage used in E05. `LETTUCE_E5_MODEL_ROOT` can point to a relocated copy.

## Run commands

Run these commands from this cycle directory.

```text
python "pipeline/1. Run_cycle.py" --check-models
python "pipeline/1. Run_cycle.py" --check
python "pipeline/1. Run_cycle.py" --output "C:/lettuce_outputs/main"
```

To regenerate preprocessing products, configure `RAW_IMAGE_ROOT` and use a fresh output directory.

```text
python "pipeline/1. Run_cycle.py" --start preprocessing --check
python "pipeline/1. Run_cycle.py" --start preprocessing --output "C:/lettuce_outputs/main_raw"
```

Preprocessing uses the physical slot and camera rules with stored target masks. The shared contour and mask extractor gives projected area in cm² when scale is available. OCR review and image-identity eligibility are carried forward from the processing records. See the [E02–E04 evaluation inputs and code](../evaluation/Index.md) for the manual comparisons.

## Model outputs

The reference heading-stage CNN is run separately. The five paired stage and weight models supply the stage probability vector and baseline weight used by C-step. E07 and E08 are reported in the [evaluation workflow](../evaluation/Index.md).

C-step uses the released 303-input Direct Stacking and 302-input Residual ensembles. It averages each component across three seeds, then averages the two component weights. For `days_since_stage3`, it uses the first observed Stage 3 within the causal history and falls back to the first observed Stage ≥ 3. Sensor inputs use the previous completed day and the seven completed days preceding capture. Missing inputs remain `NaN`.

D-step applies the fixed p₄ ≥ 0.30 and E05 Blend ≥ 120 g rule. The output workbook is `06_final/predictions.xlsx`. The run records each stage and its input paths in `00_input/execution_state.json`. The runner uses frozen models for new inference.
