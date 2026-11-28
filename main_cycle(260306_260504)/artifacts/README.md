# Model artifacts

The main and both external workflows share the files below. The active artifact check uses the saved SHA-256 records in the model manifests.

| Location | Contents |
| --- | --- |
| `segmentation/` | Top/front bed and lettuce segmentation checkpoints |
| `cnn/stage.pt` | Single refitted heading-stage reference classifier |
| `a_step/` | Five paired stage and fresh-weight models, with fold-specific preprocessing |
| [E05 fits and receipt](../../evaluation/data/mva/e5/) | Three Direct Stacking fits with 303 inputs and three Residual fits with 302 inputs |
| `pca128_train_only.npz`, `efficientnet_b0.pth` | Training-only PCA and image-feature backbone |
| `mva_harvest_rule.json` | E05 Blend with the p₄ ≥ 0.30 and weight ≥ 120 g gates |
| `harvest_rule.json` | Archived validation threshold selection used as provenance |
| `ocr/` | EasyOCR detector and English recognizer |

The single classifier supplies the heading-stage reference predictions. The five paired models supply baseline fresh weights and stage probabilities for history fusion and harvest. The separate cycle-3 front-view bed model is in that cycle's artifacts folder.

Run `python "pipeline/1. Run_cycle.py" --check-models` from the main cycle. Model paths are declared in `settings.py`. E05 reads its feature order directly from the released training receipt. The original `c_step/` model files were retained with their manifest for historical runs.
