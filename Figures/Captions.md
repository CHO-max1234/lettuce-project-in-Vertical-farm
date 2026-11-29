# Figure captions

## Figure 1

Internal structure of the rotating vertical farm.

## Figure 2

Research workflow and analytical framework: (a) image preparation, (b) CNN models for heading-stage classification and image-based fresh-weight prediction, (c) late-fusion regression, and (d) growth-state assessment and harvest decision-support outputs.

Notes: Harvest eligibility requires both Stage 4 probability (p4) ≥ 0.30 and predicted fresh weight ≥ 120 g. The stage 4 probability is obtained from (b), while rule-based growth QC summarises temporal changes in matched individual-plant crops in (a).

## Figure 3

Representative RGB images acquired by (a) CAM0 and (b) CAM1 for top-view imaging and (c) CAM2 for front-view imaging in the rotating vertical farm.

## Figure 4

Bed regions of interest extracted via segmentation and corresponding bounding-box overlays.

Notes. The orange line marks the left rail used as a reference for slot numbering in the front view. The cyan line marks the front rail. Pink lines connect corresponding slots in the upper and lower rows. The bounding boxes were obtained using the lettuce segmentation model and colour-coded by slot number to distinguish individual plants.

## Figure 5

Archived lettuce image crops from Bed 14 across cultivation stages.

Note. The source records identify slot `t3` in the first panel and slot `b3` in the following three panels. The first three date labels differ from the recorded capture dates. See the [Figure 5 source crops](Index.md#figure-5-source-crops).

## Figure 6

Representative crisphead lettuce images for heading stages 0–4 (a–e, respectively).

## Figure 7

Temporal changes in (a) projected area, (b) perimeter, (c) circularity and (d) angular CV after transplanting.

Notes: Lines represent daily means across plants and shading indicates ±1 standard deviation (n ≥ 30 plants per feature and view), derived from individual daily plant–camera medians (with CAM0 and CAM1 medians averaged for the top view).

## Figure 8

Temporal changes in lettuce growth derived from repeated top-view image observations during the model-development cultivation cycle: (a) relative projected-area trajectories for representative beds and the across-bed median, with values normalised to the first valid observation. (b) temporal distribution of image-derived growth states among observations. Daily counts were aggregated from 934 observations of 46 tracked plants in Beds 44, 45 and 49, for which growth QC states could be determined. (c–e) representative top-view images illustrating early growth, structural transition and late-stage plateau candidate, respectively, with projected area and the corresponding growth-state classification shown below each image.

## Figure 9

Confusion matrices for lettuce heading-stage classification after matched additional training with (a) hard labels and (b) soft labels. Cells show image counts and row-normalised percentages on the held-out test set.

## Figure 10

The 13 highest-ranked features in the Direct Stacking model.

Bars indicate the mean CatBoost feature importance across three random seeds, ordered from highest to lowest. Values retain the normalisation across all 303 inputs of Direct Stacking. These values represent the Direct Stacking component of the selected 50:50 Blend model.

## Figure 11

Test-set prediction errors stratified by CNN-predicted stage. (a) RMSE for each model within each heading stage. (b) Distributions of signed prediction errors, calculated as predicted minus observed fresh weight. Positive and negative errors indicate overprediction and underprediction, respectively. In (b), boxes span the interquartile range, horizontal lines within boxes mark the median, whiskers show the range of non-outlying errors, and open circles mark outlying observations.

## Figure S1

Comparison of slot-numbering approaches in three camera views of Bed45.

The rows show CAM0, CAM1 and CAM2. Each row uses the same raw frame across columns A–C. A shows a recreated 2 × 6 equal grid. B shows the archived landmark-based methods, which used four planting-hole references in CAM0 and CAM2 and a right-end reference in CAM1. C shows the physical slot coordinates and the stored segmentation assignments. Yellow marks the geometric references used to register slot numbers. In B and C, open circles indicate the expected slot positions and green dots mark assigned segmentation centres.

## Figure S2

Crop truncation for the same lettuce plant (P03, slot t3) in Bed60 (CAM0, 1 May 2026, 19:02:12).

All three panels use the same raw image. The saved mask from the physical-slot method (C) serves as the area reference. The reconstructed early grid cell (A) contains 45.7% of the reference pixels, and the archived landmark-based mask (B) contains 94.8%. Green marks retained reference pixels and pink marks omitted reference pixels. Yellow outlines show the crop boundaries.

## Figure S3

Standardised values of 20 image-derived features across heading stages.

## Figure S4

Matched Hard and Soft additional training across five bed-grouped development folds. The top row shows the Hard condition (a–c), and the bottom row shows the Soft condition (d–f). Panels (a, d) show training loss over seven epochs. Panels (b, e) show validation macro-F1, and panels (c, f) show validation expected-stage MAE. Each validation point is the value from that fold at epoch 7. Training loss values use the target distribution for each condition.

## Figure S5

Selected held-out examples of lettuce heading-stage errors after matched Hard and Soft additional training. Human-assigned primary stages, model predictions and nonzero human target probabilities are shown below each image. In (a), the discrepancy decreased from two stages to one. In (b), the two-stage discrepancy persisted. In (c), the discrepancy increased from one stage to two. Panels (d–f) show persistent one-stage discrepancies.

## Figure S6

Daily environmental descriptors from the facility sensor record.

(a) cumulative capped growing degree days (GDD), (b) daily degree-hours above 28 °C, (c) percentage of valid hourly VPD observations at or above 1.8 kPa, and (d) the difference between mean daytime nutrient-solution and air temperatures. For panel (d), prolonged constant readings and an abrupt shift in recorded nutrient-solution temperature warrant caution in interpreting the water–air temperature difference.

Open circles in (b) and (c) indicate days with fewer than 20 valid hourly observations. Cumulative GDD begins on the first sensor day, 13 days after transplanting.

## Figure S7

Recent changes in projected plant area.

Daily distributions of projected-area change rates over (a) 3-day and (b) 7-day calendar windows in the training data. Lines indicate medians and shaded regions indicate the 25th–75th percentiles across plants with valid observations on each date, not confidence intervals.

## Figure S8

Recent changes in image embeddings.

Daily distributions of cosine distances between the first and last valid image embeddings within (a) 3-day and (b) 7-day calendar windows, using the same training cohort as Fig. S7. Lines and shaded regions denote medians and interquartile ranges, respectively. Cosine distance is calculated as 1 − (u·v)/(‖u‖‖v‖) using the existing common 128-dimensional PCA embeddings; it is neither a weight-growth rate nor a predicted-stage transition duration.

## Figure S9

Distributions of fresh weight and CNN-predicted heading stage in lettuce on 4 May 2026. (a) Observed fresh-weight distribution of 1,143 plants, shown in 10-g bins.

The dashed line indicates the 120-g reference weight. (b) CNN-predicted heading-stage distribution for the same plants, with counts and percentages above each bar. Data include the training, validation, and test subsets; heading stages represent model predictions rather than independent manual annotations.

## Figure S10

Observed versus predicted lettuce fresh weight on the test set for (a) Baseline CNN, (b) Direct, (c) Residual, and (d) the 50:50 blend.

Each panel shows the same 268 held-out test observations. The dashed line indicates 1:1 agreement.

## Figure S11

Web-based interface for individual lettuce growth assessment and harvest decision support. (a) Source-image navigation, plant selection, predicted heading stage and fresh weight, harvest eligibility, and image-derived plant area histories with growth QC information. (b) Daily environmental observations from shared facility sensors. The panels show the archived Cycle 1 web-interface example for Bed 45, position b6, on 4 May 2026. The displayed predictions and growth QC are from the saved demonstration outputs.

Note. The observation history represents records at the selected planting slot. Growth-change assessment is withheld when evidence of continuity for the same plant is insufficient.

## Figure S12

Growth dynamics and image-based growth quality control (QC) during the second cultivation cycle. (a) Median projected area within each bed after normalisation to each plant’s first valid measurement. (b) Daily numbers of plants classified as showing area increase, growth slowing, a plateau candidate, or area decrease. (c–e) Representative images of the same plant (Bed 47, position b10) on 27 May, 12 June, and 20 June, respectively, with corresponding projected areas and QC classifications. Panel (d) indicates insufficient observations immediately after the imaging gap.

The observation-date axis is compressed across the 15-day imaging gap.

## Figure S13

Growth dynamics and image-based growth quality control (QC) during the third cultivation cycle. (a) Relative projected-area trajectories for five representative plants, one per bed. Each trajectory was normalised by the plant’s first valid projected-area observation (set to 1). (b) Daily numbers of observed top-view plants classified as showing growth observed, growth slowing, a plateau candidate, or decrease observed. (c–e) Representative images of Bed 17, position b1, on 26 July; Bed 19, position t4, on 5 August; and Bed 27, position b3, on 18 August, respectively, with corresponding projected areas and calculated growth-QC classifications.
