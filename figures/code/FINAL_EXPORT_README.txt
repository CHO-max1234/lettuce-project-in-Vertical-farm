FINAL MANUSCRIPT FIGURES - 2026-11-08

Entry point: code/Run_final_exports.py
Outputs: figures/final_figures (PNG and LZW TIFF), figures/final_pdf (PDF).
The same figure has the same filename stem in every format.
22 figures: main Figures 1-11; supplementary Figures S1-S11.
Figure 5 uses the original PPTX photographs at 100 mm overall width.
Its photographs exceed 300 native ppi at that placement; raster export is 500 dpi.

WHAT CHANGED
General plot background grids removed; meaningful reference lines, heatmap
cell boundaries, interval shading, data, panel order and composition retained.
Physical display units use mm/mm2/mm3. Perimeter originally measured in px
remains px. EC retains mS/cm. No change to underlying measurements.
Figure 6: lowercase panel labels (a)-(e); photos and layout unchanged.
Figure 10: initial capitals and the reviewed feature labels retained;
temperature labels use Daytime water-air temperature difference (en dash in
the artwork), with Absolute for the absolute-value feature.
Figure S4 uses the same temperature wording. Figure S1 keeps Mean brightness.
Figure S9: live page recapture with Harvest-eligible terminology and lowercase
(a)/(b); the original prediction, QC, chart paths and selected plant remain.
The original local website files are not edited. Interface chart grids remain.

EXPORT AND LIMITS
Vector charts/diagrams: PDF with embedded fonts or vector glyph outlines.
Figure S9's live UI font glyphs are outlined Type 3 vectors; its panel labels
use embedded Times New Roman. Photographs remain native raster content.
Raster export: photo >=300 dpi, mixed 500 dpi, line artwork 1000 dpi at the
retained manuscript placement width. Figure 1 keeps all 2833x982 native pixels
(about 452 ppi at 159.2 mm); it is a retained 3D render, not editable CAD.
Source photo detail is NOT increased by the export DPI. Several native crop
photographs remain below 300 ppi at their placement sizes, especially S11(c).
See final_export_support/review/native_photo_resolution.csv. These panels
preserve the original source and composition; no invented photo detail.
Do not describe the output canvas DPI as proof that every native photo meets
the photographic-resolution target. Figure 5 is approved at 100 mm overall width.

SCOPE AND EVIDENCE
No training or performance re-evaluation. The Figure 4 vector overlay replays
only its original frozen-model example and checks all 20 saved slot assignments.
Original plotting scripts and before/ remain unchanged. Presentation changes
are applied in memory by final_export.py, leaving source scripts intact.
Review records include source/reference hashes, layout, visible axis grids,
fonts, dimensions, DPI, the unchanged Figure 10 importance numbers and S9 values.
The audit verifies file properties; visual review remains a human/agent action.
Current exported figures were also visually reviewed individually.

REPRODUCTION
Local Windows paths are listed at the start of Run_final_exports.py and the
helper scripts. This package depends on retained local data/models/manuscript;
it is not a claim of a complete portable/public GitHub release.
Plot environment: Anaconda base, Matplotlib 3.10.6, NumPy 2.3.5,
pandas 2.3.3, seaborn 0.13.2. Frozen example: image_env_new with torch,
cv2 and ultralytics. PDF tools: pypdf, pypdfium2, Pillow, reportlab,
python-docx, lxml. Native web/diagram render: Node, Playwright and Edge.
viewer-static.min.js is the retained official diagrams.net viewer from
https://viewer.diagrams.net/js/viewer-static.min.js; all diagram rendering is
local. Nothing is uploaded to diagrams.net.

Example (PowerShell, adjust paths if moving machines):
& 'C:\Users\user\anaconda3\python.exe' '.\Run_final_exports.py' --work-root 'D:\Googledrive\양상추 분류모델\practice code\outputs\figure_final_new_run' --dry-run
Remove --dry-run to render into that NEW work directory. Add --publish to copy
verified results to the final folders. Never reuse an existing work directory.
Before publication, compare the new render against before/ and check photos.

REVIEW FILES
final_export_support/review/figure_manifest.csv
final_export_support/review/native_photo_resolution.csv
final_export_support/review/final_export_verification.json
Full run/intermediate evidence remains in the separate practice code workspace:
D:\Googledrive\양상추 분류모델\practice code\outputs\figure_final_20261108
