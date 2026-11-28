# Figure reproduction

The numbered scripts follow the MVA manuscript order. [Index](Index.md) matches the images to the scripts. [Captions](Captions.md) gives the corresponding caption text. The PNGs under Images are the selected manuscript files.

Install the Python plotting dependencies with the requirements file in this folder. Run each script with its documented arguments and choose an output path outside Images.

```text
python "Figures/code/Figure 9.py" --out-dir outputs/Figure_09
python "Figures/code/Figure 10.py" --output outputs/Figure_10
python "Figures/code/Figure S1.py" "outputs/Figure S1.png"
python "Figures/code/Figure S2.py" "outputs/Figure S2.png" --language en
python "Figures/code/Figure S6.py" --output "outputs/Figure S6.png" --report outputs/s6.json
```

The inputs for Figs. 9–11, S4, S5 and S10 come from the recorded MVA evaluations under evaluation/data/mva. Figs. S1 and S2 use the archived tracking evidence included here. The model, raw-image, feature-workbook and website paths in the other scripts identify their source archives. Set the supplied input arguments or the path constants for those archives.

Figure 2 uses the local diagrams.net viewer and a Playwright Chromium installation. Run `node "Figures/code/Figure 2.cjs" outputs/Figure_02`. Optional environment variable PLAYWRIGHT_CHROMIUM_EXECUTABLE selects a local Chromium executable. Fig. S11 recapture additionally needs the English website build. Figure 4 uses the main-cycle segmentation model environment and archived input images.
