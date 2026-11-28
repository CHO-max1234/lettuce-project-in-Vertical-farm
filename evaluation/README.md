# Table reproduction

The editable Word tables and their calculation or implementation sources are listed in the [table index](Index.md).

From the repository root, run the scripts with NumPy and pandas. CatBoost 1.2.10 is used for the optional E05 checkpoint replay. Use a fresh output directory for each verification run.

```text
python "evaluation/codes/reproduce_mva.py" --output-dir outputs/tables --replay-models
python "evaluation/codes/Table 3.py" --output-dir outputs/tables
python "evaluation/codes/Table 9.py" --output-dir outputs/tables
python "evaluation/codes/Table S1.py" --output-dir outputs/tables
```

The first command writes the ten metric tables. A numbered script for any of those ten tables writes its individual CSV. The three standalone scripts each write a comparison CSV and a verification JSON.

Table 9 uses the original saved predictions and growth histories for the four illustrative images. Table 10 uses single-frame slot decisions and separately tabulated daily-area counts. Table 11 uses saved E05 Blend predictions and archived heading-stage records. The Cycle 1 heading-stage result is reported from the reference classifier's evaluation receipt. Cycle 2 and Cycle 3 macro-F1 are recalculated from their saved observations.

The segmentation checks use saved validation logs and training configurations. Table 1 summarizes the manuscript's environmental records. Tables S2–S6 describe definitions and settings and link to their implementation or experiment records.

The original experiment scripts under `codes/research` document the source workflows and use the archives specified in their path settings.
