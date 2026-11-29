# MVA tables

The editable Word tables follow the finalized manuscript order.
See [run commands](README.md) for output locations and dependencies.

| Word table | Manuscript location | Code or source | Run output | Evaluation basis |
| --- | --- | --- | --- | --- |
| [Table 1](Tables/Table%201.docx) | §2.2 | Manuscript summary | — | Cultivation dates and archived daily environmental summary from the manuscript. |
| [Table 2](Tables/Table%202.docx) | §2.5.2 | [Table 2.py](codes/Table%202.py) | `Table_02.csv` | E05 input inventory, with the 302- and 303-feature model totals. |
| [Table 3](Tables/Table%203.docx) | §3.1 | [Table 3.py](codes/Table%203.py) | `Table_03_comparison.csv` | Preprocessing yield, segmentation validation logs and E04 CAM1 OCR agreement. |
| [Table 4](Tables/Table%204.docx) | §3.1 | [Table 4.py](codes/Table%204.py) | `Table_04.csv` | E02 assignment on 26 shared frames, archived mask capture and daily-area counts. |
| [Table 5](Tables/Table%205.docx) | §3.2 | [Table 5.py](codes/Table%205.py) | `Table_05.csv` | E07 hard- and soft-label comparison on 668 images from 19 held-out beds. |
| [Table 6](Tables/Table%206.docx) | §3.3 | [Table 6.py](codes/Table%206.py) | `Table_06.csv` | E05 input-group ablation using 268 test records. |
| [Table 7](Tables/Table%207.docx) | §3.3 | [Table 7.py](codes/Table%207.py) | `Table_07.csv` | E05 baseline CNN and four late-fusion predictions, including the 50:50 Blend. |
| [Table 8](Tables/Table%208.docx) | §3.4 | [Table 8.py](codes/Table%208.py) | `Table_08.csv` | Harvest decisions using archived stage predictions and the 50:50 Blend on 268 test records. |
| [Table 9](Tables/Table%209.docx) | §3.4 | [Table 9.py](codes/Table%209.py) | `Table_09_comparison.csv` | Four fixed example images, saved predictions and reconstructed area-based growth QC. |
| [Table 10](Tables/Table%2010.docx) | §3.5 | [Table 10.py](codes/Table%2010.py) | `Table_10.csv` | E03 single-frame slot assignment and separate CAM0 daily-area anomaly counts. |
| [Table 11](Tables/Table%2011.docx) | §3.5 | [Table 11.py](codes/Table%2011.py) | `Table_11.csv` | Cross-cycle regression and harvest metrics, with method-specific heading-stage results. |
| [Table S1](Tables/Table%20S1.docx) | Supplement, cited in §2.4·3.1 | [Table S1.py](codes/Table%20S1.py) | `Table_S01_comparison.csv` | Segmentation model configurations, split evidence and recorded mask validation. |
| [Table S2](Tables/Table%20S2.docx) | Supplement, cited in §2.4 | [Morphology extractor](../main_cycle%28260306_260504%29/preprocessing/8.%20Extract_features.py) | — | Regression definitions for image-derived morphology and structure. |
| [Table S3](Tables/Table%20S3.docx) | Supplement, cited in §2.4 | [Paired-view QC rules](../main_cycle%28260306_260504%29/preprocessing/9.%20Assess_growth.py) | — | Paired-view operational QC criteria and temporal windows. |
| [Table S4](Tables/Table%20S4.docx) | Supplement, cited in §2.5.2·3.3 | [E05 history construction](codes/research/e05/01_run_E5.py), [Feature inventory](data/mva/e5/run.json) | — | E05 history inputs and Stage 3 elapsed-day fallback. |
| [Table S5](Tables/Table%20S5.docx) | Supplement, cited in §2.5.2·3.3 | [E05 environment construction](codes/research/e05/01_run_E5.py), [Saved daily environment](data/mva/e5/daily_environment.csv) | — | E05 daily environment and seven-day features with the prior-day cutoff. |
| [Table S6](Tables/Table%20S6.docx) | Supplement, cited in §2.5.1·2.5.2 | [E07 matched classification](codes/research/classification/E7/run_e07.py), [E05 training receipt](data/mva/e5/run.json) | — | Matched classification settings and recorded late-fusion hyperparameters. |
| [Table S7](Tables/Table%20S7.docx) | Supplement, cited in §3.2 | [Table S7.py](codes/Table%20S7.py) | `Table_S07.csv` | E08 soft cross-entropy and ordinal CDF comparison on 668 test images. |
| [Table S8](Tables/Table%20S8.docx) | Supplement, cited in §2.5.2·3.3 | [Table S8.py](codes/Table%20S8.py) | `Table_S08.csv` | E09 metrics for 61 primary simultaneous image pairs and 81 pairs in the sensitivity analysis. |
