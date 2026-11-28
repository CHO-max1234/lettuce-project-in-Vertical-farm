"""E07 paired Hard/Soft experiment. Run from the classification code folder."""

from pathlib import Path

HARD_DIR = "Hard-label 재학습"
SOFT_DIR = "Soft-label 재학습"
PILOT_DIR = "01_실행점검"
CV_DIR = "02_5fold_비교"
FINAL_DIR = "03_최종평가"
PILOT_BATCHES = 8

from time import perf_counter

import numpy as np
import pandas as pd

from mva_stage_common import (
    FOLDS, HUMAN_COLUMNS, IMAGE_CACHE, SOURCE_FINAL, TABLE4_REFERENCE,
    aligned_probabilities, cli, initialize_cuda, load_inputs, paired_predictions, read_json,
    run_arm, save_csv, save_json, say, score, sha256, verify_paired_runs,
)


def verify_paper_predictions(inputs):
    reference = pd.read_csv(TABLE4_REFERENCE, encoding="utf-8-sig").set_index("sample_id", verify_integrity=True)
    if set(reference.index) != set(inputs.test.uid):
        raise ValueError("The manuscript Table 4 sample IDs differ from locked_test")
    aligned = reference.loc[inputs.test.uid]
    labels_match = np.array_equal(aligned.human_stage.to_numpy(), inputs.test.stage.to_numpy())
    targets_match = np.allclose(
        aligned[[f"human_p{i}" for i in range(5)]].to_numpy(),
        inputs.test[HUMAN_COLUMNS].to_numpy(), atol=1e-7, rtol=0,
    )
    if not labels_match or not targets_match:
        raise ValueError("The manuscript Table 4 targets differ from locked_test")
    for name in ("hard", "soft"):
        archive = SOURCE_FINAL / f"{name}_final" / "test_predictions.csv"
        archived = aligned_probabilities(inputs.test, archive)
        if not np.allclose(archived, aligned[[f"{name}_p{i}" for i in range(5)]].to_numpy(), atol=1e-7, rtol=0):
            raise ValueError(f"Archived {name} probabilities differ from the manuscript Table 4 file")
    return {
        "n_matching_ids_labels_and_probabilities": len(aligned),
        "original_row_order_matches": reference.index.tolist() == inputs.test.uid.tolist(),
        "table4_reference": str(TABLE4_REFERENCE),
    }


def run_pilot(inputs, root):
    started = perf_counter()
    say("verify archived image cache", file=IMAGE_CACHE.name)
    if sha256(IMAGE_CACHE) != inputs.image_cache_hash:
        raise ValueError("The archived image cache does not match PREPARED.json")
    reference = verify_paper_predictions(inputs)
    directory = root / PILOT_DIR
    hard = run_arm(inputs, 1, "hard_ce", directory / "hard_ce", pilot_batches=PILOT_BATCHES)
    soft = run_arm(inputs, 1, "soft_ce", directory / "soft_ce", pilot_batches=PILOT_BATCHES)
    verify_paired_runs(hard, soft)
    if any(result["history"][0]["updates"] != PILOT_BATCHES for result in (hard, soft)):
        raise ValueError("Pilot optimizer budget does not match the fixed batch count")
    save_json(directory / "pilot_summary.json", {
        "status": "passed",
        "scope": "development fold 1 only; smoke test with fixed batches per arm",
        "identical_parent_batch_order_first_augmented_image_weights_and_updates": True,
        "image_cache_sha256_match": True,
        "reference": reference,
        "fold": 1,
        "hard_train_loss": hard["history"][0]["train_loss"],
        "soft_train_loss": soft["history"][0]["train_loss"],
        "updates_per_arm": PILOT_BATCHES,
        "elapsed_seconds": perf_counter() - started,
        "gpu": hard["settings"]["gpu"],
        "torch": hard["settings"]["torch"],
    })
    say("E07 pilot passed", updates_per_arm=PILOT_BATCHES, matching_reference_ids=reference["n_matching_ids_labels_and_probabilities"])


def run_cv(inputs, root, folds):
    base_hard = root / HARD_DIR / "01_개발_5fold"
    base_soft = root / SOFT_DIR / "01_개발_5fold"
    for fold in folds:
        hard = run_arm(inputs, fold, "hard_ce", base_hard / f"fold_{fold}")
        soft = run_arm(inputs, fold, "soft_ce", base_soft / f"fold_{fold}")
        verify_paired_runs(hard, soft)
        say("E07 paired fold complete", fold=fold, hard_updates=sum(row["updates"] for row in hard["history"]),
            hard_macro_f1=hard["metrics"]["macro_f1"], soft_macro_f1=soft["metrics"]["macro_f1"])
    rows = []
    for fold in FOLDS:
        statuses = [base / f"fold_{fold}" / "DONE.json" for base in (base_hard, base_soft)]
        if all(path.is_file() for path in statuses):
            results = [read_json(path) for path in statuses]
            verify_paired_runs(*results)
            rows.extend({"fold": fold, "model": run["settings"]["variant"], **run["metrics"]} for run in results)
    save_csv(root / CV_DIR / "fold_metrics.csv", pd.DataFrame(rows))


def export_confusion(directory, model_matrices):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    labels = ["Hard additional training", "Soft additional training"]
    figure, axes = plt.subplots(1, 2, figsize=(8.1, 3.75), layout="constrained")
    for axis, (key, counts), label in zip(axes, model_matrices.items(), labels):
        totals = counts.sum(axis=1, keepdims=True)
        percentages = np.divide(100 * counts, totals, out=np.zeros_like(counts, dtype=float), where=totals > 0)
        heat = axis.imshow(percentages, cmap="Blues", vmin=0, vmax=100)
        for actual in range(5):
            for predicted in range(5):
                count = int(counts[actual, predicted])
                percent = float(percentages[actual, predicted])
                axis.text(predicted, actual, f"{count}\n{percent:.1f}%", ha="center", va="center",
                          fontsize=8, color="white" if percent > 52 else "#152739")
                rows.append({
                    "model": key, "actual_stage": actual, "predicted_stage": predicted,
                    "count": count, "row_fraction": percent / 100,
                })
        axis.set(xticks=range(5), yticks=range(5), xlabel="Predicted stage", ylabel="Human-assigned stage", title=label)
    figure.colorbar(heat, ax=axes, label="Percent within actual stage", shrink=0.78)
    figure.savefig(directory / "Fig_09_E07_confusion.png", dpi=400, facecolor="white")
    plt.close(figure)
    save_csv(directory / "confusion_counts.csv", pd.DataFrame(rows))


def run_final(inputs, root):
    verify_paper_predictions(inputs)
    hard_dir = root / HARD_DIR / "02_최종학습"
    soft_dir = root / SOFT_DIR / "02_최종학습"
    hard = run_arm(inputs, 0, "hard_ce", hard_dir)
    soft = run_arm(inputs, 0, "soft_ce", soft_dir)
    verify_paired_runs(hard, soft)
    before = aligned_probabilities(inputs.test, SOURCE_FINAL / "hard_final" / "test_predictions.csv")
    probabilities = {
        "hard_before": before,
        "hard_ce": aligned_probabilities(inputs.test, hard_dir / "predictions.csv"),
        "soft_ce": aligned_probabilities(inputs.test, soft_dir / "predictions.csv"),
    }
    directory = root / FINAL_DIR
    rows = []
    matrices = {}
    for model, p in probabilities.items():
        values, matrix = score(inputs.test, p)
        rows.append({"model": model, **values})
        if model != "hard_before":
            matrices[model] = matrix
    save_csv(directory / "Table_04_E07.csv", pd.DataFrame(rows))
    save_csv(directory / "test_predictions.csv", paired_predictions(inputs.test, probabilities))
    export_confusion(directory, matrices)
    save_json(directory / "final_summary.json", {
        "metrics": rows, "hard_settings": hard["settings"], "soft_settings": soft["settings"],
        "paired_conditions_verified": True, "test_image_ids_matched": len(inputs.test),
        "confusion_counts": {key: matrix.tolist() for key, matrix in matrices.items()},
    })
    say("E07 final comparison complete", rows=rows)


def main():
    parser = cli(__doc__, ("pilot", "cv", "final"))
    parser.add_argument("--fold", type=int, choices=FOLDS)
    args = parser.parse_args()
    initialize_cuda()
    inputs = load_inputs()
    root = args.out_root / "E7"
    if args.stage == "pilot":
        run_pilot(inputs, root)
    elif args.stage == "cv":
        run_cv(inputs, root, (args.fold,) if args.fold else FOLDS)
    else:
        run_final(inputs, root)


if __name__ == "__main__":
    main()
