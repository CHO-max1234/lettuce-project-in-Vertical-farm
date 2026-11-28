"""Audit the June splits, then compare ordinal CDF loss with the E07 Soft CE arm."""

from pathlib import Path

JUNE_ROOT = Path(
    r"D:\Googledrive\newfolder\양상추사진\양상추_테라웨이브"
    r"\정면 윗면 통합분석\5. 단계 분류 CNN 라벨링\Modeling_1"
)
ORDINAL_SOURCE = JUNE_ROOT / "4. cnn_5stage_softce_ordinal_loss_lambda010_outputs"
CORAL_SOURCE = JUNE_ROOT / "6. cnn_5stage_soft_coral_outputs"
JUNE_HARD = JUNE_ROOT / "1. cnn_5stage_outputs"
JUNE_SOFT = JUNE_ROOT / "2. cnn_5stage_soft_finetune_outputs"
AUDIT_DIR = "01_재사용판정"
CV_DIR = "02_개발_5fold"
FINAL_DIR = "03_최종평가"

from pickletools import genops
from zipfile import ZipFile

import pandas as pd

from E7.run_e07 import SOFT_DIR
from mva_stage_common import (
    FOLDS, aligned_probabilities, cli, initialize_cuda, load_inputs, paired_predictions,
    read_json, run_arm, save_csv, save_json, say, score, sha256, verify_paired_runs,
)


def checkpoint_path_field(path, field):
    """Read a saved path string from Torch archive metadata without unpickling."""
    with ZipFile(path) as archive:
        meta = next(name for name in archive.namelist() if name.endswith("/data.pkl"))
        strings = [arg for op, arg, _ in genops(archive.read(meta)) if op.name in ("BINUNICODE", "SHORT_BINUNICODE")]
    return strings[strings.index(field) + 1]


def audit_partition(path, names, beds):
    frame = pd.read_csv(path, encoding="utf-8-sig", dtype={"date": str})
    file_names = set(frame.filename.str.strip().str.casefold())
    bed_names = set(frame.bed.str.strip().str.casefold())
    matches = names & file_names
    return {
        "file": str(path), "n": len(frame), "matching_test_image_names": len(matches),
        "matching_test_beds": len(beds & bed_names),
        "date_first": frame.date.min(), "date_last": frame.date.max(),
    }, file_names


def run_audit(inputs, root):
    names = set(inputs.test.image_name.str.casefold())
    beds = set(inputs.test.bed.str.casefold())
    expected = JUNE_ROOT / "5. cnn_5stage_expected_regression_outputs"
    split_files = ("0. split_train.csv", "0. split_val.csv", "0. split_test.csv")
    specs = (
        {
            "variant": "Soft CE + Ordinal CDF",
            "files": tuple(ORDINAL_SOURCE / f"0. split_{part}_ordinal.csv" for part in ("train", "val", "test")),
            "reference_files": tuple(JUNE_SOFT / name for name in split_files),
            "checkpoint": ORDINAL_SOURCE / "best_val_total_loss.pt", "parent_key": "best_hard_model_path",
            "parent": JUNE_HARD / "best_efficientnet_b0_384.pt", "parent_train": JUNE_HARD / "split_train.csv",
            "split_description": "June image-level random split, same IDs as June Soft CE",
        },
        {
            "variant": "Soft-CORAL",
            "files": (CORAL_SOURCE / "0. split_train_★.csv", CORAL_SOURCE / split_files[1], CORAL_SOURCE / split_files[2]),
            "reference_files": tuple(expected / name for name in split_files),
            "checkpoint": CORAL_SOURCE / "best_val_expected_mae.pt", "parent_key": "init_ckpt",
            "parent": JUNE_SOFT / "best_val_expected_mae.pt", "parent_train": JUNE_SOFT / split_files[0],
            "split_description": "June expected-stage regression split",
        },
    )
    audit = []
    for spec in specs:
        saved_parent = checkpoint_path_field(spec["checkpoint"], spec["parent_key"])
        if Path(saved_parent.replace("\\", "/")).name != spec["parent"].name:
            raise ValueError(f"Archived initialization differs for {spec['variant']}: {saved_parent}")
        parts = {}
        names_by_partition = {}
        for role, source, reference in zip(("train", "validation", "test"), spec["files"], spec["reference_files"]):
            parts[role], names_by_partition[role] = audit_partition(source, names, beds)
            _, expected_names = audit_partition(reference, names, beds)
            if names_by_partition[role] != expected_names:
                raise ValueError(f"June {role} IDs differ from split provenance for {spec['variant']}")
        parent_counts, _ = audit_partition(spec["parent_train"], names, beds)
        union_overlap = len(names & (names_by_partition["train"] | names_by_partition["validation"]))
        if union_overlap == 0:
            raise ValueError(f"No June overlap found for {spec['variant']}; reassess the reuse decision")
        audit.append({
            "model": spec["variant"], "split_description": spec["split_description"],
            "test_images": len(names), "test_beds": len(beds), "checkpoint": str(spec["checkpoint"]),
            "archived_parent_path": saved_parent, "parent_checkpoint": str(spec["parent"]),
            "parent_train": parent_counts, "partitions": parts,
            "train_or_validation_matching_test_names": union_overlap,
            "decision": "Retrain on the final bed-group split",
        })
    directory = root / AUDIT_DIR
    save_json(directory / "reuse_audit.json", {
        "match_key": "Case-folded filename, using the original dated image names",
        "test_partition": "September manifest locked_test",
        "rows": audit,
    })
    save_csv(directory / "reuse_audit.csv", pd.DataFrame({
        "model": row["model"],
        "test_names_in_train": row["partitions"]["train"]["matching_test_image_names"],
        "test_names_in_validation": row["partitions"]["validation"]["matching_test_image_names"],
        "test_beds_in_train": row["partitions"]["train"]["matching_test_beds"],
        "test_names_in_parent_train": row["parent_train"]["matching_test_image_names"],
        "decision": row["decision"],
    } for row in audit))
    say("E08 reuse audit complete", models=[
        {"model": row["model"], "train_overlap": row["partitions"]["train"]["matching_test_image_names"],
         "validation_overlap": row["partitions"]["validation"]["matching_test_image_names"],
         "train_beds": row["partitions"]["train"]["matching_test_beds"]}
        for row in audit
    ])


def e07_soft_directory(e7, fold):
    arm = e7 / SOFT_DIR
    return arm / "02_최종학습" if fold == 0 else arm / "01_개발_5fold" / f"fold_{fold}"


def checked_e07_soft(e7, fold):
    directory = e07_soft_directory(e7, fold)
    result = read_json(directory / "DONE.json")
    if result["settings"]["variant"] != "soft_ce":
        raise ValueError("E08 baseline must be the E07 Soft CE arm")
    if result["predictions_sha256"] != sha256(directory / "predictions.csv"):
        raise ValueError("The E07 Soft CE predictions differ from the completed run")
    return result


def run_cv(inputs, root, e7):
    rows = []
    for fold in FOLDS:
        soft = checked_e07_soft(e7, fold)
        ordinal = run_arm(inputs, fold, "soft_ordinal", root / CV_DIR / f"fold_{fold}")
        verify_paired_runs(soft, ordinal)
        rows.extend({"fold": fold, "model": arm["settings"]["variant"], **arm["metrics"]} for arm in (soft, ordinal))
        save_csv(root / CV_DIR / "fold_metrics.csv", pd.DataFrame(rows))
        say("E08 paired fold complete", fold=fold, soft_macro_f1=soft["metrics"]["macro_f1"],
            ordinal_macro_f1=ordinal["metrics"]["macro_f1"])


def run_final(inputs, root, e7):
    directory = root / FINAL_DIR
    soft = checked_e07_soft(e7, 0)
    trained = directory / "ordinal"
    ordinal = run_arm(inputs, 0, "soft_ordinal", trained)
    verify_paired_runs(soft, ordinal)
    predictions = {
        "soft_ce": aligned_probabilities(inputs.test, e07_soft_directory(e7, 0) / "predictions.csv"),
        "soft_ordinal": aligned_probabilities(inputs.test, trained / "predictions.csv"),
    }
    rows = []
    counts = {}
    for model, probs in predictions.items():
        values, matrix = score(inputs.test, probs)
        rows.append({"model": model, **values})
        counts[model] = matrix.tolist()
    save_csv(directory / "Table_Appendix_E08.csv", pd.DataFrame(rows))
    save_csv(directory / "test_predictions.csv", paired_predictions(inputs.test, predictions))
    save_json(directory / "final_summary.json", {
        "metrics": rows, "ordinal_settings": ordinal["settings"],
        "paired_conditions_verified": True, "test_image_ids_matched": len(inputs.test),
        "confusion_counts": counts,
    })
    say("E08 final comparison complete", rows=rows)


def main():
    args = cli(__doc__, ("audit", "cv", "final")).parse_args()
    inputs = load_inputs()
    root = args.out_root / "E8"
    e7 = args.out_root / "E7"
    if args.stage == "audit":
        run_audit(inputs, root)
        return
    initialize_cuda()
    if args.stage == "cv":
        run_cv(inputs, root, e7)
    else:
        run_final(inputs, root, e7)


if __name__ == "__main__":
    main()
