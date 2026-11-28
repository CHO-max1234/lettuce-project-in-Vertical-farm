"""Shared training and scoring for the E07 and E08 heading-stage experiments."""

from pathlib import Path

PROJECT = Path(r"D:\Googledrive\양상추 분류모델")
SOURCE = Path(
    r"D:\Googledrive\newfolder\양상추사진\양상추_테라웨이브"
    r"\전처리,모델 성능개선\260915_0925_5. 분류와 회귀, 수확판단"
    r"\1. 생육 단계 CNN-Soft label\5. CNN 재학습"
)
RESULTS = (
    PROJECT / "관련논문" / "8안(Machine vision and application용 수정)"
    / "추가 실험" / "3. 분류 추가 검증"
)
TABLE4_REFERENCE = PROJECT / "practice code_for github" / "evaluation" / "data" / "Table_04_predictions.csv"
SOURCE_DATA = SOURCE / "00. 데이터와 분할"
SOURCE_FINAL = SOURCE / "03. 최종 비교와 결론"
MANIFEST = SOURCE_DATA / "manifest.csv"
IMAGE_CACHE = SOURCE_DATA / "images_384_uint8.npy"

SEED = 20260917
AMP_INITIAL_SCALE = 1024.0
ORDINAL_LAMBDA = 0.1
FOLDS = (1, 2, 3, 4, 5)
CLASSES = (0, 1, 2, 3, 4)
HUMAN_COLUMNS = [f"soft_{stage}" for stage in CLASSES]
PROB_COLUMNS = [f"p{stage}" for stage in CLASSES]

import argparse
from dataclasses import dataclass
import hashlib
from itertools import islice
import json
import os
import random
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import efficientnet_b0
from tqdm import tqdm


@dataclass(frozen=True)
class Inputs:
    development: pd.DataFrame
    test: pd.DataFrame
    config: dict
    learning_rates: tuple
    manifest_hash: str
    image_cache_hash: str


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(pending, path)


def save_csv(path, frame):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(pending, index=False, encoding="utf-8-sig")
    os.replace(pending, path)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def say(message, **fields):
    print(json.dumps({"step": message, **fields}, ensure_ascii=False, allow_nan=False), flush=True)


def cli(description, stages):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("stage", choices=stages)
    parser.add_argument("--out-root", type=Path, default=RESULTS)
    return parser


def load_inputs():
    config = read_json(SOURCE_DATA / "config.json")
    recipe = read_json(SOURCE_FINAL / "frozen_recipe.json")
    prepared = read_json(SOURCE_DATA / "PREPARED.json")
    manifest_hash = sha256(MANIFEST)
    if manifest_hash != prepared["manifest_sha256"]:
        raise ValueError("The archived manifest does not match PREPARED.json")
    rates = tuple(recipe["soft_learning_rates"])
    if rates != (0.00003,) * 7 or config["batch_size"] != 32 or not recipe["selected_camera_balance"]:
        raise ValueError("The archived recipe differs from the fixed E07 comparison settings")

    frame = pd.read_csv(MANIFEST, encoding="utf-8-sig")
    dev = frame.loc[frame.split == "development"].copy()
    test = frame.loc[frame.split == "locked_test"].copy()
    if (len(frame), len(dev), len(test), dev.group.nunique(), test.group.nunique()) != (3418, 2750, 668, 76, 19):
        raise ValueError("Unexpected development/test dimensions")
    if not frame.uid.is_unique or set(frame["index"]) != set(range(len(frame))):
        raise ValueError("Manifest image IDs or cache indices are invalid")
    if set(dev.fold) != set(FOLDS):
        raise ValueError("Development fold IDs differ from the archived five folds")
    for key in ("group", "sha256"):
        if set(dev[key]) & set(test[key]):
            raise ValueError(f"Development/test overlap in {key}")
    for fold in FOLDS:
        if set(dev.loc[dev.fold == fold, "group"]) & set(dev.loc[dev.fold != fold, "group"]):
            raise ValueError(f"A bed crosses training and validation in fold {fold}")
    check_probabilities(frame[HUMAN_COLUMNS].to_numpy(), "human targets")
    if not frame.stage.isin(CLASSES).all() or not frame.sample_weight.isin((0.5, 1.0)).all():
        raise ValueError("Unexpected hard label or confidence weight")

    cache = np.load(IMAGE_CACHE, mmap_mode="r")
    if cache.shape != (3418, 384, 384, 3) or cache.dtype != np.uint8:
        raise ValueError("Unexpected archived image cache dimensions or dtype")
    return Inputs(dev, test, config, rates, manifest_hash, prepared["image_cache_sha256"])


def check_probabilities(probabilities, label):
    if not np.isfinite(probabilities).all() or not ((probabilities >= 0) & (probabilities <= 1)).all():
        raise ValueError(f"Invalid probabilities in {label}")
    if probabilities.ndim != 2 or probabilities.shape[1] != len(CLASSES) or not np.allclose(
        probabilities.sum(axis=1), 1, atol=1e-6, rtol=0
    ):
        raise ValueError(f"Invalid probability dimensions or row sums in {label}")


def initialize_cuda():
    sys.stdout.reconfigure(encoding="utf-8")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required. Use the archived image_env_new Python environment.")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


class StageImages(Dataset):
    def __init__(self, frame, weights, config, train):
        self.indices = frame["index"].to_numpy(dtype=np.int64)
        self.hard = frame.stage.to_numpy(dtype=np.int64)
        self.soft = frame[HUMAN_COLUMNS].to_numpy(dtype=np.float32)
        self.weights = np.asarray(weights, dtype=np.float32)
        self.cache = None
        augmentation = [
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(5),
            transforms.RandomAffine(0, translate=(0.02, 0.02), scale=(0.97, 1.03)),
        ] if train else []
        self.transform = transforms.Compose([
            *augmentation,
            transforms.ToTensor(),
            transforms.Normalize(config["normalization_mean"], config["normalization_std"]),
        ])

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        if self.cache is None:
            self.cache = np.load(IMAGE_CACHE, mmap_mode="r")
        index = self.indices[item]
        image = self.transform(Image.fromarray(self.cache[index]))
        return image, self.hard[item], self.soft[item], self.weights[item], index


def make_loader(frame, weights, config, *, train, seed):
    workers = config["workers"]
    return DataLoader(
        StageImages(frame, weights, config, train),
        batch_size=config["batch_size"], shuffle=train, num_workers=workers,
        pin_memory=True, persistent_workers=workers > 0,
        generator=torch.Generator().manual_seed(seed),
    )


def training_weights(train):
    stage_count = train.stage.value_counts().reindex(CLASSES, fill_value=0)
    if (stage_count == 0).any():
        raise ValueError("At least one stage is absent from the training fold")
    class_weights = np.sqrt(stage_count.mean() / stage_count).clip(0.7, 1.5)
    camera_count = train.camera.value_counts()
    camera_weights = np.sqrt(camera_count.mean() / camera_count).clip(0.6, 2.0)
    weights = train.sample_weight * train.stage.map(class_weights) * train.camera.map(camera_weights)
    return weights.to_numpy(dtype=np.float32), class_weights.to_dict(), camera_weights.to_dict()


def hard_checkpoint(fold):
    if fold == 0:
        return SOURCE_FINAL / "hard_final" / "best.pt"
    return SOURCE / "01. Hard" / f"fold_{fold}" / "best.pt"


def partition(inputs, fold):
    if fold == 0:
        return inputs.development, inputs.development.iloc[0:0], inputs.test
    train = inputs.development.loc[inputs.development.fold != fold]
    validation = inputs.development.loc[inputs.development.fold == fold]
    return train, validation, validation


def load_hard_model(path, inputs, train, validation):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (
        checkpoint["manifest_sha256"] != inputs.manifest_hash
        or set(checkpoint["train_uids"]) != set(train.uid)
        or set(checkpoint["validation_uids"]) != set(validation.uid)
    ):
        raise ValueError(f"Hard checkpoint belongs to a different partition: {path}")
    model = efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(CLASSES))
    model.load_state_dict(checkpoint["model_state"])
    return model.to("cuda", memory_format=torch.channels_last)


def objective(logits, hard, soft, weight, variant):
    target = F.one_hot(hard, num_classes=len(CLASSES)).to(soft.dtype) if variant == "hard_ce" else soft
    logp = F.log_softmax(logits.float(), dim=1)
    per_image = -(target * logp).sum(dim=1)
    if variant == "soft_ordinal":
        cdf_error = logp.exp().cumsum(dim=1)[:, :-1] - soft.cumsum(dim=1)[:, :-1]
        per_image = per_image + ORDINAL_LAMBDA * cdf_error.square().mean(dim=1)
    return (per_image * weight).sum() / weight.sum()


def train_epoch(model, loader, optimizer, scaler, variant, label, limit):
    started = perf_counter()
    model.train()
    input_order = hashlib.sha256()
    first_augmented_image = None
    total_loss = 0.0
    updates = 0
    seen = 0
    batches = len(loader) if limit is None else min(limit, len(loader))
    for image, hard, soft, weight, index in tqdm(
        islice(loader, batches), total=batches, desc=label, file=sys.stdout, mininterval=3,
        disable=not sys.stdout.isatty(),
    ):
        input_order.update(index.numpy().astype("<i8", copy=False).tobytes())
        if first_augmented_image is None:
            first_augmented_image = hashlib.sha256(image[0].numpy().tobytes()).hexdigest()
        image = image.to("cuda", non_blocking=True, memory_format=torch.channels_last)
        hard = hard.to("cuda", non_blocking=True)
        soft = soft.to("cuda", non_blocking=True)
        weight = weight.to("cuda", non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(image)
        loss = objective(logits, hard, soft, weight, variant)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss in {label}")
        scale = scaler.get_scale()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 5)
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() < scale:
            raise FloatingPointError(f"AMP skipped an optimizer update in {label}")
        updates += 1
        total_loss += loss.detach().item() * len(hard)
        seen += len(hard)
    return {
        "train_loss": total_loss / seen, "images": seen, "updates": updates,
        "sample_order_sha256": input_order.hexdigest(),
        "first_augmented_image_sha256": first_augmented_image,
        "epoch_seconds": perf_counter() - started,
    }


@torch.inference_mode()
def infer(model, frame, config, seed):
    loader = make_loader(frame, np.ones(len(frame)), config, train=False, seed=seed)
    model.eval()
    probabilities = []
    for image, _, _, _, _ in loader:
        image = image.to("cuda", non_blocking=True, memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(image)
        probabilities.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
    return np.concatenate(probabilities)


def score(frame, probabilities):
    check_probabilities(probabilities, "model predictions")
    actual = frame.stage.to_numpy(dtype=np.int64)
    truth = frame[HUMAN_COLUMNS].to_numpy(dtype=np.float64)
    p = np.asarray(probabilities, dtype=np.float64)
    pred = p.argmax(axis=1)
    counts = np.zeros((len(CLASSES), len(CLASSES)), dtype=np.int64)
    np.add.at(counts, (actual, pred), 1)
    support = counts.sum(axis=1)
    f1_denom = support + counts.sum(axis=0)
    f1 = np.divide(2 * counts.diagonal(), f1_denom, out=np.zeros(len(CLASSES)), where=f1_denom > 0)
    large = int((np.abs(actual - pred) >= 2).sum())
    n = len(actual)
    values = {
        "n": n, "beds": int(frame.group.nunique()),
        "accuracy": float((pred == actual).mean()), "macro_f1": float(f1.mean()),
        "stage3_recall": float(counts[3, 3] / support[3]) if support[3] else None,
        "stage4_recall": float(counts[4, 4] / support[4]) if support[4] else None,
        "stage4_correct": int(counts[4, 4]), "stage4_n": int(support[4]),
        "large_errors": large, "large_error_rate": large / n,
        "expected_stage_mae": float(np.abs((p - truth) @ np.arange(len(CLASSES))).mean()),
        "soft_ce": float(-(truth * np.log(np.clip(p, 1e-8, 1))).sum(axis=1).mean()),
        "stage3_to_4": int(counts[3, 4]), "stage4_to_3": int(counts[4, 3]),
    }
    return values, counts


def verify_paired_runs(first, second):
    for key in ("fold", "manifest_sha256", "parent_sha256", "seed", "sample_weight_sha256", "batch_size", "learning_rates"):
        if first["settings"][key] != second["settings"][key]:
            raise ValueError(f"Comparison conditions differ on {key}")
    equal_history = ("updates", "images", "sample_order_sha256", "first_augmented_image_sha256")
    if len(first["history"]) != len(second["history"]):
        raise ValueError("The comparison arms have different epoch counts")
    for left, right in zip(first["history"], second["history"]):
        if any(left[key] != right[key] for key in equal_history):
            raise ValueError(f"The comparison arms differ on epoch {left['epoch']} inputs or updates")


def run_arm(inputs, fold, variant, directory, *, pilot_batches=None):
    if variant not in ("hard_ce", "soft_ce", "soft_ordinal"):
        raise ValueError(f"Unknown variant {variant}")
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint_file = directory / "checkpoint.pt"
    predictions_file = directory / "predictions.csv"
    status_file = directory / "DONE.json"
    train, validation, evaluation = partition(inputs, fold)
    weights, classes, cameras = training_weights(train)
    parent = hard_checkpoint(fold)
    rates = inputs.learning_rates[:1] if pilot_batches is not None else inputs.learning_rates
    seed = SEED + fold
    settings = {
        "variant": variant, "fold": fold, "seed": seed, "pilot_batches": pilot_batches,
        "parent": str(parent), "parent_sha256": sha256(parent),
        "manifest_sha256": inputs.manifest_hash, "image_cache_sha256": inputs.image_cache_hash,
        "source_sha256": sha256(Path(__file__)), "batch_size": inputs.config["batch_size"],
        "learning_rates": list(rates), "weight_decay": inputs.config["weight_decay"],
        "amp_initial_scale": AMP_INITIAL_SCALE, "weight_reduction": "weighted mean",
        "ordinal_lambda": ORDINAL_LAMBDA if variant == "soft_ordinal" else 0.0,
        "n_train": len(train), "n_validation": len(validation), "n_evaluation": len(evaluation),
        "class_weights": {str(stage): weight for stage, weight in classes.items()},
        "camera_weights": cameras,
        "sample_weight_sha256": hashlib.sha256(weights.astype("<f4", copy=False).tobytes()).hexdigest(),
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
        "checkpoint_selection": "fixed final epoch",
    }
    if status_file.is_file():
        done = read_json(status_file)
        if done["settings"] != settings or done["predictions_sha256"] != sha256(predictions_file):
            raise ValueError(f"Completed run settings or predictions changed in {directory}")
        if pilot_batches is None and done["checkpoint_sha256"] != sha256(checkpoint_file):
            raise ValueError(f"Completed checkpoint changed in {directory}")
        say("reuse completed run", variant=variant, fold=fold)
        return done

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = load_hard_model(parent, inputs, train, validation)
    loader = make_loader(train, weights, inputs.config, train=True, seed=seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=rates[0], weight_decay=settings["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", init_scale=AMP_INITIAL_SCALE, growth_interval=2048)
    history = []
    say("start training", variant=variant, fold=fold, epochs=len(rates), images=len(train), pilot_batches=pilot_batches)
    for epoch, rate in enumerate(rates, start=1):
        for group in optimizer.param_groups:
            group["lr"] = rate
        label = f"{variant} fold {fold} epoch {epoch}"
        record = train_epoch(model, loader, optimizer, scaler, variant, label, pilot_batches)
        history.append({"epoch": epoch, "learning_rate": rate, **record})
        save_csv(directory / "history.csv", pd.DataFrame(history))
        say("epoch complete", variant=variant, fold=fold, epoch=epoch,
            seconds=round(record["epoch_seconds"], 1), updates=record["updates"])

    del loader, optimizer, scaler
    probs = infer(model, evaluation, inputs.config, seed)
    values, counts = score(evaluation, probs)
    pred = evaluation[["uid", "bed", "group", "stage", "camera", *HUMAN_COLUMNS]].reset_index(drop=True)
    for index, column in enumerate(PROB_COLUMNS):
        pred[column] = probs[:, index]
    pred["pred_stage"] = probs.argmax(axis=1)
    save_csv(predictions_file, pred)
    done = {
        "settings": settings, "history": history, "metrics": values, "confusion_counts": counts.tolist(),
        "predictions_sha256": sha256(predictions_file),
    }
    if pilot_batches is None:
        pending = checkpoint_file.with_suffix(".pt.tmp")
        torch.save({
            "model_state": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            "settings": settings, "epoch": len(rates),
            "train_uids": train.uid.tolist(), "validation_uids": validation.uid.tolist(),
        }, pending)
        os.replace(pending, checkpoint_file)
        done["checkpoint_sha256"] = sha256(checkpoint_file)
    save_json(status_file, done)
    say("run complete", variant=variant, fold=fold, macro_f1=values["macro_f1"],
        stage4_recall=values["stage4_recall"], large_errors=values["large_errors"])
    return done


def aligned_probabilities(frame, file):
    saved = pd.read_csv(file, encoding="utf-8-sig").set_index("uid", verify_integrity=True)
    if set(saved.index) != set(frame.uid):
        raise ValueError(f"Prediction IDs differ from the expected test partition in {file}")
    saved = saved.loc[frame.uid]
    if not np.array_equal(saved.stage.to_numpy(), frame.stage.to_numpy()) or not np.allclose(
        saved[HUMAN_COLUMNS].to_numpy(), frame[HUMAN_COLUMNS].to_numpy(), atol=1e-7, rtol=0
    ):
        raise ValueError(f"Prediction labels differ from the manifest in {file}")
    return saved[PROB_COLUMNS].to_numpy()


def paired_predictions(frame, model_probabilities):
    combined = frame[["uid", "bed", "group", "stage", "camera", *HUMAN_COLUMNS]].reset_index(drop=True)
    for name, probabilities in model_probabilities.items():
        check_probabilities(probabilities, name)
        combined[f"{name}_pred_stage"] = probabilities.argmax(axis=1)
        for i, column in enumerate(PROB_COLUMNS):
            combined[f"{name}_{column}"] = probabilities[:, i]
    return combined
