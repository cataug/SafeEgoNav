#!/usr/bin/env python3
import os
import sys
import csv
import json
import time
import math
import random
import argparse
import subprocess
from pathlib import Path
from collections import Counter, defaultdict

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from PIL import Image
import torchvision.transforms as T
import torchvision.models as models


ROOT_DEFAULT = Path.home() / "ACVR"

OLD_LABELS = ["safe", "caution", "hazard", "blocked"]
BIN_LABELS = ["non_critical", "unsafe"]

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# =============================================================================
# Basic IO
# =============================================================================

def log(x):
    print(x, flush=True)


def read_json(path, default=None):
    path = Path(path)
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8", errors="ignore"))


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def write_csv(path, rows, cols):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        for r in rows:
            wr.writerow({c: r.get(c, "") for c in cols})


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


# =============================================================================
# Metrics
# =============================================================================

def safe_div(a, b):
    return a / b if b else 0.0


def binary_metrics(y_true, y_pred, p_unsafe=None):
    y_true = [int(x) for x in y_true]
    y_pred = [int(x) for x in y_pred]

    n = len(y_true)
    tp = sum(1 for a, b in zip(y_true, y_pred) if a == 1 and b == 1)
    tn = sum(1 for a, b in zip(y_true, y_pred) if a == 0 and b == 0)
    fp = sum(1 for a, b in zip(y_true, y_pred) if a == 0 and b == 1)
    fn = sum(1 for a, b in zip(y_true, y_pred) if a == 1 and b == 0)

    acc = safe_div(tp + tn, n)

    unsafe_precision = safe_div(tp, tp + fp)
    unsafe_recall = safe_div(tp, tp + fn)
    unsafe_f1 = safe_div(2 * unsafe_precision * unsafe_recall, unsafe_precision + unsafe_recall)

    safe_precision = safe_div(tn, tn + fn)
    safe_recall = safe_div(tn, tn + fp)
    safe_f1 = safe_div(2 * safe_precision * safe_recall, safe_precision + safe_recall)

    macro_f1 = 0.5 * (safe_f1 + unsafe_f1)
    balanced_acc = 0.5 * (safe_recall + unsafe_recall)

    unsafe_miss = safe_div(fn, tp + fn)
    false_alarm = safe_div(fp, fp + tn)

    out = {
        "n": n,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": acc,
        "balanced_accuracy": balanced_acc,
        "macro_f1": macro_f1,
        "unsafe_precision": unsafe_precision,
        "unsafe_recall": unsafe_recall,
        "unsafe_miss": unsafe_miss,
        "false_alarm": false_alarm,
        "safe_recall": safe_recall,
        "unsafe_f1": unsafe_f1,
        "safe_f1": safe_f1,
    }

    if p_unsafe is not None:
        out["auprc_unsafe"] = average_precision(y_true, p_unsafe)
    else:
        out["auprc_unsafe"] = 0.0

    return out


def average_precision(y_true, scores):
    """
    Simple AP/AUPRC for positive class unsafe=1.
    """
    pairs = sorted(zip(scores, y_true), key=lambda x: x[0], reverse=True)
    total_pos = sum(int(y) for _, y in pairs)
    if total_pos == 0:
        return 0.0

    tp = 0
    fp = 0
    prev_recall = 0.0
    ap = 0.0

    for score, y in pairs:
        if int(y) == 1:
            tp += 1
        else:
            fp += 1

        recall = tp / total_pos
        precision = tp / max(1, tp + fp)
        ap += precision * max(0.0, recall - prev_recall)
        prev_recall = recall

    return ap


def score_for_selection(metrics, mode, abstain_rate=0.0):
    """
    Model selection score on validation.
    """
    if mode == "safety":
        return (
            0.62 * metrics["unsafe_recall"]
            + 0.18 * metrics["auprc_unsafe"]
            + 0.12 * metrics["balanced_accuracy"]
            - 0.10 * metrics["false_alarm"]
            - 0.08 * abstain_rate
        )

    if mode == "balanced":
        return (
            0.32 * metrics["balanced_accuracy"]
            + 0.28 * metrics["macro_f1"]
            + 0.20 * metrics["auprc_unsafe"]
            + 0.20 * metrics["unsafe_recall"]
            - 0.08 * abstain_rate
        )

    # baseline/default
    return (
        0.40 * metrics["balanced_accuracy"]
        + 0.30 * metrics["macro_f1"]
        + 0.20 * metrics["auprc_unsafe"]
        + 0.10 * metrics["unsafe_recall"]
    )


# =============================================================================
# Data preparation
# =============================================================================

def prepare_binary_manifest(root):
    root = Path(root)
    src = root / "prepared_weak" / "manifest.json"
    if not src.exists():
        raise FileNotFoundError(
            f"Missing {src}. First run the previous BLV prepare stage, "
            f"so prepared_weak/manifest.json exists."
        )

    rows = read_json(src)
    out_rows = []

    for r in rows:
        old_label = int(r["label"])
        binary_label = 1 if old_label >= 2 else 0

        out = dict(r)
        out["old_label"] = old_label
        out["old_label_name"] = OLD_LABELS[old_label] if 0 <= old_label < 4 else str(old_label)
        out["binary_label"] = binary_label
        out["binary_label_name"] = BIN_LABELS[binary_label]
        out["label"] = binary_label
        out_rows.append(out)

    out_dir = root / "prepared_binary_v3"
    out_dir.mkdir(parents=True, exist_ok=True)

    write_json(out_dir / "manifest.json", out_rows)

    cols = [
        "image", "split",
        "old_label", "old_label_name",
        "binary_label", "binary_label_name",
        "label",
    ]
    write_csv(out_dir / "manifest.csv", out_rows, cols)

    stats = {
        "created_at": now(),
        "source_manifest": str(src),
        "n_total": len(out_rows),
        "splits": {},
        "mapping": {
            "non_critical": "safe + caution",
            "unsafe": "hazard + blocked",
        },
    }

    for split in sorted(set(r["split"] for r in out_rows)):
        sub = [r for r in out_rows if r["split"] == split]
        stats["splits"][split] = {
            "n": len(sub),
            "old_label_counts": dict(Counter(r["old_label_name"] for r in sub)),
            "binary_label_counts": dict(Counter(r["binary_label_name"] for r in sub)),
        }

    write_json(out_dir / "stats.json", stats)

    log("=" * 80)
    log("[PREPARE BINARY V3 DONE]")
    log(json.dumps(stats, indent=2, ensure_ascii=False))
    log("=" * 80)

    return out_rows


def load_binary_manifest(root):
    path = Path(root) / "prepared_binary_v3" / "manifest.json"
    if not path.exists():
        return prepare_binary_manifest(root)
    return read_json(path)


# =============================================================================
# Dataset
# =============================================================================

class BinaryRiskDataset(Dataset):
    def __init__(self, rows, img_size=224, train=False):
        self.rows = rows
        self.train = train

        if train:
            self.tf = T.Compose([
                T.Resize((img_size, img_size)),
                T.RandomHorizontalFlip(p=0.35),
                T.ColorJitter(brightness=0.20, contrast=0.20, saturation=0.15),
                T.RandomRotation(degrees=5),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225]),
            ])
        else:
            self.tf = T.Compose([
                T.Resize((img_size, img_size)),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225]),
            ])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        img = Image.open(r["image"]).convert("RGB")
        x = self.tf(img)
        y = int(r["label"])
        return x, y, r["image"]


# =============================================================================
# Models
# =============================================================================

def try_weights(weight_class):
    try:
        return weight_class.DEFAULT
    except Exception:
        return None


def make_model(model_name, pretrained=True, freeze_backbone=False):
    """
    Output: logits for 2 classes.
    """
    if model_name == "mobilenet_v3_small":
        weights = None
        if pretrained:
            try:
                weights = models.MobileNet_V3_Small_Weights.DEFAULT
            except Exception:
                weights = None

        try:
            m = models.mobilenet_v3_small(weights=weights)
        except Exception as e:
            log(f"[WARN] MobileNet pretrained load failed: {e}")
            m = models.mobilenet_v3_small(weights=None)

        if freeze_backbone:
            for p in m.features.parameters():
                p.requires_grad = False

        in_f = m.classifier[-1].in_features
        m.classifier[-1] = nn.Linear(in_f, 2)
        return m

    if model_name == "resnet18":
        weights = None
        if pretrained:
            try:
                weights = models.ResNet18_Weights.DEFAULT
            except Exception:
                weights = None

        try:
            m = models.resnet18(weights=weights)
        except Exception as e:
            log(f"[WARN] ResNet18 pretrained load failed: {e}")
            m = models.resnet18(weights=None)

        if freeze_backbone:
            for name, p in m.named_parameters():
                p.requires_grad = False

        in_f = m.fc.in_features
        m.fc = nn.Linear(in_f, 2)
        for p in m.fc.parameters():
            p.requires_grad = True
        return m

    if model_name == "efficientnet_b0":
        weights = None
        if pretrained:
            try:
                weights = models.EfficientNet_B0_Weights.DEFAULT
            except Exception:
                weights = None

        try:
            m = models.efficientnet_b0(weights=weights)
        except Exception as e:
            log(f"[WARN] EfficientNet-B0 pretrained load failed: {e}")
            m = models.efficientnet_b0(weights=None)

        if freeze_backbone:
            for p in m.features.parameters():
                p.requires_grad = False

        in_f = m.classifier[-1].in_features
        m.classifier[-1] = nn.Linear(in_f, 2)
        for p in m.classifier[-1].parameters():
            p.requires_grad = True
        return m

    raise ValueError(f"Unknown model_name={model_name}")


# =============================================================================
# Loss
# =============================================================================

class FocalLoss(nn.Module):
    def __init__(self, weight=None, gamma=2.0):
        super().__init__()
        self.weight = weight
        self.gamma = gamma

    def forward(self, logits, target):
        ce = nn.functional.cross_entropy(
            logits, target, weight=self.weight, reduction="none"
        )
        pt = torch.exp(-ce)
        loss = ((1.0 - pt) ** self.gamma) * ce
        return loss.mean()


def make_loss(loss_name, class_weights, device):
    w = torch.tensor(class_weights, dtype=torch.float32).to(device)

    if loss_name == "focal":
        return FocalLoss(weight=w, gamma=2.0)

    if loss_name == "ce":
        return nn.CrossEntropyLoss(weight=w)

    raise ValueError(loss_name)


# =============================================================================
# Prediction/calibration
# =============================================================================

@torch.no_grad()
def predict_model(model, loader, device):
    model.eval()
    y_true = []
    y_pred_raw = []
    p_unsafe = []
    paths = []

    for x, y, p in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x)
        probs = torch.softmax(logits, dim=1)
        pu = probs[:, 1]
        pred = (pu >= 0.5).long()

        y_true += y.tolist()
        y_pred_raw += pred.cpu().tolist()
        p_unsafe += pu.cpu().tolist()
        paths += list(p)

    return y_true, y_pred_raw, p_unsafe, paths


def apply_threshold(p_unsafe, threshold=0.5, abstain_margin=0.0, abstain_enabled=False):
    preds = []
    abstains = []

    for p in p_unsafe:
        p = float(p)
        abstain = False

        if abstain_enabled and abstain_margin > 0:
            if abs(p - threshold) <= abstain_margin:
                abstain = True

        if abstain:
            # Safety-first: abstention is operationally treated as caution/unsafe.
            pred = 1
        else:
            pred = 1 if p >= threshold else 0

        preds.append(pred)
        abstains.append(int(abstain))

    return preds, abstains


def tune_binary_threshold(y_true, p_unsafe, mode="balanced", abstention=True):
    if mode == "none":
        margin = 0.10 if abstention else 0.0
        preds, abst = apply_threshold(
            p_unsafe, threshold=0.5,
            abstain_margin=margin,
            abstain_enabled=abstention
        )
        m = binary_metrics(y_true, preds, p_unsafe)
        return {
            "threshold": 0.5,
            "abstain_margin": margin,
            "abstention": bool(abstention),
            "score": score_for_selection(m, "balanced", sum(abst) / max(1, len(abst))),
            "metrics": m,
            "abstain_rate": sum(abst) / max(1, len(abst)),
        }

    thresholds = [round(x, 3) for x in [
        0.05, 0.075, 0.10, 0.125, 0.15, 0.175,
        0.20, 0.225, 0.25, 0.275, 0.30, 0.325,
        0.35, 0.375, 0.40, 0.425, 0.45, 0.475,
        0.50, 0.525, 0.55, 0.575, 0.60, 0.625,
        0.65, 0.675, 0.70, 0.75, 0.80, 0.85, 0.90
    ]]

    margins = [0.0]
    if abstention:
        margins = [0.0, 0.025, 0.05, 0.075, 0.10, 0.125, 0.15]

    best = None

    for thr in thresholds:
        for margin in margins:
            preds, abst = apply_threshold(
                p_unsafe,
                threshold=thr,
                abstain_margin=margin,
                abstain_enabled=abstention,
            )
            m = binary_metrics(y_true, preds, p_unsafe)
            abstain_rate = sum(abst) / max(1, len(abst))
            s = score_for_selection(m, mode, abstain_rate)

            rec = {
                "threshold": thr,
                "abstain_margin": margin,
                "abstention": bool(abstention),
                "score": s,
                "metrics": m,
                "abstain_rate": abstain_rate,
            }

            if best is None or rec["score"] > best["score"]:
                best = rec

    return best


# =============================================================================
# Job definitions
# =============================================================================

def build_jobs():
    seeds = [42, 43, 44]
    jobs = []

    # Deterministic baselines.
    jobs.append({
        "job_id": "B0_majority_noncritical",
        "group": "baseline",
        "method": "Majority non-critical",
        "kind": "deterministic",
        "deterministic_pred": 0,
        "seed": None,
    })

    jobs.append({
        "job_id": "B1_conservative_unsafe",
        "group": "baseline",
        "method": "Conservative unsafe",
        "kind": "deterministic",
        "deterministic_pred": 1,
        "seed": None,
    })

    neural_templates = [
        {
            "prefix": "B2_frozen_resnet18",
            "group": "baseline",
            "method": "Frozen ResNet18 + linear",
            "model": "resnet18",
            "freeze_backbone": True,
            "loss": "ce",
            "balanced_sampler": True,
            "calibration": "none",
            "mode": "balanced",
            "abstention": False,
        },
        {
            "prefix": "B3_frozen_efficientnet_b0",
            "group": "baseline",
            "method": "Frozen EfficientNet-B0 + linear",
            "model": "efficientnet_b0",
            "freeze_backbone": True,
            "loss": "ce",
            "balanced_sampler": True,
            "calibration": "none",
            "mode": "balanced",
            "abstention": False,
        },
        {
            "prefix": "B4_mobilenetv3_binary_ft",
            "group": "baseline",
            "method": "MobileNetV3 binary fine-tune",
            "model": "mobilenet_v3_small",
            "freeze_backbone": False,
            "loss": "ce",
            "balanced_sampler": True,
            "calibration": "none",
            "mode": "balanced",
            "abstention": False,
        },
        {
            "prefix": "B5_resnet18_binary_ft",
            "group": "baseline",
            "method": "ResNet18 binary fine-tune",
            "model": "resnet18",
            "freeze_backbone": False,
            "loss": "ce",
            "balanced_sampler": True,
            "calibration": "none",
            "mode": "balanced",
            "abstention": False,
        },
        {
            "prefix": "M1_safeegonav_balanced",
            "group": "main",
            "method": "SafeEgoNav-Balanced",
            "model": "resnet18",
            "freeze_backbone": False,
            "loss": "focal",
            "balanced_sampler": True,
            "calibration": "balanced",
            "mode": "balanced",
            "abstention": True,
        },
        {
            "prefix": "M2_safeegonav_safety",
            "group": "main",
            "method": "SafeEgoNav-Safety",
            "model": "resnet18",
            "freeze_backbone": False,
            "loss": "focal",
            "balanced_sampler": True,
            "calibration": "safety",
            "mode": "safety",
            "abstention": True,
        },
        {
            "prefix": "A1_no_focal_loss",
            "group": "ablation",
            "method": "w/o focal loss",
            "model": "resnet18",
            "freeze_backbone": False,
            "loss": "ce",
            "balanced_sampler": True,
            "calibration": "balanced",
            "mode": "balanced",
            "abstention": True,
        },
        {
            "prefix": "A2_no_balanced_sampler",
            "group": "ablation",
            "method": "w/o balanced sampler",
            "model": "resnet18",
            "freeze_backbone": False,
            "loss": "focal",
            "balanced_sampler": False,
            "calibration": "balanced",
            "mode": "balanced",
            "abstention": True,
        },
        {
            "prefix": "A3_no_safety_calibration",
            "group": "ablation",
            "method": "w/o safety calibration",
            "model": "resnet18",
            "freeze_backbone": False,
            "loss": "focal",
            "balanced_sampler": True,
            "calibration": "none",
            "mode": "balanced",
            "abstention": True,
        },
        {
            "prefix": "A4_no_abstention_gate",
            "group": "ablation",
            "method": "w/o abstention gate",
            "model": "resnet18",
            "freeze_backbone": False,
            "loss": "focal",
            "balanced_sampler": True,
            "calibration": "balanced",
            "mode": "balanced",
            "abstention": False,
        },
    ]

    for tmpl in neural_templates:
        for seed in seeds:
            j = dict(tmpl)
            j["seed"] = seed
            j["kind"] = "neural"
            j["job_id"] = f"{tmpl['prefix']}_seed{seed}"
            jobs.append(j)

    assert len(jobs) == 32, f"Expected 32 jobs, got {len(jobs)}"
    return jobs


def make_jobs(root):
    root = Path(root)
    jobs = build_jobs()
    exp = root / "EXPERIMENTS_BINARY_V3"
    exp.mkdir(parents=True, exist_ok=True)
    write_json(exp / "jobs.json", jobs)

    log("=" * 80)
    log(f"[JOBS V3] saved: {exp / 'jobs.json'}")
    log(f"total jobs: {len(jobs)}")
    log("=" * 80)

    for j in jobs:
        log(f"{j['job_id']}")

    return jobs


def get_job(root, job_id):
    jobs_path = Path(root) / "EXPERIMENTS_BINARY_V3" / "jobs.json"
    if not jobs_path.exists():
        make_jobs(root)
    jobs = read_json(jobs_path)
    for j in jobs:
        if j["job_id"] == job_id:
            return j
    raise KeyError(f"Unknown job_id={job_id}")


# =============================================================================
# Run deterministic
# =============================================================================

def run_deterministic_job(root, job):
    root = Path(root)
    manifest = load_binary_manifest(root)
    test_rows = [r for r in manifest if r["split"] == "test"]

    y_true = [int(r["label"]) for r in test_rows]
    pred_value = int(job["deterministic_pred"])
    y_pred = [pred_value for _ in y_true]
    p_unsafe = [float(pred_value) for _ in y_true]

    m = binary_metrics(y_true, y_pred, p_unsafe)

    job_dir = root / "EXPERIMENTS_BINARY_V3" / "jobs" / job["job_id"]
    job_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for r, pred, pu in zip(test_rows, y_pred, p_unsafe):
        rows.append({
            "image": r["image"],
            "gt": int(r["label"]),
            "gt_name": BIN_LABELS[int(r["label"])],
            "pred": int(pred),
            "pred_name": BIN_LABELS[int(pred)],
            "p_unsafe": pu,
            "abstain": 0,
        })

    result = {
        "job_id": job["job_id"],
        "group": job["group"],
        "method": job["method"],
        "kind": "deterministic",
        "seed": None,
        "model": "none",
        "loss": "none",
        "balanced_sampler": False,
        "calibration": "none",
        "abstention": False,
        "threshold": None,
        "abstain_margin": 0.0,
        "abstain_rate": 0.0,
        "test_metrics": m,
        "n_test": len(test_rows),
        "created_at": now(),
    }

    write_json(job_dir / "job.json", job)
    write_json(job_dir / "metrics.json", result)
    write_json(job_dir / "predictions.json", rows)
    write_csv(
        job_dir / "predictions.csv",
        rows,
        ["image", "gt", "gt_name", "pred", "pred_name", "p_unsafe", "abstain"]
    )
    write_json(job_dir / "done.json", {"done": True, "time": now()})

    log(json.dumps(result, indent=2, ensure_ascii=False))


# =============================================================================
# Run neural
# =============================================================================

def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def split_rows(manifest):
    return (
        [r for r in manifest if r["split"] == "train"],
        [r for r in manifest if r["split"] == "val"],
        [r for r in manifest if r["split"] == "test"],
    )


def class_weights_from_rows(rows):
    counts = Counter(int(r["label"]) for r in rows)
    # inverse frequency, normalized to mean around 1
    w0 = 1.0 / max(1, counts.get(0, 0))
    w1 = 1.0 / max(1, counts.get(1, 0))
    s = w0 + w1
    return [2 * w0 / s, 2 * w1 / s], counts


def make_train_loader(train_ds, train_rows, batch, workers, balanced_sampler, device):
    if balanced_sampler:
        counts = Counter(int(r["label"]) for r in train_rows)
        sample_weights = [1.0 / max(1, counts[int(r["label"])]) for r in train_rows]
        sampler = WeightedRandomSampler(
            sample_weights,
            num_samples=len(sample_weights),
            replacement=True
        )
        return DataLoader(
            train_ds,
            batch_size=batch,
            sampler=sampler,
            num_workers=workers,
            pin_memory=(device.type == "cuda"),
        )

    return DataLoader(
        train_ds,
        batch_size=batch,
        shuffle=True,
        num_workers=workers,
        pin_memory=(device.type == "cuda"),
    )


def evaluate_with_calibration(model, loader, device, calibration, mode, abstention):
    y_true, raw_pred, p_unsafe, paths = predict_model(model, loader, device)

    if calibration == "none":
        tuned = tune_binary_threshold(
            y_true, p_unsafe,
            mode="none",
            abstention=abstention
        )
    else:
        tuned = tune_binary_threshold(
            y_true, p_unsafe,
            mode=mode,
            abstention=abstention
        )

    preds, abst = apply_threshold(
        p_unsafe,
        threshold=tuned["threshold"],
        abstain_margin=tuned["abstain_margin"],
        abstain_enabled=abstention,
    )
    m = binary_metrics(y_true, preds, p_unsafe)
    abstain_rate = sum(abst) / max(1, len(abst))

    return {
        "y_true": y_true,
        "preds": preds,
        "p_unsafe": p_unsafe,
        "paths": paths,
        "abstain": abst,
        "threshold": tuned["threshold"],
        "abstain_margin": tuned["abstain_margin"],
        "metrics": m,
        "abstain_rate": abstain_rate,
        "score": score_for_selection(m, mode, abstain_rate),
    }


def run_neural_job(root, job, args):
    root = Path(root)
    job_id = job["job_id"]
    seed = int(job["seed"])
    set_seed(seed)

    job_dir = root / "EXPERIMENTS_BINARY_V3" / "jobs" / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    done_path = job_dir / "done.json"
    if done_path.exists() and not args.force:
        log(f"[SKIP DONE] {job_id}")
        return

    device = torch.device("cpu")
    if args.gpu != "cpu" and torch.cuda.is_available():
        device = torch.device(f"cuda:{int(args.gpu)}")

    manifest = load_binary_manifest(root)
    train_rows, val_rows, test_rows = split_rows(manifest)

    img_size = args.img_size
    train_ds = BinaryRiskDataset(train_rows, img_size=img_size, train=True)
    val_ds = BinaryRiskDataset(val_rows, img_size=img_size, train=False)
    test_ds = BinaryRiskDataset(test_rows, img_size=img_size, train=False)

    class_weights, counts = class_weights_from_rows(train_rows)

    train_loader = make_train_loader(
        train_ds=train_ds,
        train_rows=train_rows,
        batch=args.batch,
        workers=args.workers,
        balanced_sampler=bool(job["balanced_sampler"]),
        device=device,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
    )

    model = make_model(
        model_name=job["model"],
        pretrained=True,
        freeze_backbone=bool(job["freeze_backbone"]),
    ).to(device)

    loss_fn = make_loss(job["loss"], class_weights, device)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best_score = -1e18
    best_path = job_dir / "best.pt"
    history = []

    log("=" * 80)
    log(f"[RUN JOB] {job_id}")
    log(f"device={device}")
    log(f"job={json.dumps(job, ensure_ascii=False)}")
    log(f"train={len(train_rows)} val={len(val_rows)} test={len(test_rows)}")
    log(f"train_binary_counts={dict(counts)}")
    log(f"class_weights={class_weights}")
    log("=" * 80)

    for ep in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        seen = 0

        for x, y, _ in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()

            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(params, args.grad_clip)

            opt.step()

            total_loss += loss.item() * x.size(0)
            seen += x.size(0)

        sch.step()

        val_eval = evaluate_with_calibration(
            model=model,
            loader=val_loader,
            device=device,
            calibration=job["calibration"],
            mode=job["mode"],
            abstention=bool(job["abstention"]),
        )

        train_loss = total_loss / max(1, seen)
        val_m = val_eval["metrics"]
        val_score = val_eval["score"]

        rec = {
            "epoch": ep,
            "train_loss": train_loss,
            "val_score": val_score,
            "threshold": val_eval["threshold"],
            "abstain_margin": val_eval["abstain_margin"],
            "abstain_rate": val_eval["abstain_rate"],
            "val_metrics": val_m,
        }
        history.append(rec)

        log(
            f"[{job_id}] ep={ep:03d} "
            f"loss={train_loss:.4f} "
            f"score={val_score:.4f} "
            f"bal_acc={val_m['balanced_accuracy']:.4f} "
            f"mf1={val_m['macro_f1']:.4f} "
            f"unsafe_rec={val_m['unsafe_recall']:.4f} "
            f"unsafe_miss={val_m['unsafe_miss']:.4f} "
            f"auprc={val_m['auprc_unsafe']:.4f} "
            f"thr={val_eval['threshold']} "
            f"abs={val_eval['abstain_rate']:.4f}"
        )

        if val_score > best_score:
            best_score = val_score
            torch.save(
                {
                    "model": model.state_dict(),
                    "job": job,
                    "epoch": ep,
                    "val_score": val_score,
                    "threshold": val_eval["threshold"],
                    "abstain_margin": val_eval["abstain_margin"],
                    "abstention": bool(job["abstention"]),
                    "img_size": img_size,
                },
                best_path,
            )

    ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt["model"])

    # Final tune on val from best checkpoint.
    val_eval = evaluate_with_calibration(
        model=model,
        loader=val_loader,
        device=device,
        calibration=job["calibration"],
        mode=job["mode"],
        abstention=bool(job["abstention"]),
    )

    threshold = val_eval["threshold"]
    abstain_margin = val_eval["abstain_margin"]

    y_true, raw_pred, p_unsafe, paths = predict_model(model, test_loader, device)
    y_pred, abst = apply_threshold(
        p_unsafe,
        threshold=threshold,
        abstain_margin=abstain_margin,
        abstain_enabled=bool(job["abstention"]),
    )
    test_m = binary_metrics(y_true, y_pred, p_unsafe)
    abstain_rate = sum(abst) / max(1, len(abst))

    pred_rows = []
    for p, gt, pred, pu, ab in zip(paths, y_true, y_pred, p_unsafe, abst):
        pred_rows.append({
            "image": p,
            "gt": int(gt),
            "gt_name": BIN_LABELS[int(gt)],
            "pred": int(pred),
            "pred_name": BIN_LABELS[int(pred)],
            "p_unsafe": float(pu),
            "abstain": int(ab),
        })

    result = {
        "job_id": job_id,
        "group": job["group"],
        "method": job["method"],
        "kind": "neural",
        "seed": seed,
        "model": job["model"],
        "freeze_backbone": bool(job["freeze_backbone"]),
        "loss": job["loss"],
        "balanced_sampler": bool(job["balanced_sampler"]),
        "calibration": job["calibration"],
        "mode": job["mode"],
        "abstention": bool(job["abstention"]),
        "threshold": threshold,
        "abstain_margin": abstain_margin,
        "abstain_rate": abstain_rate,
        "best_epoch": int(ckpt["epoch"]),
        "best_val_score": float(ckpt["val_score"]),
        "val_metrics_at_final_threshold": val_eval["metrics"],
        "test_metrics": test_m,
        "n_train": len(train_rows),
        "n_val": len(val_rows),
        "n_test": len(test_rows),
        "weights": str(best_path),
        "created_at": now(),
    }

    write_json(job_dir / "job.json", job)
    write_json(job_dir / "history.json", history)
    write_json(job_dir / "metrics.json", result)
    write_json(job_dir / "predictions.json", pred_rows)
    write_csv(
        job_dir / "predictions.csv",
        pred_rows,
        ["image", "gt", "gt_name", "pred", "pred_name", "p_unsafe", "abstain"]
    )
    write_json(job_dir / "done.json", {"done": True, "time": now()})

    if (job_dir / "failed.json").exists():
        (job_dir / "failed.json").unlink()

    log("=" * 80)
    log("[JOB DONE]")
    log(json.dumps(result, indent=2, ensure_ascii=False))
    log("=" * 80)


def run_job(root, job_id, args):
    root = Path(root)
    job = get_job(root, job_id)

    job_dir = root / "EXPERIMENTS_BINARY_V3" / "jobs" / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    try:
        if job["kind"] == "deterministic":
            run_deterministic_job(root, job)
        else:
            run_neural_job(root, job, args)
    except Exception as e:
        import traceback
        err = {
            "job_id": job_id,
            "time": now(),
            "error": repr(e),
            "traceback": traceback.format_exc(),
        }
        write_json(job_dir / "failed.json", err)
        log("[FAILED]")
        log(json.dumps(err, indent=2, ensure_ascii=False))
        raise


# =============================================================================
# Scheduler
# =============================================================================

def query_gpus():
    try:
        cmd = [
            "nvidia-smi",
            "--query-gpu=index,memory.free,memory.total",
            "--format=csv,noheader,nounits",
        ]
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL)
        gpus = []
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3:
                gpus.append({
                    "index": int(parts[0]),
                    "free": int(parts[1]),
                    "total": int(parts[2]),
                })
        return gpus
    except Exception:
        return []


def launch(root, args):
    root = Path(root)
    exp = root / "EXPERIMENTS_BINARY_V3"
    logs = exp / "logs"
    logs.mkdir(parents=True, exist_ok=True)

    jobs_path = exp / "jobs.json"
    if not jobs_path.exists():
        make_jobs(root)

    jobs = read_json(jobs_path)

    pending = []
    for j in jobs:
        job_dir = exp / "jobs" / j["job_id"]
        if (job_dir / "done.json").exists() and not args.force:
            continue
        pending.append(j)

    log("=" * 80)
    log("[LAUNCH V3]")
    log(f"total jobs={len(jobs)} pending={len(pending)}")
    log(f"max_per_gpu={args.max_per_gpu} min_free_mb={args.min_free_mb}")
    log("=" * 80)

    running = {}
    queue = list(pending)

    # Run deterministic baselines immediately on CPU first.
    deterministic = [j for j in queue if j["kind"] == "deterministic"]
    queue = [j for j in queue if j["kind"] != "deterministic"]

    for j in deterministic:
        log(f"[RUN deterministic] {j['job_id']}")
        run_job(root, j["job_id"], args)

    while queue or running:
        # Check finished.
        finished = []
        for key, rec in running.items():
            ret = rec["proc"].poll()
            if ret is not None:
                finished.append(key)

        for key in finished:
            rec = running.pop(key)
            log(f"[FINISHED] {rec['job_id']} gpu={rec['gpu']} ret={rec['proc'].returncode}")

        if queue:
            gpus = query_gpus()

            if not gpus:
                # CPU fallback: one job at a time.
                if not running:
                    gpu_key = "cpu"
                    j = queue.pop(0)
                    log_file = logs / f"{j['job_id']}.log"
                    cmd = [
                        sys.executable, str(Path(__file__).resolve()),
                        "run-job",
                        "--root", str(root),
                        "--job-id", j["job_id"],
                        "--gpu", "cpu",
                        "--epochs", str(args.epochs),
                        "--batch", str(args.batch),
                        "--workers", str(args.workers),
                        "--img-size", str(args.img_size),
                        "--lr", str(args.lr),
                        "--weight-decay", str(args.weight_decay),
                        "--grad-clip", str(args.grad_clip),
                    ]
                    if args.force:
                        cmd.append("--force")

                    f = log_file.open("w", encoding="utf-8")
                    p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT)
                    running[j["job_id"]] = {
                        "proc": p,
                        "job_id": j["job_id"],
                        "gpu": gpu_key,
                        "log": str(log_file),
                    }
                    log(f"[LAUNCH CPU] {j['job_id']} log={log_file}")

            else:
                counts = Counter(rec["gpu"] for rec in running.values())

                for gpu in gpus:
                    if not queue:
                        break

                    idx = gpu["index"]
                    if gpu["free"] < args.min_free_mb:
                        continue

                    if counts[idx] >= args.max_per_gpu:
                        continue

                    j = queue.pop(0)
                    log_file = logs / f"{j['job_id']}.log"

                    cmd = [
                        sys.executable, str(Path(__file__).resolve()),
                        "run-job",
                        "--root", str(root),
                        "--job-id", j["job_id"],
                        "--gpu", str(idx),
                        "--epochs", str(args.epochs),
                        "--batch", str(args.batch),
                        "--workers", str(args.workers),
                        "--img-size", str(args.img_size),
                        "--lr", str(args.lr),
                        "--weight-decay", str(args.weight_decay),
                        "--grad-clip", str(args.grad_clip),
                    ]
                    if args.force:
                        cmd.append("--force")

                    env = os.environ.copy()
                    env["CUDA_VISIBLE_DEVICES"] = str(idx)

                    f = log_file.open("w", encoding="utf-8")
                    p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)

                    running[j["job_id"]] = {
                        "proc": p,
                        "job_id": j["job_id"],
                        "gpu": idx,
                        "log": str(log_file),
                    }
                    counts[idx] += 1

                    log(
                        f"[LAUNCH GPU {idx}] {j['job_id']} "
                        f"free={gpu['free']}MB log={log_file}"
                    )

        if queue or running:
            time.sleep(args.poll_sec)

    log("=" * 80)
    log("[LAUNCH DONE]")
    log("=" * 80)


# =============================================================================
# Aggregate
# =============================================================================

def flatten_result(r):
    m = r.get("test_metrics", {})
    return {
        "job_id": r.get("job_id"),
        "group": r.get("group"),
        "method": r.get("method"),
        "kind": r.get("kind"),
        "seed": r.get("seed"),
        "model": r.get("model"),
        "loss": r.get("loss"),
        "balanced_sampler": r.get("balanced_sampler"),
        "calibration": r.get("calibration"),
        "abstention": r.get("abstention"),
        "threshold": r.get("threshold"),
        "abstain_margin": r.get("abstain_margin"),
        "abstain_rate": r.get("abstain_rate"),
        "accuracy": m.get("accuracy"),
        "balanced_accuracy": m.get("balanced_accuracy"),
        "macro_f1": m.get("macro_f1"),
        "unsafe_precision": m.get("unsafe_precision"),
        "unsafe_recall": m.get("unsafe_recall"),
        "unsafe_miss": m.get("unsafe_miss"),
        "false_alarm": m.get("false_alarm"),
        "auprc_unsafe": m.get("auprc_unsafe"),
        "tp": m.get("tp"),
        "tn": m.get("tn"),
        "fp": m.get("fp"),
        "fn": m.get("fn"),
        "n_test": r.get("n_test"),
        "weights": r.get("weights"),
    }


def mean_std(xs):
    xs = [float(x) for x in xs if x is not None and x != ""]
    if not xs:
        return "", ""
    mean = sum(xs) / len(xs)
    if len(xs) == 1:
        return mean, 0.0
    var = sum((x - mean) ** 2 for x in xs) / (len(xs) - 1)
    return mean, math.sqrt(var)


def aggregate(root):
    root = Path(root)
    exp = root / "EXPERIMENTS_BINARY_V3"
    res = root / "RESULTS_BINARY_V3"
    res.mkdir(parents=True, exist_ok=True)

    jobs_path = exp / "jobs.json"
    jobs = read_json(jobs_path, default=[])

    rows = []
    missing = []
    failed = []

    for j in jobs:
        job_dir = exp / "jobs" / j["job_id"]
        mpath = job_dir / "metrics.json"
        if mpath.exists():
            r = read_json(mpath)
            rows.append(flatten_result(r))
        elif (job_dir / "failed.json").exists():
            failed.append(j["job_id"])
        else:
            missing.append(j["job_id"])

    cols = [
        "job_id", "group", "method", "kind", "seed", "model", "loss",
        "balanced_sampler", "calibration", "abstention",
        "threshold", "abstain_margin", "abstain_rate",
        "accuracy", "balanced_accuracy", "macro_f1",
        "unsafe_precision", "unsafe_recall", "unsafe_miss",
        "false_alarm", "auprc_unsafe",
        "tp", "tn", "fp", "fn", "n_test", "weights",
    ]
    write_csv(res / "all_results.csv", rows, cols)

    # Summary by method.
    by_method = defaultdict(list)
    for r in rows:
        by_method[r["method"]].append(r)

    method_rows = []
    metrics = [
        "accuracy", "balanced_accuracy", "macro_f1", "unsafe_precision",
        "unsafe_recall", "unsafe_miss", "false_alarm", "auprc_unsafe",
        "abstain_rate",
    ]

    for method, rs in sorted(by_method.items()):
        out = {
            "method": method,
            "group": rs[0]["group"],
            "runs": len(rs),
        }
        for k in metrics:
            mu, sd = mean_std([r.get(k) for r in rs])
            out[f"{k}_mean"] = mu
            out[f"{k}_std"] = sd
        method_rows.append(out)

    method_cols = ["method", "group", "runs"]
    for k in metrics:
        method_cols += [f"{k}_mean", f"{k}_std"]

    write_csv(res / "method_summary.csv", method_rows, method_cols)

    # Best rows.
    def ranking_score(r):
        # Safety-oriented ranking, but avoids only trivial all-unsafe by penalizing false alarm.
        return (
            0.34 * float(r.get("balanced_accuracy") or 0)
            + 0.24 * float(r.get("macro_f1") or 0)
            + 0.22 * float(r.get("auprc_unsafe") or 0)
            + 0.20 * float(r.get("unsafe_recall") or 0)
            - 0.12 * float(r.get("false_alarm") or 0)
            - 0.06 * float(r.get("abstain_rate") or 0)
        )

    ranked = sorted(rows, key=ranking_score, reverse=True)
    write_json(res / "best_overall.json", ranked[0] if ranked else {})

    # Markdown.
    md = []
    md.append("# SafeEgoNav Binary V3 Results\n")
    md.append(f"- Created: `{now()}`")
    md.append(f"- Finished runs: `{len(rows)}/32`")
    md.append(f"- Missing: `{len(missing)}`")
    md.append(f"- Failed: `{len(failed)}`")
    md.append("")
    md.append("## Method summary")
    md.append("")
    md.append("| Method | Group | Runs | Bal. Acc ↑ | Macro-F1 ↑ | Unsafe Recall ↑ | Unsafe Miss ↓ | AUPRC ↑ | False Alarm ↓ | Abstain ↓ |")
    md.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")

    order = [
        "Majority non-critical",
        "Conservative unsafe",
        "Frozen ResNet18 + linear",
        "Frozen EfficientNet-B0 + linear",
        "MobileNetV3 binary fine-tune",
        "ResNet18 binary fine-tune",
        "SafeEgoNav-Balanced",
        "SafeEgoNav-Safety",
        "w/o focal loss",
        "w/o balanced sampler",
        "w/o safety calibration",
        "w/o abstention gate",
    ]

    map_rows = {r["method"]: r for r in method_rows}
    for method in order:
        if method not in map_rows:
            continue
        r = map_rows[method]

        def fmt(x):
            if x == "":
                return ""
            return f"{float(x):.4f}"

        md.append(
            f"| {method} | {r['group']} | {r['runs']} | "
            f"{fmt(r['balanced_accuracy_mean'])} ± {fmt(r['balanced_accuracy_std'])} | "
            f"{fmt(r['macro_f1_mean'])} ± {fmt(r['macro_f1_std'])} | "
            f"{fmt(r['unsafe_recall_mean'])} ± {fmt(r['unsafe_recall_std'])} | "
            f"{fmt(r['unsafe_miss_mean'])} ± {fmt(r['unsafe_miss_std'])} | "
            f"{fmt(r['auprc_unsafe_mean'])} ± {fmt(r['auprc_unsafe_std'])} | "
            f"{fmt(r['false_alarm_mean'])} ± {fmt(r['false_alarm_std'])} | "
            f"{fmt(r['abstain_rate_mean'])} ± {fmt(r['abstain_rate_std'])} |"
        )

    md.append("")
    md.append("## All runs")
    md.append("")
    md.append("| Job | Method | Seed | Bal. Acc | Macro-F1 | Unsafe Recall | Unsafe Miss | AUPRC | False Alarm | Abstain |")
    md.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")

    for r in sorted(rows, key=lambda x: x["job_id"]):
        def f(k):
            v = r.get(k)
            return "" if v is None or v == "" else f"{float(v):.4f}"
        seed = "" if r.get("seed") is None else r.get("seed")
        md.append(
            f"| {r['job_id']} | {r['method']} | {seed} | "
            f"{f('balanced_accuracy')} | {f('macro_f1')} | "
            f"{f('unsafe_recall')} | {f('unsafe_miss')} | "
            f"{f('auprc_unsafe')} | {f('false_alarm')} | {f('abstain_rate')} |"
        )

    if missing:
        md.append("")
        md.append("## Missing jobs")
        for j in missing:
            md.append(f"- `{j}`")

    if failed:
        md.append("")
        md.append("## Failed jobs")
        for j in failed:
            md.append(f"- `{j}`")

    (res / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    log("=" * 80)
    log("[AGGREGATE DONE]")
    log(f"all_results: {res / 'all_results.csv'}")
    log(f"method_summary: {res / 'method_summary.csv'}")
    log(f"summary: {res / 'summary.md'}")
    log("=" * 80)
    log((res / "summary.md").read_text(encoding="utf-8"))


# =============================================================================
# Status/reset
# =============================================================================

def status(root):
    root = Path(root)
    exp = root / "EXPERIMENTS_BINARY_V3"
    jobs = read_json(exp / "jobs.json", default=build_jobs())

    done = []
    failed = []
    missing = []

    for j in jobs:
        d = exp / "jobs" / j["job_id"]
        if (d / "done.json").exists():
            done.append(j["job_id"])
        elif (d / "failed.json").exists():
            failed.append(j["job_id"])
        else:
            missing.append(j["job_id"])

    log("=" * 80)
    log("[STATUS V3]")
    log(f"done={len(done)} failed={len(failed)} missing={len(missing)} total={len(jobs)}")
    log("=" * 80)

    if failed:
        log("\nFAILED:")
        for x in failed:
            log(f"  {x}")

    if missing:
        log("\nMISSING:")
        for x in missing:
            log(f"  {x}")


def reset_failed(root):
    root = Path(root)
    exp = root / "EXPERIMENTS_BINARY_V3"
    n = 0
    for p in exp.rglob("failed.json"):
        p.unlink()
        n += 1
    log(f"[RESET FAILED] removed {n} failed.json files")


# =============================================================================
# CLI
# =============================================================================

def build_parser():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_common(p):
        p.add_argument("--root", default=str(ROOT_DEFAULT))

    p = sub.add_parser("prepare")
    add_common(p)

    p = sub.add_parser("make-jobs")
    add_common(p)

    p = sub.add_parser("run-job")
    add_common(p)
    p.add_argument("--job-id", required=True)
    p.add_argument("--gpu", default="0")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--force", action="store_true")

    p = sub.add_parser("launch")
    add_common(p)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--max-per-gpu", type=int, default=1)
    p.add_argument("--min-free-mb", type=int, default=6000)
    p.add_argument("--poll-sec", type=int, default=15)
    p.add_argument("--force", action="store_true")

    p = sub.add_parser("aggregate")
    add_common(p)

    p = sub.add_parser("status")
    add_common(p)

    p = sub.add_parser("reset-failed")
    add_common(p)

    p = sub.add_parser("all")
    add_common(p)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--max-per-gpu", type=int, default=1)
    p.add_argument("--min-free-mb", type=int, default=6000)
    p.add_argument("--poll-sec", type=int, default=15)
    p.add_argument("--force", action="store_true")

    return ap


def main():
    ap = build_parser()
    args = ap.parse_args()
    root = Path(args.root)

    if args.cmd == "prepare":
        prepare_binary_manifest(root)
    elif args.cmd == "make-jobs":
        make_jobs(root)
    elif args.cmd == "run-job":
        run_job(root, args.job_id, args)
    elif args.cmd == "launch":
        launch(root, args)
    elif args.cmd == "aggregate":
        aggregate(root)
    elif args.cmd == "status":
        status(root)
    elif args.cmd == "reset-failed":
        reset_failed(root)
    elif args.cmd == "all":
        prepare_binary_manifest(root)
        make_jobs(root)
        launch(root, args)
        aggregate(root)
        status(root)
    else:
        raise ValueError(args.cmd)


if __name__ == "__main__":
    main()
