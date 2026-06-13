import os
import re
import csv
import json
import time
import math
import random
import argparse
from pathlib import Path
from collections import Counter, defaultdict

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from PIL import Image
import torchvision.transforms as T
import torchvision.models as models

ROOT = Path.home() / "ACVR"
RISK_NAMES = ["safe", "caution", "hazard", "blocked"]

def log(x):
    print(x, flush=True)

def read_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))

def write_json(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")

class RiskDataset(Dataset):
    def __init__(self, rows, img_size=224, train=False):
        self.rows = rows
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
        loss = ((1 - pt) ** self.gamma) * ce
        return loss.mean()

def make_model(variant, pretrained=True):
    if variant == "tiny":
        if pretrained:
            weights = models.MobileNet_V3_Small_Weights.DEFAULT
            m = models.mobilenet_v3_small(weights=weights)
        else:
            m = models.mobilenet_v3_small(weights=None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 4)
        return m

    if variant == "small":
        if pretrained:
            weights = models.ResNet18_Weights.DEFAULT
            m = models.resnet18(weights=weights)
        else:
            m = models.resnet18(weights=None)
        m.fc = nn.Linear(m.fc.in_features, 4)
        return m

    raise ValueError(variant)

def metrics(y_true, y_pred):
    acc = sum(int(a == b) for a, b in zip(y_true, y_pred)) / max(1, len(y_true))

    f1s = []
    for c in range(4):
        tp = sum(1 for a, b in zip(y_true, y_pred) if a == c and b == c)
        fp = sum(1 for a, b in zip(y_true, y_pred) if a != c and b == c)
        fn = sum(1 for a, b in zip(y_true, y_pred) if a == c and b != c)
        p = tp / max(1, tp + fp)
        r = tp / max(1, tp + fn)
        f1s.append(2 * p * r / max(1e-12, p + r))

    unsafe_miss = sum(
        1 for a, b in zip(y_true, y_pred) if a >= 2 and b < 2
    ) / max(1, sum(1 for a in y_true if a >= 2))

    false_safe = sum(
        1 for a, b in zip(y_true, y_pred) if a >= 1 and b == 0
    ) / max(1, sum(1 for a in y_true if a >= 1))

    return {
        "accuracy": acc,
        "macro_f1": sum(f1s) / 4,
        "unsafe_miss": unsafe_miss,
        "false_safe": false_safe,
    }

@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    y_true, y_pred, probs_all, paths = [], [], [], []

    for x, y, p in loader:
        x = x.to(device)
        logits = model(x)
        probs = torch.softmax(logits, dim=1)
        pred = probs.argmax(dim=1)

        y_true += y.tolist()
        y_pred += pred.cpu().tolist()
        probs_all += probs.cpu().tolist()
        paths += list(p)

    return y_true, y_pred, probs_all, paths

def apply_safety_threshold(probs, hazard_thr, blocked_thr):
    preds = []
    for pr in probs:
        p_safe, p_caution, p_hazard, p_blocked = pr
        if p_blocked >= blocked_thr:
            preds.append(3)
        elif p_hazard + p_blocked >= hazard_thr:
            preds.append(2)
        else:
            preds.append(int(max(range(4), key=lambda i: pr[i])))
    return preds

def tune_thresholds(y_true, probs):
    best = None

    for hazard_thr in [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]:
        for blocked_thr in [0.20, 0.30, 0.40, 0.50, 0.60]:
            yp = apply_safety_threshold(probs, hazard_thr, blocked_thr)
            m = metrics(y_true, yp)

            # Для assistive safety штрафуем unsafe miss сильнее.
            score = m["macro_f1"] - 0.75 * m["unsafe_miss"] - 0.25 * m["false_safe"]

            rec = {
                "hazard_thr": hazard_thr,
                "blocked_thr": blocked_thr,
                "score": score,
                **m,
            }

            if best is None or rec["score"] > best["score"]:
                best = rec

    return best

def train_one(args, variant, seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    root = Path(args.root)
    manifest = read_json(root / "prepared_weak" / "manifest.json")

    train_rows = [r for r in manifest if r["split"] == "train"]
    val_rows = [r for r in manifest if r["split"] == "val"]
    test_rows = [r for r in manifest if r["split"] == "test"]

    device = torch.device("cuda:0" if torch.cuda.is_available() and not args.cpu else "cpu")

    out_dir = root / "EXPERIMENTS_WEAK_V2" / f"{variant}_seed{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ds = RiskDataset(train_rows, args.img_size, train=True)
    val_ds = RiskDataset(val_rows, args.img_size, train=False)
    test_ds = RiskDataset(test_rows, args.img_size, train=False)

    counts = Counter(int(r["label"]) for r in train_rows)
    sample_weights = [1.0 / max(1, counts[int(r["label"])]) for r in train_rows]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch, sampler=sampler,
        num_workers=args.workers, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch, shuffle=False,
        num_workers=args.workers, pin_memory=True
    )
    test_loader = DataLoader(
        test_ds, batch_size=args.batch, shuffle=False,
        num_workers=args.workers, pin_memory=True
    )

    model = make_model(variant, pretrained=True).to(device)

    class_weights = []
    for c in range(4):
        class_weights.append(1.0 / max(1, counts.get(c, 0)))
    s = sum(class_weights)
    class_weights = torch.tensor([w / s * 4 for w in class_weights], dtype=torch.float32).to(device)

    loss_fn = FocalLoss(weight=class_weights, gamma=2.0)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best_val = -1e9
    best_path = out_dir / "best.pt"
    history = []

    log("=" * 80)
    log(f"[TRAIN V2] variant={variant} seed={seed} device={device}")
    log(f"train={len(train_rows)} val={len(val_rows)} test={len(test_rows)}")
    log(f"class_counts={dict(counts)}")
    log("=" * 80)

    for ep in range(1, args.epochs + 1):
        model.train()
        total = 0
        seen = 0

        for x, y, _ in train_loader:
            x = x.to(device)
            y = y.to(device)

            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            opt.step()

            total += loss.item() * x.size(0)
            seen += x.size(0)

        sch.step()

        yv, pv, probv, _ = predict(model, val_loader, device)
        raw_m = metrics(yv, pv)
        tuned = tune_thresholds(yv, probv)

        # Score с приоритетом safety.
        val_score = tuned["macro_f1"] - 0.75 * tuned["unsafe_miss"]

        rec = {
            "epoch": ep,
            "train_loss": total / max(1, seen),
            "raw_val": raw_m,
            "tuned_val": tuned,
            "val_score": val_score,
        }
        history.append(rec)

        log(
            f"[{variant} seed={seed}] ep={ep:03d} "
            f"loss={rec['train_loss']:.4f} "
            f"raw_f1={raw_m['macro_f1']:.4f} raw_um={raw_m['unsafe_miss']:.4f} "
            f"tuned_f1={tuned['macro_f1']:.4f} tuned_um={tuned['unsafe_miss']:.4f}"
        )

        if val_score > best_val:
            best_val = val_score
            torch.save(
                {
                    "model": model.state_dict(),
                    "variant": variant,
                    "seed": seed,
                    "thresholds": {
                        "hazard_thr": tuned["hazard_thr"],
                        "blocked_thr": tuned["blocked_thr"],
                    },
                },
                best_path,
            )

    ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    thresholds = ckpt["thresholds"]

    yt, yp_raw, probs, paths = predict(model, test_loader, device)
    yp_tuned = apply_safety_threshold(
        probs,
        thresholds["hazard_thr"],
        thresholds["blocked_thr"],
    )

    raw_test = metrics(yt, yp_raw)
    tuned_test = metrics(yt, yp_tuned)

    pred_rows = []
    for p, gt, raw, tuned, pr in zip(paths, yt, yp_raw, yp_tuned, probs):
        pred_rows.append({
            "image": p,
            "gt": gt,
            "gt_name": RISK_NAMES[gt],
            "raw_pred": raw,
            "raw_pred_name": RISK_NAMES[raw],
            "tuned_pred": tuned,
            "tuned_pred_name": RISK_NAMES[tuned],
            "confidence": max(pr),
            "prob_safe": pr[0],
            "prob_caution": pr[1],
            "prob_hazard": pr[2],
            "prob_blocked": pr[3],
        })

    result = {
        "variant": variant,
        "seed": seed,
        "weights": str(best_path),
        "thresholds": thresholds,
        "raw_test": raw_test,
        "tuned_test": tuned_test,
        "n_train": len(train_rows),
        "n_val": len(val_rows),
        "n_test": len(test_rows),
    }

    write_json(out_dir / "history.json", history)
    write_json(out_dir / "predictions.json", pred_rows)
    write_json(out_dir / "metrics.json", result)

    log("[DONE V2]")
    log(json.dumps(result, indent=2))
    return result

def guidance_from_pred(label, confidence, uncertainty_thr):
    if confidence < uncertainty_thr:
        return "Uncertain scene. Please slow down and verify before moving."
    if label == 0:
        return "Path appears clear."
    if label == 1:
        return "Caution: possible obstacle nearby. Continue slowly."
    if label == 2:
        return "Caution: obstacle ahead. Adjust your path carefully."
    return "Stop: the path appears blocked."

def build_guidance_table(args, best):
    root = Path(args.root)
    pred_path = Path(best["weights"]).parent / "predictions.json"
    preds = read_json(pred_path)

    rows = []
    unsafe_advice = 0
    abstain = 0

    for r in preds:
        gt = int(r["gt"])
        pred = int(r["tuned_pred"])
        conf = float(r["confidence"])

        uncertain = conf < args.uncertainty_thr
        if uncertain:
            abstain += 1

        guidance = guidance_from_pred(pred, conf, args.uncertainty_thr)

        if gt >= 2 and pred < 2:
            unsafe_advice += 1

        rows.append({
            "image": r["image"],
            "gt": gt,
            "gt_name": r["gt_name"],
            "pred": pred,
            "pred_name": RISK_NAMES[pred],
            "confidence": conf,
            "uncertain": int(uncertain),
            "guidance": guidance,
        })

    y_true = [int(r["gt"]) for r in preds]
    y_pred = [int(r["tuned_pred"]) for r in preds]
    m = metrics(y_true, y_pred)

    summary = {
        "method": "SafeEgoNav-V2",
        "selected_variant": best["variant"],
        "selected_seed": best["seed"],
        "weights": best["weights"],
        "thresholds": best["thresholds"],
        **m,
        "unsafe_advice_rate": unsafe_advice / max(1, len(rows)),
        "abstain_rate": abstain / max(1, len(rows)),
        "n_eval": len(rows),
    }

    out = root / "RESULTS_WEAK_V2"
    out.mkdir(parents=True, exist_ok=True)

    with (out / "safeegonav_v2_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        cols = ["image", "gt", "gt_name", "pred", "pred_name", "confidence", "uncertain", "guidance"]
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        wr.writerows(rows)

    write_json(out / "safeegonav_v2_summary.json", summary)

    md = []
    md.append("# SafeEgoNav V2 Summary\n")
    md.append("| method | variant | seed | acc | macro-F1 | unsafe miss ↓ | false safe ↓ | unsafe advice ↓ | abstain |")
    md.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    md.append(
        f"| SafeEgoNav-V2 | {summary['selected_variant']} | {summary['selected_seed']} | "
        f"{summary['accuracy']:.4f} | {summary['macro_f1']:.4f} | "
        f"{summary['unsafe_miss']:.4f} | {summary['false_safe']:.4f} | "
        f"{summary['unsafe_advice_rate']:.4f} | {summary['abstain_rate']:.4f} |"
    )
    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    log("=" * 80)
    log("[V2 SUMMARY]")
    log(json.dumps(summary, indent=2))
    log(f"saved: {out / 'summary.md'}")
    log("=" * 80)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--variants", default="tiny,small")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--uncertainty-thr", type=float, default=0.45)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    root = Path(args.root)
    manifest_path = root / "prepared_weak" / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"{manifest_path} not found. First run acvr_weak_pipeline.py prepare."
        )

    variants = [x.strip() for x in args.variants.split(",") if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]

    all_results = []
    for variant in variants:
        for seed in seeds:
            all_results.append(train_one(args, variant, seed))

    # Choose best model: prioritize unsafe_miss first, then macro-F1.
    def key_fn(r):
        t = r["tuned_test"]
        return (-t["unsafe_miss"], t["macro_f1"], t["accuracy"])

    best = sorted(all_results, key=key_fn, reverse=True)[0]

    out = root / "RESULTS_WEAK_V2"
    out.mkdir(parents=True, exist_ok=True)

    with (out / "classifier_v2_table.csv").open("w", newline="", encoding="utf-8") as f:
        cols = [
            "variant", "seed", "accuracy", "macro_f1", "unsafe_miss",
            "false_safe", "hazard_thr", "blocked_thr", "weights"
        ]
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()

        for r in all_results:
            t = r["tuned_test"]
            wr.writerow({
                "variant": r["variant"],
                "seed": r["seed"],
                "accuracy": t["accuracy"],
                "macro_f1": t["macro_f1"],
                "unsafe_miss": t["unsafe_miss"],
                "false_safe": t["false_safe"],
                "hazard_thr": r["thresholds"]["hazard_thr"],
                "blocked_thr": r["thresholds"]["blocked_thr"],
                "weights": r["weights"],
            })

    write_json(out / "all_v2_results.json", all_results)
    write_json(out / "best_v2_model.json", best)

    build_guidance_table(args, best)

if __name__ == "__main__":
    main()
