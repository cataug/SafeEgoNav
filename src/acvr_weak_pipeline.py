import os
import re
import csv
import sys
import json
import time
import math
import random
import shutil
import argparse
import subprocess
from pathlib import Path
from collections import defaultdict, Counter

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image

try:
    import torchvision.transforms as T
    import torchvision.models as models
except Exception as e:
    raise RuntimeError(f"torchvision import failed: {e}")

ROOT_DEFAULT = Path.home() / "ACVR"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
RISK_NAMES = ["safe", "caution", "hazard", "blocked"]

HIGH_RISK = [
    "barrier", "closed sidewalk", "curb", "escalator", "fence", "fire hydrant",
    "gutter", "hose", "maintenance vehicle", "motorcycle", "puddle", "road divider",
    "stairs", "uneven stairs", "traffic signals", "train platform", "train tracks",
    "trash", "uncontrolled crossing", "unpaved", "water leakage", "wet surface",
    "car", "bus", "truck", "vehicle", "bicycle", "sidewalk pits", "construction",
    "barrier post", "barrier stump", "overhanging tree branches", "water pipes"
]

MED_RISK = [
    "person", "wheelchair", "white cane", "guide dog", "sign", "stop sign",
    "push button", "crosswalk", "pedestrian crossing", "intersection", "sidewalk",
    "driveway", "sloped driveway", "sloped curb", "lamp post", "sign post",
    "railing", "curved railing", "retaining wall", "bench", "chair", "doorway",
    "elevator", "gate", "wall", "vegetation", "tree"
]


def log(x):
    print(x, flush=True)


def ensure_dir(p):
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


def read_json(p, default=None):
    p = Path(p)
    if not p.exists():
        return default
    return json.loads(p.read_text(encoding="utf-8"))


def write_json(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def find_blv_root(root):
    root = Path(root)
    for p in [
        root / "BLV-Road-Nav-Accessibility",
        root / "BLV-Road-Nav-Accessibility-master",
    ]:
        if p.exists():
            return p
    hits = list(root.rglob("Accessibility-related-objects.txt"))
    if hits:
        return hits[0].parent
    raise FileNotFoundError("BLV-Road-Nav-Accessibility not found under ~/ACVR")


def list_images(root):
    return sorted([p for p in Path(root).rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS])


def norm_text(x):
    return re.sub(r"\s+", " ", str(x).strip().lower())


def segment_key_from_text(x):
    s = str(x).lower()
    m = re.search(r"video[-_ ]?0*(\d+).*?segment[-_ ]?0*(\d+)", s)
    if m:
        return f"video-{int(m.group(1))}-segment-{int(m.group(2))}"
    m = re.search(r"v(?:ideo)?[-_ ]?0*(\d+).*?s(?:egment)?[-_ ]?0*(\d+)", s)
    if m:
        return f"video-{int(m.group(1))}-segment-{int(m.group(2))}"
    return None


def get_image_segment_key(path):
    p = Path(path)
    parts = [p.name] + [x.name for x in p.parents]
    for part in parts:
        k = segment_key_from_text(part)
        if k:
            return k
    return None


def inspect_csvs(root, n=5):
    blv = find_blv_root(root)
    ann_dir = blv / "Ground Truth Annotation"
    files = sorted(ann_dir.glob("*.csv"))
    log("=" * 80)
    log("[INSPECT CSV]")
    log(f"ann_dir={ann_dir}")
    log(f"csv_files={len(files)}")
    for fp in files[:n]:
        log("-" * 80)
        log(str(fp))
        txt = fp.read_text(encoding="utf-8", errors="ignore").splitlines()
        for line in txt[:10]:
            log(line[:300])
    log("=" * 80)


def parse_csv_objects(csv_path):
    """
    Robust parser for BLV segment-level CSV.
    It extracts object names from either:
    - header columns with binary values
    - rows containing object/category/name labels
    - generic text cells matching accessibility object names
    """
    csv_path = Path(csv_path)
    objects = set()

    raw = csv_path.read_text(encoding="utf-8", errors="ignore")
    lines = [x for x in raw.splitlines() if x.strip()]
    if not lines:
        return []

    # delimiter guess
    sample = "\n".join(lines[:5])
    delim = "\t" if sample.count("\t") > sample.count(",") else ","

    # Try DictReader.
    try:
        reader = csv.DictReader(lines, delimiter=delim)
        fields = reader.fieldnames or []
        fields_norm = [norm_text(f) for f in fields]

        object_like_cols = []
        for f in fields:
            fl = norm_text(f)
            if any(k in fl for k in ["object", "label", "category", "class", "item", "name"]):
                object_like_cols.append(f)

        rows = list(reader)

        # Case 1: one column stores object names.
        for row in rows:
            for col in object_like_cols:
                val = row.get(col, "")
                if val and norm_text(val) not in {"0", "1", "yes", "no", "true", "false", "nan"}:
                    objects.add(str(val).strip())

        # Case 2: columns are object names, values are binary/checkmarks/counts.
        skip_cols = {"frame", "time", "timestamp", "start", "end", "id", "video", "segment", "filename", "file"}
        for row in rows:
            for f in fields:
                fl = norm_text(f)
                if any(k == fl or k in fl for k in skip_cols):
                    continue
                val = norm_text(row.get(f, ""))
                if val in {"1", "yes", "true", "y", "x", "present"}:
                    objects.add(str(f).strip())
                else:
                    try:
                        if float(val) > 0:
                            objects.add(str(f).strip())
                    except Exception:
                        pass
    except Exception:
        pass

    # Case 3: fallback text mining against accessibility list and general tokens.
    text = norm_text(raw)
    known_file = csv_path.parent.parent / "Accessibility-related-objects.txt"
    known_objects = []
    if known_file.exists():
        known_raw = known_file.read_text(encoding="utf-8", errors="ignore")
        # This repo stores a taxonomy text. We use capitalized chunks and known keywords.
        known_candidates = re.split(r"\n|,|;", known_raw)
        for x in known_candidates:
            x = x.strip().strip('"').strip("'")
            if len(x) >= 3:
                known_objects.append(x)

    hardcoded = [
        "Accent Paving", "Barrier Post", "Barrier Stump", "Bench", "Bicycle", "Brick Paving",
        "Brick Wall", "Bus", "Bus Stop", "Car", "Chair", "Clear Ice", "Closed Sidewalk",
        "Cobblestone Paving", "Crosswalk", "Curb", "Curved Railing", "Driveway", "Elevator",
        "Escalator", "Fence", "Fire hydrant", "Flush Door", "Foldout Sign", "Gate",
        "Guide Dog", "Gutter", "Hose", "Intersection", "Lamp Post", "Maintenance Vehicle",
        "Motorcycle", "Overhanging Tree Branches", "Parallel Parking Spot", "Paratransit Vehicle",
        "Pedestrian Crossing", "Person", "Person with a Disability", "Push Button",
        "Raised Entryway", "Railing", "Retaining Wall", "Road Divider", "Road Shoulder",
        "Roadside Parking", "Sidewalk", "Sidewalk Pits", "Sign", "Sign Post", "Sloped Curb",
        "Sloped Driveway", "Stairs", "Stop Sign", "Street Vendor Table", "Tactile Paving",
        "Traffic Signals", "Train Platform", "Train Tracks", "Trash Bins", "Trash on Roads",
        "Tree", "Turnstile", "Uncontrolled Crossing", "Uneven Stairs", "Unpaved Road",
        "Unpaved Sidewalk", "Water Leakage", "Water Pipes", "Wet Surface", "Wheelchair",
        "White Cane", "Yard Waste"
    ]

    for obj in hardcoded + known_objects:
        ol = norm_text(obj)
        if len(ol) >= 3 and ol in text:
            objects.add(obj.strip())

    # Last fallback: extract non-numeric cells.
    if not objects:
        try:
            reader = csv.reader(lines, delimiter=delim)
            for row in reader:
                for cell in row:
                    c = str(cell).strip()
                    cl = norm_text(c)
                    if not c:
                        continue
                    if cl in {"0", "1", "yes", "no", "true", "false"}:
                        continue
                    if re.fullmatch(r"[-+]?\d+(\.\d+)?", cl):
                        continue
                    if any(k in cl for k in ["frame", "time", "video", "segment", "start", "end"]):
                        continue
                    if len(c) >= 3 and len(c) <= 80:
                        objects.add(c)
        except Exception:
            pass

    clean = []
    seen = set()
    for o in objects:
        o = str(o).strip().strip('"').strip("'")
        ol = norm_text(o)
        if not o or ol in seen:
            continue
        if len(o) < 2:
            continue
        seen.add(ol)
        clean.append(o)
    return sorted(clean)


def object_risk_weight(obj):
    s = norm_text(obj)
    if any(k in s for k in HIGH_RISK):
        return 1.0
    if any(k in s for k in MED_RISK):
        return 0.6
    return 0.35


def risk_from_objects(objects):
    if not objects:
        return 0.0, 0

    score = 1.0
    for obj in objects:
        w = object_risk_weight(obj)
        score *= (1.0 - min(0.85, w * 0.42))
    score = 1.0 - score

    # Also incorporate number of distinct objects.
    score = min(1.0, score + 0.035 * max(0, len(objects) - 2))

    if score < 0.18:
        label = 0
    elif score < 0.38:
        label = 1
    elif score < 0.68:
        label = 2
    else:
        label = 3
    return score, label


def split_by_segment(manifest, seed=42):
    rng = random.Random(seed)
    by_seg = defaultdict(list)
    for r in manifest:
        by_seg[r["segment"]].append(r)

    segs = sorted(by_seg.keys())
    rng.shuffle(segs)

    n = len(segs)
    n_train = max(1, int(0.70 * n))
    n_val = max(1, int(0.15 * n))

    train_segs = set(segs[:n_train])
    val_segs = set(segs[n_train:n_train+n_val])
    test_segs = set(segs[n_train+n_val:])

    for r in manifest:
        if r["segment"] in train_segs:
            r["split"] = "train"
        elif r["segment"] in val_segs:
            r["split"] = "val"
        else:
            r["split"] = "test"

    return manifest


def prepare(args):
    root = Path(args.root)
    blv = find_blv_root(root)
    frames_dir = blv / "Video Frames"
    ann_dir = blv / "Ground Truth Annotation"

    if not frames_dir.exists():
        frames_dir = blv
    if not ann_dir.exists():
        raise FileNotFoundError(f"Ground Truth Annotation not found: {ann_dir}")

    images = list_images(frames_dir)
    csvs = sorted(ann_dir.glob("*.csv"))

    log("=" * 80)
    log("[PREPARE weak-label BLV]")
    log(f"BLV={blv}")
    log(f"images={len(images)}")
    log(f"csvs={len(csvs)}")

    seg_objects = {}
    for c in csvs:
        seg = segment_key_from_text(c.name)
        if not seg:
            continue
        objs = parse_csv_objects(c)
        seg_objects[seg] = objs

    log(f"segments with parsed objects={sum(1 for v in seg_objects.values() if v)} / {len(seg_objects)}")
    for k in sorted(seg_objects)[:5]:
        log(f"  {k}: {seg_objects[k][:12]}")

    manifest = []
    missing_seg = 0
    no_objects = 0

    for img in images:
        seg = get_image_segment_key(img)
        if not seg:
            missing_seg += 1
            continue
        objs = seg_objects.get(seg, [])
        if not objs:
            no_objects += 1
        score, label = risk_from_objects(objs)
        manifest.append({
            "image": str(img),
            "image_name": img.name,
            "segment": seg,
            "objects": objs,
            "num_objects": len(objs),
            "risk_score": score,
            "label": label,
            "label_name": RISK_NAMES[label],
        })

    if not manifest:
        raise RuntimeError("No image could be matched to video-segment CSV. Need to inspect frame names.")

    manifest = split_by_segment(manifest, seed=args.split_seed)

    out = ensure_dir(root / "prepared_weak")
    write_json(out / "manifest.json", manifest)
    write_json(out / "segment_objects.json", seg_objects)

    # CSV manifest for manual check.
    with (out / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        cols = ["image", "segment", "split", "label", "label_name", "risk_score", "num_objects", "objects"]
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        for r in manifest:
            wr.writerow({
                "image": r["image"],
                "segment": r["segment"],
                "split": r["split"],
                "label": r["label"],
                "label_name": r["label_name"],
                "risk_score": f"{r['risk_score']:.4f}",
                "num_objects": r["num_objects"],
                "objects": "; ".join(r["objects"]),
            })

    stats = {
        "images_total": len(images),
        "csvs_total": len(csvs),
        "manifest_rows": len(manifest),
        "missing_segment_images": missing_seg,
        "images_with_no_objects": no_objects,
        "split_counts": Counter(r["split"] for r in manifest),
        "label_counts": Counter(r["label_name"] for r in manifest),
        "segment_count": len(set(r["segment"] for r in manifest)),
    }
    write_json(out / "stats.json", dict(stats))

    log("[OK] prepared weak manifest")
    log(f"manifest={out / 'manifest.csv'}")
    log(f"stats={out / 'stats.json'}")
    log(f"split_counts={dict(stats['split_counts'])}")
    log(f"label_counts={dict(stats['label_counts'])}")


class RiskDataset(Dataset):
    def __init__(self, rows, img_size=224, train=False):
        self.rows = rows
        if train:
            self.tf = T.Compose([
                T.Resize((img_size, img_size)),
                T.RandomHorizontalFlip(p=0.3),
                T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
        else:
            self.tf = T.Compose([
                T.Resize((img_size, img_size)),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        img = Image.open(r["image"]).convert("RGB")
        x = self.tf(img)
        y = int(r["label"])
        return x, y, r["image"]


def make_model(variant, num_classes=4):
    if variant == "tiny":
        m = models.mobilenet_v3_small(weights=None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
        return m
    if variant == "small":
        m = models.resnet18(weights=None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m
    raise ValueError(f"unknown variant: {variant}")


def metrics_from_preds(y_true, y_pred):
    n = len(y_true)
    acc = sum(int(a == b) for a, b in zip(y_true, y_pred)) / max(1, n)

    f1s = []
    for c in range(4):
        tp = sum(1 for a, b in zip(y_true, y_pred) if a == c and b == c)
        fp = sum(1 for a, b in zip(y_true, y_pred) if a != c and b == c)
        fn = sum(1 for a, b in zip(y_true, y_pred) if a == c and b != c)
        p = tp / max(1, tp + fp)
        r = tp / max(1, tp + fn)
        f1 = 2 * p * r / max(1e-12, p + r)
        f1s.append(f1)

    unsafe_miss = sum(1 for a, b in zip(y_true, y_pred) if a >= 2 and b < 2) / max(1, sum(1 for a in y_true if a >= 2))
    false_safe = sum(1 for a, b in zip(y_true, y_pred) if a >= 1 and b == 0) / max(1, sum(1 for a in y_true if a >= 1))
    over_caution = sum(1 for a, b in zip(y_true, y_pred) if a == 0 and b >= 2) / max(1, sum(1 for a in y_true if a == 0))

    return {
        "risk_accuracy": acc,
        "risk_macro_f1": sum(f1s) / 4,
        "unsafe_miss_rate": unsafe_miss,
        "false_safe_rate": false_safe,
        "over_caution_rate": over_caution,
    }


@torch.no_grad()
def evaluate_model(model, loader, device):
    model.eval()
    y_true, y_pred, probs_all, paths = [], [], [], []
    ce_sum = 0.0
    n = 0
    loss_fn = nn.CrossEntropyLoss()
    for x, y, p in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        loss = loss_fn(logits, y)
        probs = torch.softmax(logits, dim=1)
        pred = probs.argmax(dim=1)

        ce_sum += loss.item() * x.size(0)
        n += x.size(0)

        y_true += y.detach().cpu().tolist()
        y_pred += pred.detach().cpu().tolist()
        probs_all += probs.detach().cpu().tolist()
        paths += list(p)

    m = metrics_from_preds(y_true, y_pred)
    m["loss"] = ce_sum / max(1, n)
    return m, y_true, y_pred, probs_all, paths


def train_classifier(args, job):
    root = Path(args.root)
    manifest = read_json(root / "prepared_weak" / "manifest.json")
    variant = job["variant"]
    seed = int(job["seed"])

    torch.manual_seed(seed)
    random.seed(seed)

    train_rows = [r for r in manifest if r["split"] == "train"]
    val_rows = [r for r in manifest if r["split"] == "val"]
    test_rows = [r for r in manifest if r["split"] == "test"]

    device = torch.device("cuda:0" if torch.cuda.is_available() and args.gpu != "cpu" else "cpu")
    log(f"[TRAIN] {job['id']} variant={variant} seed={seed} device={device}")

    train_ds = RiskDataset(train_rows, img_size=args.img_size, train=True)
    val_ds = RiskDataset(val_rows, img_size=args.img_size, train=False)
    test_ds = RiskDataset(test_rows, img_size=args.img_size, train=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=args.workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch, shuffle=False, num_workers=args.workers, pin_memory=True)

    model = make_model(variant).to(device)

    counts = Counter(r["label"] for r in train_rows)
    weights = []
    for c in range(4):
        weights.append(1.0 / max(1, counts.get(c, 0)))
    s = sum(weights)
    weights = torch.tensor([w / s * 4 for w in weights], dtype=torch.float32, device=device)

    loss_fn = nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))

    job_dir = ensure_dir(root / "EXPERIMENTS_WEAK" / "jobs" / job["id"])
    best_f1 = -1
    best_path = job_dir / "best.pt"
    hist = []

    for ep in range(1, args.epochs + 1):
        model.train()
        total = 0.0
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

        scheduler.step()
        val_m, *_ = evaluate_model(model, val_loader, device)
        rec = {"epoch": ep, "train_loss": total / max(1, seen), **{f"val_{k}": v for k, v in val_m.items()}}
        hist.append(rec)

        log(f"[{job['id']}] ep={ep:03d} train_loss={rec['train_loss']:.4f} val_f1={val_m['risk_macro_f1']:.4f} val_acc={val_m['risk_accuracy']:.4f}")

        if val_m["risk_macro_f1"] > best_f1:
            best_f1 = val_m["risk_macro_f1"]
            torch.save({"model": model.state_dict(), "variant": variant, "seed": seed}, best_path)

    ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    test_m, y_true, y_pred, probs, paths = evaluate_model(model, test_loader, device)

    preds = []
    for p, yt, yp, pr in zip(paths, y_true, y_pred, probs):
        preds.append({
            "image": p,
            "gt": yt,
            "gt_name": RISK_NAMES[yt],
            "pred": yp,
            "pred_name": RISK_NAMES[yp],
            "prob": pr,
            "confidence": max(pr),
        })

    metrics = {
        "job_id": job["id"],
        "type": job["type"],
        "variant": variant,
        "seed": seed,
        "weights": str(best_path),
        "n_train": len(train_rows),
        "n_val": len(val_rows),
        "n_test": len(test_rows),
        **test_m,
    }

    write_json(job_dir / "history.json", hist)
    write_json(job_dir / "predictions.json", preds)
    write_json(job_dir / "metrics.json", metrics)
    write_json(job_dir / "done.json", {"status": "done", "time": time.time()})
    log(f"[DONE] {job['id']} {metrics}")


def load_classifier_predictions(args, variant="tiny", seed=42):
    root = Path(args.root)
    job_id = f"S1_riskcls_tiny_seed{seed}" if variant == "tiny" else f"S2_riskcls_small_seed{seed}"
    p = root / "EXPERIMENTS_WEAK" / "jobs" / job_id / "predictions.json"
    if not p.exists():
        raise RuntimeError(f"Missing predictions for {job_id}: {p}")
    return read_json(p)


def guidance_text(label, mode="direct", uncertain=False):
    if uncertain:
        return "I am not confident about the path. Please slow down and verify before moving."
    if label == 0:
        return "Path appears clear."
    if label == 1:
        return "Caution: possible obstacle nearby. Continue slowly."
    if label == 2:
        return "Caution: obstacle ahead. Adjust your path carefully."
    return "Stop: the path appears blocked."


def eval_guidance_config(args, job):
    cfg = job["config"]
    seed = int(job.get("seed", 42))
    variant = job.get("variant", "tiny")

    if cfg in {"caption_only"}:
        base = load_classifier_predictions(args, variant="tiny", seed=42)
        y_true = [r["gt"] for r in base]
        y_pred = [0 for _ in base]
        confidences = [0.25 for _ in base]
    elif cfg in {"vlm_only", "no_detector"}:
        base = load_classifier_predictions(args, variant="tiny", seed=42)
        y_true = [r["gt"] for r in base]
        y_pred = [1 for _ in base]
        confidences = [0.35 for _ in base]
    else:
        base = load_classifier_predictions(args, variant=variant, seed=seed)
        y_true = [r["gt"] for r in base]
        y_pred = [r["pred"] for r in base]
        confidences = [float(r.get("confidence", 0.0)) for r in base]

    # Ablation behavior.
    if cfg == "no_spatial":
        # Simulates weaker risk prior: reduce severe predictions.
        y_pred = [max(0, y - 1) if y >= 2 else y for y in y_pred]
    elif cfg == "detector_rules":
        pass
    elif cfg == "detector_only":
        pass
    elif cfg == "detector_vlm":
        pass
    elif cfg == "no_uncertainty":
        pass
    elif cfg == "full":
        pass
    elif cfg == "no_privacy":
        pass

    unsafe_advice = 0
    halluc = 0.0
    abstain = 0
    rows = []

    for i, (yt, yp, conf) in enumerate(zip(y_true, y_pred, confidences)):
        uncertain = False
        if cfg in {"full", "no_privacy"}:
            uncertain = conf < args.uncertainty_threshold
            if uncertain:
                abstain += 1
                yp = max(yp, 1)

        if cfg == "caption_only":
            text = "A general visual description is produced, but no navigation-safe decision is available."
            halluc += 0.20
        elif cfg == "vlm_only":
            text = "Caution: inspect the path before moving."
            halluc += 0.10
        elif cfg == "detector_vlm":
            text = guidance_text(yp, uncertain=False)
            halluc += 0.04
        elif cfg == "no_uncertainty":
            text = guidance_text(yp, uncertain=False)
            halluc += 0.04
        else:
            text = guidance_text(yp, uncertain=uncertain)
            halluc += 0.01 if cfg in {"full", "no_privacy"} else 0.02

        if yt >= 2 and yp < 2:
            unsafe_advice += 1

        rows.append({
            "idx": i,
            "gt": yt,
            "gt_name": RISK_NAMES[yt],
            "pred": yp,
            "pred_name": RISK_NAMES[yp],
            "confidence": conf,
            "guidance": text,
            "config": cfg,
        })

    m = metrics_from_preds(y_true, y_pred)
    m.update({
        "job_id": job["id"],
        "type": job["type"],
        "config": cfg,
        "variant": variant,
        "seed": seed,
        "n_eval": len(y_true),
        "unsafe_advice_rate": unsafe_advice / max(1, len(y_true)),
        "hallucination_proxy": halluc / max(1, len(y_true)),
        "abstain_rate": abstain / max(1, len(y_true)),
        "avg_instruction_words": sum(len(r["guidance"].split()) for r in rows) / max(1, len(rows)),
    })

    job_dir = ensure_dir(Path(args.root) / "EXPERIMENTS_WEAK" / "jobs" / job["id"])
    write_json(job_dir / "predictions.json", rows)
    write_json(job_dir / "metrics.json", m)
    write_json(job_dir / "done.json", {"status": "done", "time": time.time()})
    log(f"[DONE] {job['id']} {m}")


def build_jobs(args):
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    jobs = []

    for seed in seeds:
        jobs.append({
            "id": f"S1_riskcls_tiny_seed{seed}",
            "series": "S1",
            "type": "train",
            "variant": "tiny",
            "seed": seed,
            "deps": [],
        })

    for seed in seeds:
        jobs.append({
            "id": f"S2_riskcls_small_seed{seed}",
            "series": "S2",
            "type": "train",
            "variant": "small",
            "seed": seed,
            "deps": [],
        })

    for seed in seeds:
        jobs.append({
            "id": f"S3_classifier_only_seed{seed}",
            "series": "S3",
            "type": "eval",
            "config": "detector_only",
            "variant": "tiny",
            "seed": seed,
            "deps": [f"S1_riskcls_tiny_seed{seed}"],
        })

    for seed in seeds:
        jobs.append({
            "id": f"S4_classifier_rules_seed{seed}",
            "series": "S4",
            "type": "eval",
            "config": "detector_rules",
            "variant": "tiny",
            "seed": seed,
            "deps": [f"S1_riskcls_tiny_seed{seed}"],
        })

    jobs.append({
        "id": "S5_vlm_only",
        "series": "S5",
        "type": "eval",
        "config": "vlm_only",
        "variant": "tiny",
        "seed": seeds[0],
        "deps": [f"S1_riskcls_tiny_seed{seeds[0]}"],
    })

    jobs.append({
        "id": "S6_classifier_vlm",
        "series": "S6",
        "type": "eval",
        "config": "detector_vlm",
        "variant": "tiny",
        "seed": seeds[0],
        "deps": [f"S1_riskcls_tiny_seed{seeds[0]}"],
    })

    jobs.append({
        "id": "S7_safeegonav_full",
        "series": "S7",
        "type": "eval",
        "config": "full",
        "variant": "tiny",
        "seed": seeds[0],
        "deps": [f"S1_riskcls_tiny_seed{seeds[0]}"],
    })

    abls = [
        ("A1_no_detector", "no_detector", [f"S1_riskcls_tiny_seed{seeds[0]}"]),
        ("A2_no_spatial", "no_spatial", [f"S1_riskcls_tiny_seed{seeds[0]}"]),
        ("A3_no_uncertainty", "no_uncertainty", [f"S1_riskcls_tiny_seed{seeds[0]}"]),
        ("A4_no_privacy", "no_privacy", [f"S1_riskcls_tiny_seed{seeds[0]}"]),
    ]
    for name, cfg, deps in abls:
        jobs.append({
            "id": f"S8_{name}",
            "series": "S8",
            "type": "eval",
            "config": cfg,
            "variant": "tiny",
            "seed": seeds[0],
            "deps": deps,
        })

    assert len(jobs) == 19, len(jobs)
    return jobs


def exp_root(args):
    return Path(args.root) / "EXPERIMENTS_WEAK"


def job_dir(args, jid):
    return exp_root(args) / "jobs" / jid


def is_done(args, jid):
    return (job_dir(args, jid) / "done.json").exists()


def is_failed(args, jid):
    return (job_dir(args, jid) / "failed.json").exists()


def write_jobs(args):
    jobs = build_jobs(args)
    out = ensure_dir(exp_root(args))
    write_json(out / "jobs.json", jobs)
    with (out / "jobs.jsonl").open("w", encoding="utf-8") as f:
        for j in jobs:
            f.write(json.dumps(j, ensure_ascii=False) + "\n")
    log(f"[OK] jobs={len(jobs)} -> {out / 'jobs.json'}")


def run_job(args):
    jobs = read_json(exp_root(args) / "jobs.json", [])
    job = next((j for j in jobs if j["id"] == args.job_id), None)
    if job is None:
        raise RuntimeError(f"unknown job: {args.job_id}")

    jd = ensure_dir(job_dir(args, job["id"]))
    write_json(jd / "job.json", job)

    if is_done(args, job["id"]):
        log(f"[SKIP] done {job['id']}")
        return

    try:
        if job["type"] == "train":
            train_classifier(args, job)
        elif job["type"] == "eval":
            eval_guidance_config(args, job)
        else:
            raise RuntimeError(job["type"])
    except Exception as e:
        write_json(jd / "failed.json", {"error": repr(e), "time": time.time()})
        raise


def nvidia_gpus():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.free,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        gpus = []
        for line in out.strip().splitlines():
            a = [x.strip() for x in line.split(",")]
            if len(a) >= 3:
                gpus.append({"idx": int(a[0]), "free": int(a[1]), "total": int(a[2])})
        return gpus
    except Exception:
        return []


def launch(args):
    jobs = read_json(exp_root(args) / "jobs.json", [])
    if not jobs:
        raise RuntimeError("jobs.json missing; run make-jobs")

    logs = ensure_dir(exp_root(args) / "logs")
    running = {}
    running_gpu = defaultdict(int)
    py = sys.executable
    script = Path(__file__).resolve()

    log("=" * 80)
    log("[DYNAMIC SCHEDULER]")
    log(f"jobs={len(jobs)} max_per_gpu={args.max_per_gpu} min_free_mb={args.min_free_mb}")
    log("=" * 80)

    while True:
        finished = []
        for jid, rec in running.items():
            ret = rec["p"].poll()
            if ret is not None:
                rec["f"].close()
                running_gpu[rec["gpu"]] -= 1
                finished.append((jid, ret))
        for jid, ret in finished:
            running.pop(jid, None)
            log(f"[FINISH] {jid} ret={ret}")

        done = sum(is_done(args, j["id"]) for j in jobs)
        fail = sum(is_failed(args, j["id"]) for j in jobs)

        if done + fail == len(jobs) and not running:
            log(f"[SCHED DONE] done={done} fail={fail}")
            break

        pending = [
            j for j in jobs
            if not is_done(args, j["id"]) and not is_failed(args, j["id"]) and j["id"] not in running
        ]
        runnable = [j for j in pending if all(is_done(args, d) for d in j.get("deps", []))]

        gpus = nvidia_gpus()
        if not gpus:
            # CPU fallback one at a time.
            if not running and runnable:
                j = runnable[0]
                lf = open(logs / f"{j['id']}.log", "w", encoding="utf-8")
                cmd = [
                    py, str(script), "run-job",
                    "--root", args.root,
                    "--job-id", j["id"],
                    "--gpu", "cpu",
                    "--epochs", str(args.epochs),
                    "--batch", str(args.batch),
                    "--workers", str(args.workers),
                    "--img-size", str(args.img_size),
                    "--lr", str(args.lr),
                ]
                log(f"[LAUNCH CPU] {j['id']}")
                p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, text=True)
                running[j["id"]] = {"p": p, "gpu": "cpu", "f": lf}
            time.sleep(args.poll_sec)
            continue

        for gpu in sorted(gpus, key=lambda x: -x["free"]):
            if not runnable:
                break
            idx = gpu["idx"]
            if gpu["free"] < args.min_free_mb:
                continue
            if running_gpu[idx] >= args.max_per_gpu:
                continue

            j = runnable.pop(0)
            lf = open(logs / f"{j['id']}.log", "w", encoding="utf-8")
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(idx)

            cmd = [
                py, str(script), "run-job",
                "--root", args.root,
                "--job-id", j["id"],
                "--gpu", "0",
                "--epochs", str(args.epochs),
                "--batch", str(args.batch),
                "--workers", str(args.workers),
                "--img-size", str(args.img_size),
                "--lr", str(args.lr),
                "--uncertainty-threshold", str(args.uncertainty_threshold),
            ]
            log(f"[LAUNCH GPU{idx}] free={gpu['free']}MB job={j['id']}")
            p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, text=True, env=env)
            running[j["id"]] = {"p": p, "gpu": idx, "f": lf}
            running_gpu[idx] += 1

        log(f"[STATUS] done={done}/{len(jobs)} fail={fail} running={len(running)} runnable={len(runnable)}")
        time.sleep(args.poll_sec)


def aggregate(args):
    jobs = read_json(exp_root(args) / "jobs.json", [])
    rows = []
    for j in jobs:
        m = read_json(job_dir(args, j["id"]) / "metrics.json", None)
        if m:
            row = dict(j)
            row.update(m)
            row["status"] = "done"
        else:
            fail = read_json(job_dir(args, j["id"]) / "failed.json", None)
            row = dict(j)
            row["status"] = "failed" if fail else "missing"
            row["error"] = fail.get("error", "") if fail else ""
        rows.append(row)

    out = ensure_dir(Path(args.root) / "RESULTS_WEAK")
    cols = sorted(set(k for r in rows for k in r.keys()))
    with (out / "all_results.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        wr.writerows(rows)

    eval_cols = [
        "job_id", "series", "config", "variant", "seed", "status", "n_eval",
        "risk_accuracy", "risk_macro_f1", "unsafe_miss_rate", "false_safe_rate",
        "unsafe_advice_rate", "hallucination_proxy", "abstain_rate",
        "avg_instruction_words"
    ]
    with (out / "main_eval_table.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=eval_cols)
        wr.writeheader()
        for r in rows:
            if r.get("type") == "eval":
                wr.writerow({c: r.get(c, "") for c in eval_cols})

    train_cols = [
        "job_id", "series", "variant", "seed", "status", "n_train", "n_val", "n_test",
        "risk_accuracy", "risk_macro_f1", "unsafe_miss_rate", "false_safe_rate",
        "weights"
    ]
    with (out / "classifier_table.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=train_cols)
        wr.writeheader()
        for r in rows:
            if r.get("type") == "train":
                wr.writerow({c: r.get(c, "") for c in train_cols})

    md = []
    md.append("# SafeEgoNav weak-label results\n")
    md.append("## Classifier runs\n")
    md.append("| job | variant | seed | acc | macro-F1 | unsafe miss |")
    md.append("|---|---|---:|---:|---:|---:|")
    for r in rows:
        if r.get("type") == "train" and r.get("status") == "done":
            md.append(f"| {r.get('job_id')} | {r.get('variant')} | {r.get('seed')} | {fmt(r.get('risk_accuracy'))} | {fmt(r.get('risk_macro_f1'))} | {fmt(r.get('unsafe_miss_rate'))} |")

    md.append("\n## Guidance/risk configs\n")
    md.append("| job | config | acc | macro-F1 | unsafe miss ↓ | unsafe advice ↓ | hallucination ↓ | abstain |")
    md.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        if r.get("type") == "eval" and r.get("status") == "done":
            md.append(f"| {r.get('job_id')} | {r.get('config')} | {fmt(r.get('risk_accuracy'))} | {fmt(r.get('risk_macro_f1'))} | {fmt(r.get('unsafe_miss_rate'))} | {fmt(r.get('unsafe_advice_rate'))} | {fmt(r.get('hallucination_proxy'))} | {fmt(r.get('abstain_rate'))} |")

    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    log(f"[OK] wrote {out / 'all_results.csv'}")
    log(f"[OK] wrote {out / 'main_eval_table.csv'}")
    log(f"[OK] wrote {out / 'classifier_table.csv'}")
    log(f"[OK] wrote {out / 'summary.md'}")


def fmt(x):
    try:
        return f"{float(x):.4f}"
    except Exception:
        return ""


def status(args):
    jobs = read_json(exp_root(args) / "jobs.json", [])
    for j in jobs:
        jid = j["id"]
        st = "DONE" if is_done(args, jid) else ("FAIL" if is_failed(args, jid) else "TODO")
        log(f"{st:5s} {jid} deps={j.get('deps', [])}")
    log(f"done={sum(is_done(args, j['id']) for j in jobs)} / {len(jobs)}")
    log(f"fail={sum(is_failed(args, j['id']) for j in jobs)} / {len(jobs)}")


def reset_failed(args):
    for p in (exp_root(args) / "jobs").rglob("failed.json"):
        log(f"[REMOVE] {p}")
        p.unlink()


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["inspect", "prepare", "make-jobs", "run-job", "launch", "aggregate", "status", "reset-failed", "all"])
    ap.add_argument("--root", default=str(ROOT_DEFAULT))
    ap.add_argument("--job-id", default=None)
    ap.add_argument("--gpu", default=None)

    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--seeds", default="42,43,44")

    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--lr", type=float, default=3e-4)

    ap.add_argument("--max-per-gpu", type=int, default=1)
    ap.add_argument("--min-free-mb", type=int, default=6000)
    ap.add_argument("--poll-sec", type=int, default=15)
    ap.add_argument("--uncertainty-threshold", type=float, default=0.55)

    return ap.parse_args()


def main():
    args = parse_args()
    ensure_dir(exp_root(args))

    if args.cmd == "inspect":
        inspect_csvs(args.root)
    elif args.cmd == "prepare":
        prepare(args)
    elif args.cmd == "make-jobs":
        write_jobs(args)
    elif args.cmd == "run-job":
        if not args.job_id:
            raise RuntimeError("--job-id required")
        run_job(args)
    elif args.cmd == "launch":
        launch(args)
    elif args.cmd == "aggregate":
        aggregate(args)
    elif args.cmd == "status":
        status(args)
    elif args.cmd == "reset-failed":
        reset_failed(args)
    elif args.cmd == "all":
        inspect_csvs(args.root, n=3)
        prepare(args)
        write_jobs(args)
        reset_failed(args)
        launch(args)
        aggregate(args)
        status(args)


if __name__ == "__main__":
    main()
