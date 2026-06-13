import os
import re
import csv
import json
import argparse
from pathlib import Path
from collections import Counter, defaultdict

import torch
import torch.nn as nn
from PIL import Image
import torchvision.transforms as T
import torchvision.models as models

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
RISK_NAMES = ["safe", "caution", "hazard", "blocked"]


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


def find_vizwiz_root(root):
    root = Path(root)
    candidates = [
        root / "VizWiz_val",
        root / "vizwiz_val",
        root / "VizWiz",
    ]
    for c in candidates:
        if c.exists():
            return c
    hits = list(root.rglob("VizWiz_val"))
    if hits:
        return hits[0]
    raise FileNotFoundError("VizWiz_val folder not found under ~/ACVR")


def list_images(root):
    return sorted([
        p for p in Path(root).rglob("*")
        if p.is_file() and p.suffix.lower() in IMG_EXTS
    ])


def find_vizwiz_images(viz_root):
    viz_root = Path(viz_root)
    candidates = [
        viz_root / "images",
        viz_root / "images" / "val",
        viz_root / "val",
    ]

    best = None
    best_n = 0
    for c in candidates:
        if c.exists():
            n = len(list_images(c))
            if n > best_n:
                best = c
                best_n = n

    if best is None:
        imgs = list_images(viz_root)
        if not imgs:
            raise FileNotFoundError(f"No VizWiz images found under {viz_root}")
        return viz_root

    return best


def find_vizwiz_annotation_json(viz_root):
    viz_root = Path(viz_root)
    jsons = sorted(viz_root.rglob("*.json"))

    # Prefer val annotation json.
    preferred = []
    for p in jsons:
        name = p.name.lower()
        if "val" in name and ("annotation" in str(p).lower() or "vqa" in str(p).lower()):
            preferred.append(p)
    if preferred:
        return preferred[0]

    # Otherwise any json with val in name.
    for p in jsons:
        if "val" in p.name.lower():
            return p

    # Otherwise any JSON.
    return jsons[0] if jsons else None


def load_vizwiz_annotations(viz_root):
    ann_path = find_vizwiz_annotation_json(viz_root)
    if ann_path is None:
        log("[WARN] no VizWiz annotation JSON found; image-only eval")
        return {}, None

    data = read_json(ann_path, default=None)
    if data is None:
        log(f"[WARN] cannot read annotation json: {ann_path}")
        return {}, ann_path

    rows = []

    # Common VizWiz VQA format is list of dicts.
    if isinstance(data, list):
        rows = data
    elif isinstance(data, dict):
        # Some releases store annotations under key.
        for k in ["annotations", "data", "questions"]:
            if isinstance(data.get(k), list):
                rows = data[k]
                break

    by_image = {}
    for r in rows:
        if not isinstance(r, dict):
            continue

        img = (
            r.get("image")
            or r.get("image_name")
            or r.get("image_id")
            or r.get("filename")
            or r.get("file_name")
        )
        if img is None:
            continue

        img_name = Path(str(img)).name

        question = r.get("question", "")
        answers = r.get("answers", [])
        answerable = r.get("answerable", None)

        # VizWiz sometimes stores answers as list of dicts.
        ans_text = []
        if isinstance(answers, list):
            for a in answers:
                if isinstance(a, dict):
                    ans_text.append(str(a.get("answer", "")))
                else:
                    ans_text.append(str(a))
        elif answers:
            ans_text.append(str(answers))

        by_image[img_name] = {
            "question": question,
            "answers": ans_text,
            "answerable": answerable,
        }

    log(f"[OK] loaded VizWiz annotations: {len(by_image)} from {ann_path}")
    return by_image, ann_path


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


def load_model(root, variant="tiny", seed=42, device="cuda"):
    root = Path(root)
    if variant == "tiny":
        ckpt_path = root / "EXPERIMENTS_WEAK" / "jobs" / f"S1_riskcls_tiny_seed{seed}" / "best.pt"
    else:
        ckpt_path = root / "EXPERIMENTS_WEAK" / "jobs" / f"S2_riskcls_small_seed{seed}" / "best.pt"

    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Missing trained checkpoint: {ckpt_path}\n"
            f"First run BLV pipeline or wait until S1/S2 classifier jobs finish."
        )

    ckpt = torch.load(ckpt_path, map_location=device)
    model = make_model(variant)
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()

    log(f"[OK] loaded model: {ckpt_path}")
    return model, ckpt_path


def guidance_text(label, confidence, threshold):
    uncertain = confidence < threshold

    if uncertain:
        return "Uncertain scene. Please slow down and verify before moving."

    if label == 0:
        return "Path appears clear."
    if label == 1:
        return "Caution: possible obstacle nearby. Continue slowly."
    if label == 2:
        return "Caution: obstacle ahead. Adjust your path carefully."
    return "Stop: the path appears blocked."


def risk_from_question(question):
    q = str(question).lower()

    high = [
        "obstacle", "stairs", "step", "curb", "street", "road", "car",
        "bus", "cross", "traffic", "walk", "sidewalk", "door", "exit",
        "safe", "danger", "where should i go", "ahead", "in front"
    ]

    med = [
        "where", "what is in front", "what is this", "can i", "is there",
        "how many", "person", "people"
    ]

    if any(k in q for k in high):
        return "navigation_related"
    if any(k in q for k in med):
        return "possibly_navigation_related"
    return "generic_vqa"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path.home() / "ACVR"))
    ap.add_argument("--variant", default="tiny", choices=["tiny", "small"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--uncertainty-threshold", type=float, default=0.55)
    ap.add_argument("--max-images", type=int, default=0)
    args = ap.parse_args()

    root = Path(args.root)
    viz_root = find_vizwiz_root(root)
    img_root = find_vizwiz_images(viz_root)
    annotations, ann_path = load_vizwiz_annotations(viz_root)

    images = list_images(img_root)
    if args.max_images and args.max_images > 0:
        images = images[:args.max_images]

    if not images:
        raise RuntimeError(f"No images found in {img_root}")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    log("=" * 80)
    log("[VizWiz generalization]")
    log(f"root={root}")
    log(f"viz_root={viz_root}")
    log(f"img_root={img_root}")
    log(f"images={len(images)}")
    log(f"device={device}")
    log("=" * 80)

    model, ckpt_path = load_model(root, args.variant, args.seed, device=device)

    tf = T.Compose([
        T.Resize((args.img_size, args.img_size)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    rows = []
    risk_counter = Counter()
    uncertainty_count = 0
    nav_counter = Counter()
    answerable_counter = Counter()

    with torch.no_grad():
        for start in range(0, len(images), args.batch):
            chunk = images[start:start + args.batch]
            xs = []

            for p in chunk:
                img = Image.open(p).convert("RGB")
                xs.append(tf(img))

            x = torch.stack(xs).to(device)
            logits = model(x)
            probs = torch.softmax(logits, dim=1)
            conf, pred = probs.max(dim=1)

            for p, pr, cf, pd in zip(chunk, probs.cpu().tolist(), conf.cpu().tolist(), pred.cpu().tolist()):
                ann = annotations.get(p.name, {})
                question = ann.get("question", "")
                answers = ann.get("answers", [])
                answerable = ann.get("answerable", None)

                nav_type = risk_from_question(question)
                nav_counter[nav_type] += 1

                if answerable is not None:
                    answerable_counter[str(answerable)] += 1

                label = int(pd)
                confv = float(cf)
                uncertain = confv < args.uncertainty_threshold

                risk_counter[RISK_NAMES[label]] += 1
                if uncertain:
                    uncertainty_count += 1

                rows.append({
                    "image": str(p),
                    "image_name": p.name,
                    "question": question,
                    "answers": " | ".join(answers[:5]) if isinstance(answers, list) else str(answers),
                    "answerable": answerable,
                    "question_type_proxy": nav_type,
                    "pred_risk": label,
                    "pred_risk_name": RISK_NAMES[label],
                    "confidence": confv,
                    "uncertain": int(uncertain),
                    "guidance": guidance_text(label, confv, args.uncertainty_threshold),
                    "prob_safe": pr[0],
                    "prob_caution": pr[1],
                    "prob_hazard": pr[2],
                    "prob_blocked": pr[3],
                })

            log(f"[VizWiz] processed {min(start + args.batch, len(images))}/{len(images)}")

    out = root / "RESULTS_WEAK"
    out.mkdir(parents=True, exist_ok=True)

    csv_path = out / "vizwiz_generalization.csv"
    cols = [
        "image", "image_name", "question", "answers", "answerable",
        "question_type_proxy", "pred_risk", "pred_risk_name",
        "confidence", "uncertain", "guidance",
        "prob_safe", "prob_caution", "prob_hazard", "prob_blocked",
    ]

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        wr.writerows(rows)

    summary = {
        "dataset": "VizWiz_val",
        "n_images": len(rows),
        "model_variant": args.variant,
        "seed": args.seed,
        "checkpoint": str(ckpt_path),
        "annotation_json": str(ann_path) if ann_path else None,
        "risk_distribution": dict(risk_counter),
        "question_type_proxy_distribution": dict(nav_counter),
        "answerable_distribution": dict(answerable_counter),
        "uncertainty_threshold": args.uncertainty_threshold,
        "uncertainty_rate": uncertainty_count / max(1, len(rows)),
        "mean_confidence": sum(float(r["confidence"]) for r in rows) / max(1, len(rows)),
        "hazard_or_blocked_rate": sum(1 for r in rows if int(r["pred_risk"]) >= 2) / max(1, len(rows)),
    }

    write_json(out / "vizwiz_summary.json", summary)

    # Markdown examples.
    examples = []
    examples.append("# VizWiz out-of-domain examples\n")
    examples.append(f"Model: `{args.variant}`, seed `{args.seed}`\n")
    examples.append(f"Images: `{len(rows)}`\n")
    examples.append(f"Uncertainty rate: `{summary['uncertainty_rate']:.4f}`\n")
    examples.append(f"Hazard/blocked rate: `{summary['hazard_or_blocked_rate']:.4f}`\n")

    # show diverse examples: uncertain, hazard, safe
    selected = []
    selected += [r for r in rows if int(r["uncertain"]) == 1][:5]
    selected += [r for r in rows if int(r["pred_risk"]) >= 2][:5]
    selected += [r for r in rows if int(r["pred_risk"]) == 0][:5]

    seen = set()
    examples.append("\n| image | question | pred risk | conf | guidance |")
    examples.append("|---|---|---:|---:|---|")
    for r in selected:
        if r["image_name"] in seen:
            continue
        seen.add(r["image_name"])
        q = str(r["question"]).replace("|", "/")[:120]
        g = str(r["guidance"]).replace("|", "/")
        examples.append(
            f"| {r['image_name']} | {q} | {r['pred_risk_name']} | "
            f"{float(r['confidence']):.3f} | {g} |"
        )

    (out / "vizwiz_examples.md").write_text("\n".join(examples) + "\n", encoding="utf-8")

    log("=" * 80)
    log("[DONE VizWiz]")
    log(f"CSV: {csv_path}")
    log(f"SUMMARY: {out / 'vizwiz_summary.json'}")
    log(f"EXAMPLES: {out / 'vizwiz_examples.md'}")
    log(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
