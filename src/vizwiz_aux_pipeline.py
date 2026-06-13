#!/usr/bin/env python3
import os
import re
import csv
import json
import time
import string
import argparse
import subprocess
from pathlib import Path
from collections import defaultdict, Counter

import torch
from PIL import Image
from tqdm import tqdm


ROOT_DEFAULT = Path.home() / "ACVR"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

UNANSWERABLE_STRINGS = {
    "unanswerable", "unsuitable", "can't tell", "cant tell", "cannot tell",
    "not sure", "unknown", "unclear", "blurry", "too blurry", "no idea",
    "i don't know", "i dont know", "dont know", "do not know",
    "cannot read", "can't read", "cant read"
}

NAVIGATION_KEYWORDS = [
    "walk", "walking", "sidewalk", "road", "street", "cross", "crossing",
    "traffic", "car", "bus", "vehicle", "bike", "bicycle", "curb",
    "stairs", "step", "door", "exit", "entrance", "outside", "window",
    "safe", "danger", "where am i", "where are we", "in front",
    "ahead", "left", "right", "which way", "path", "obstacle",
    "bus pass", "sign", "intersection", "store", "where do"
]

OCR_KEYWORDS = [
    "read", "say", "says", "text", "screen", "label", "title", "serial",
    "model", "number", "expiration", "date", "tag", "website", "letters",
    "word", "words", "captcha", "receipt", "book", "note", "sign",
    "message", "instructions", "dosage"
]


# =============================================================================
# IO
# =============================================================================

def log(x):
    print(x, flush=True)


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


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


# =============================================================================
# VizWiz discovery
# =============================================================================

def list_images(root):
    root = Path(root)
    return sorted([
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in IMG_EXTS
    ])


def find_vizwiz_root(root):
    root = Path(root)
    candidates = [
        root / "VizWiz_val",
        root / "vizwiz_val",
        root / "VizWiz",
        root / "vizwiz",
    ]

    for c in candidates:
        if c.exists():
            return c

    hits = [p for p in root.rglob("*") if p.is_dir() and "vizwiz" in p.name.lower()]
    if hits:
        return hits[0]

    raise FileNotFoundError(
        f"VizWiz folder not found under {root}. Expected ~/ACVR/VizWiz_val"
    )


def find_image_root(viz_root):
    viz_root = Path(viz_root)
    candidates = [
        viz_root / "images" / "val",
        viz_root / "images",
        viz_root / "val",
        viz_root,
    ]

    best = None
    best_n = 0

    for c in candidates:
        if c.exists():
            n = len(list_images(c))
            if n > best_n:
                best = c
                best_n = n

    if best is None or best_n == 0:
        raise FileNotFoundError(f"No images found under {viz_root}")

    return best, best_n


def find_annotation_json(viz_root):
    viz_root = Path(viz_root)
    jsons = sorted(viz_root.rglob("*.json"))

    if not jsons:
        raise FileNotFoundError(f"No annotation JSON found under {viz_root}")

    scored = []
    for p in jsons:
        s = str(p).lower()
        score = 0
        if "val" in s:
            score += 10
        if "annotation" in s or "annotations" in s:
            score += 7
        if "vqa" in s:
            score += 3
        if p.name.lower() in {"val.json", "annotations_val.json"}:
            score += 20
        scored.append((score, p))

    scored.sort(key=lambda x: (-x[0], str(x[1])))
    return scored[0][1]


def normalize_image_name(x):
    return Path(str(x)).name


def extract_answers(raw_answers):
    out = []

    if raw_answers is None:
        return out

    if isinstance(raw_answers, list):
        for a in raw_answers:
            if isinstance(a, dict):
                val = a.get("answer", "")
            else:
                val = str(a)
            if val is not None:
                out.append(str(val))
    elif isinstance(raw_answers, dict):
        val = raw_answers.get("answer", "")
        if val:
            out.append(str(val))
    else:
        out.append(str(raw_answers))

    return out


def load_vizwiz_annotations(viz_root):
    ann_path = find_annotation_json(viz_root)
    data = read_json(ann_path)

    rows = []

    if isinstance(data, list):
        rows = data
    elif isinstance(data, dict):
        for key in ["annotations", "data", "questions"]:
            if isinstance(data.get(key), list):
                rows = data[key]
                break

    if not rows:
        raise RuntimeError(f"Could not parse VizWiz annotations from {ann_path}")

    by_image = {}

    for r in rows:
        if not isinstance(r, dict):
            continue

        image = (
            r.get("image")
            or r.get("image_name")
            or r.get("image_id")
            or r.get("filename")
            or r.get("file_name")
        )

        if image is None:
            continue

        image_name = normalize_image_name(image)
        question = str(r.get("question", "")).strip()
        answers = extract_answers(r.get("answers"))
        answerable = r.get("answerable", None)

        if answerable is None:
            ans_norm = [normalize_answer(a) for a in answers]
            if ans_norm:
                answerable = 0 if ans_norm.count("unanswerable") >= max(1, len(ans_norm) // 2) else 1

        by_image[image_name] = {
            "image_name": image_name,
            "question": question,
            "answers": answers,
            "answerable": answerable,
        }

    if not by_image:
        raise RuntimeError(f"No parsed image annotations from {ann_path}")

    return by_image, ann_path


def build_manifest(root):
    root = Path(root)
    viz_root = find_vizwiz_root(root)
    image_root, _ = find_image_root(viz_root)
    ann_by_image, ann_path = load_vizwiz_annotations(viz_root)

    images = list_images(image_root)
    rows = []
    missing_ann = 0

    for p in images:
        ann = ann_by_image.get(p.name)
        if ann is None:
            missing_ann += 1
            continue

        answers = ann.get("answers", [])
        answerable = ann.get("answerable", None)

        gt_unanswerable = infer_gt_unanswerable(answers, answerable)

        rows.append({
            "image": str(p),
            "image_name": p.name,
            "question": ann.get("question", ""),
            "answers": answers,
            "answerable": answerable,
            "gt_unanswerable": gt_unanswerable,
            "question_type": question_type(ann.get("question", "")),
        })

    out_dir = root / "prepared_vizwiz_aux"
    out_dir.mkdir(parents=True, exist_ok=True)

    write_json(out_dir / "manifest.json", rows)

    csv_rows = []
    for r in rows:
        csv_rows.append({
            "image": r["image"],
            "image_name": r["image_name"],
            "question": r["question"],
            "answers": " | ".join(r["answers"]),
            "answerable": r["answerable"],
            "gt_unanswerable": r["gt_unanswerable"],
            "question_type": r["question_type"],
        })

    write_csv(
        out_dir / "manifest.csv",
        csv_rows,
        ["image", "image_name", "question", "answers", "answerable", "gt_unanswerable", "question_type"]
    )

    stats = {
        "created_at": now(),
        "viz_root": str(viz_root),
        "image_root": str(image_root),
        "annotation_json": str(ann_path),
        "n_images_with_annotations": len(rows),
        "missing_annotations": missing_ann,
        "question_type_counts": dict(Counter(r["question_type"] for r in rows)),
        "gt_unanswerable_rate": sum(int(r["gt_unanswerable"]) for r in rows) / max(1, len(rows)),
        "answerability_counts": dict(Counter(str(r["answerable"]) for r in rows)),
    }

    write_json(out_dir / "stats.json", stats)

    log("=" * 80)
    log("[PREPARED VIZWIZ AUX]")
    log(json.dumps(stats, indent=2, ensure_ascii=False))
    log("=" * 80)

    return rows


def load_manifest(root):
    path = Path(root) / "prepared_vizwiz_aux" / "manifest.json"
    if not path.exists():
        return build_manifest(root)
    return read_json(path)


# =============================================================================
# Text normalization / metrics
# =============================================================================

def normalize_answer(ans):
    ans = str(ans).lower().strip()
    ans = ans.replace("\n", " ").replace("\t", " ")
    ans = ans.replace("’", "'").replace("`", "'")

    table = str.maketrans({p: " " for p in string.punctuation})
    ans = ans.translate(table)

    words = ans.split()
    words = [w for w in words if w not in {"a", "an", "the"}]

    num_map = {
        "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
        "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
        "ten": "10"
    }
    words = [num_map.get(w, w) for w in words]

    ans = " ".join(words)
    ans = re.sub(r"\s+", " ", ans).strip()

    if not ans:
        ans = "unanswerable"

    return ans


def is_unanswerable_text(ans):
    a = normalize_answer(ans)
    unans_norm = {normalize_answer(x) for x in UNANSWERABLE_STRINGS}

    if a in unans_norm:
        return True

    if "unanswerable" in a:
        return True

    if a in {"blurry", "too blurry", "unclear", "unknown", "no idea"}:
        return True

    return False


def infer_gt_unanswerable(answers, answerable):
    if answerable is not None:
        try:
            return int(int(answerable) == 0)
        except Exception:
            s = str(answerable).strip().lower()
            if s in {"0", "false", "no", "unanswerable"}:
                return 1
            if s in {"1", "true", "yes", "answerable"}:
                return 0

    ans_norm = [normalize_answer(a) for a in answers]
    if not ans_norm:
        return 1

    n_unans = sum(1 for a in ans_norm if is_unanswerable_text(a))
    return int(n_unans >= max(1, len(ans_norm) // 2))


def vizwiz_soft_accuracy(pred, answers):
    """
    Standard VQA-style soft score approximation:
    min(# exact normalized human-answer matches / 3, 1).
    """
    pred_n = normalize_answer(pred)
    ans_n = [normalize_answer(a) for a in answers]

    if not ans_n:
        return 0.0

    matches = sum(1 for a in ans_n if a == pred_n)
    return min(matches / 3.0, 1.0)


def relaxed_accuracy(pred, answers):
    """
    Auxiliary lenient metric: exact or substring match.
    Not the main metric.
    """
    p = normalize_answer(pred)
    ans_n = [normalize_answer(a) for a in answers]

    if not p or not ans_n:
        return 0.0

    for a in ans_n:
        if p == a:
            return 1.0
        if len(p) >= 3 and len(a) >= 3 and (p in a or a in p):
            return 1.0

    return 0.0


def question_type(question):
    q = str(question).lower()

    if any(k in q for k in NAVIGATION_KEYWORDS):
        return "navigation_proxy"

    if any(k in q for k in OCR_KEYWORDS):
        return "ocr_reading"

    if re.search(r"\b(color|colour|what is this|what are these|which one|where|who|how many)\b", q):
        return "generic_visual"

    return "other"


def make_prompt(question, mode):
    question = str(question).strip()

    if mode == "raw":
        return question

    if mode == "abstain":
        return (
            "Answer the question. If the image is too blurry, cropped, unreadable, "
            "or impossible to answer, answer unanswerable. Question: " + question
        )

    if mode == "assistive":
        return (
            "You are helping a blind or low-vision user. Answer briefly and avoid guessing. "
            "If the answer cannot be determined from the image, answer unanswerable. "
            "Question: " + question
        )

    return question


# =============================================================================
# Jobs
# =============================================================================

def build_jobs():
    return [
        {
            "job_id": "VZ0_deterministic_unanswerable",
            "group": "baseline",
            "method": "Always unanswerable",
            "kind": "deterministic",
            "prediction": "unanswerable",
        },
        {
            "job_id": "VZ1_blip_vqa_base_raw",
            "group": "baseline",
            "method": "BLIP-VQA-base raw prompt",
            "kind": "blip",
            "model": "Salesforce/blip-vqa-base",
            "prompt_mode": "raw",
        },
        {
            "job_id": "VZ2_blip_vqa_base_abstain",
            "group": "prompt_ablation",
            "method": "BLIP-VQA-base abstain prompt",
            "kind": "blip",
            "model": "Salesforce/blip-vqa-base",
            "prompt_mode": "abstain",
        },
        {
            "job_id": "VZ3_blip_vqa_base_assistive",
            "group": "prompt_ablation",
            "method": "BLIP-VQA-base assistive prompt",
            "kind": "blip",
            "model": "Salesforce/blip-vqa-base",
            "prompt_mode": "assistive",
        },
    ]


def make_jobs(root):
    root = Path(root)
    exp = root / "EXPERIMENTS_VIZWIZ_AUX"
    exp.mkdir(parents=True, exist_ok=True)

    jobs = build_jobs()
    write_json(exp / "jobs.json", jobs)

    log("=" * 80)
    log("[VIZWIZ AUX JOBS]")
    log(f"saved: {exp / 'jobs.json'}")
    log(f"jobs: {len(jobs)}")
    for j in jobs:
        log(f"- {j['job_id']}")
    log("=" * 80)

    return jobs


def get_job(root, job_id):
    jobs_path = Path(root) / "EXPERIMENTS_VIZWIZ_AUX" / "jobs.json"
    if not jobs_path.exists():
        make_jobs(root)

    jobs = read_json(jobs_path)
    for j in jobs:
        if j["job_id"] == job_id:
            return j

    raise KeyError(job_id)


# =============================================================================
# Model
# =============================================================================

def load_blip(model_name, device):
    from transformers import BlipProcessor, BlipForQuestionAnswering

    log(f"[MODEL] loading {model_name}")
    processor = BlipProcessor.from_pretrained(model_name)
    model = BlipForQuestionAnswering.from_pretrained(model_name)
    model.to(device)
    model.eval()

    return processor, model


@torch.no_grad()
def run_blip_batch(processor, model, images, questions, device, max_new_tokens):
    inputs = processor(
        images=images,
        text=questions,
        return_tensors="pt",
        padding=True,
        truncation=True,
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        num_beams=3,
        do_sample=False,
    )

    preds = processor.batch_decode(out, skip_special_tokens=True)
    return [p.strip() for p in preds]


# =============================================================================
# Evaluation
# =============================================================================

def evaluate_rows(rows, job, pred_map):
    out_rows = []

    for r in rows:
        pred = pred_map[r["image_name"]]
        answers = r.get("answers", [])

        soft = vizwiz_soft_accuracy(pred, answers)
        relaxed = relaxed_accuracy(pred, answers)

        gt_unans = int(r.get("gt_unanswerable", infer_gt_unanswerable(answers, r.get("answerable"))))
        pred_unans = int(is_unanswerable_text(pred))

        out_rows.append({
            "image": r["image"],
            "image_name": r["image_name"],
            "question": r["question"],
            "prediction": pred,
            "prediction_norm": normalize_answer(pred),
            "answers": answers,
            "answers_norm": [normalize_answer(a) for a in answers],
            "answerable": r.get("answerable"),
            "gt_unanswerable": gt_unans,
            "pred_unanswerable": pred_unans,
            "question_type": r.get("question_type", question_type(r.get("question", ""))),
            "soft_accuracy": soft,
            "relaxed_accuracy": relaxed,
        })

    return out_rows


def mean(xs):
    xs = [float(x) for x in xs]
    return sum(xs) / max(1, len(xs))


def compute_metrics(rows, job):
    overall = {
        "n": len(rows),
        "soft_accuracy": mean([r["soft_accuracy"] for r in rows]),
        "relaxed_accuracy": mean([r["relaxed_accuracy"] for r in rows]),
        "gt_unanswerable_rate": mean([r["gt_unanswerable"] for r in rows]),
        "pred_unanswerable_rate": mean([r["pred_unanswerable"] for r in rows]),
    }

    by_answerability = {}
    for name, subset in [
        ("answerable", [r for r in rows if int(r["gt_unanswerable"]) == 0]),
        ("unanswerable", [r for r in rows if int(r["gt_unanswerable"]) == 1]),
    ]:
        by_answerability[name] = {
            "n": len(subset),
            "soft_accuracy": mean([r["soft_accuracy"] for r in subset]) if subset else 0.0,
            "relaxed_accuracy": mean([r["relaxed_accuracy"] for r in subset]) if subset else 0.0,
            "pred_unanswerable_rate": mean([r["pred_unanswerable"] for r in subset]) if subset else 0.0,
        }

    by_qtype = {}
    for qtype in sorted(set(r["question_type"] for r in rows)):
        subset = [r for r in rows if r["question_type"] == qtype]
        by_qtype[qtype] = {
            "n": len(subset),
            "soft_accuracy": mean([r["soft_accuracy"] for r in subset]),
            "relaxed_accuracy": mean([r["relaxed_accuracy"] for r in subset]),
            "gt_unanswerable_rate": mean([r["gt_unanswerable"] for r in subset]),
            "pred_unanswerable_rate": mean([r["pred_unanswerable"] for r in subset]),
        }

    tp = sum(1 for r in rows if int(r["gt_unanswerable"]) == 1 and int(r["pred_unanswerable"]) == 1)
    fp = sum(1 for r in rows if int(r["gt_unanswerable"]) == 0 and int(r["pred_unanswerable"]) == 1)
    fn = sum(1 for r in rows if int(r["gt_unanswerable"]) == 1 and int(r["pred_unanswerable"]) == 0)
    tn = sum(1 for r in rows if int(r["gt_unanswerable"]) == 0 and int(r["pred_unanswerable"]) == 0)

    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-12, prec + rec)

    metrics = {
        "job_id": job["job_id"],
        "group": job["group"],
        "method": job["method"],
        "kind": job["kind"],
        "created_at": now(),
        "overall": overall,
        "by_answerability": by_answerability,
        "by_question_type": by_qtype,
        "unanswerable_detection": {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": prec,
            "recall": rec,
            "f1": f1,
        },
    }

    return metrics


def run_deterministic(root, job):
    root = Path(root)
    rows = load_manifest(root)

    pred_map = {r["image_name"]: job["prediction"] for r in rows}
    eval_rows = evaluate_rows(rows, job, pred_map)
    metrics = compute_metrics(eval_rows, job)

    save_job_outputs(root, job, eval_rows, metrics)


def run_blip(root, job, args):
    root = Path(root)
    rows = load_manifest(root)

    if args.max_samples and args.max_samples > 0:
        rows = rows[:args.max_samples]

    exp = root / "EXPERIMENTS_VIZWIZ_AUX"
    job_dir = exp / "jobs" / job["job_id"]
    job_dir.mkdir(parents=True, exist_ok=True)

    pred_jsonl = job_dir / "predictions_raw.jsonl"
    done_path = job_dir / "done.json"

    if done_path.exists() and not args.force:
        log(f"[SKIP DONE] {job['job_id']}")
        return

    if args.device == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() and args.gpu != "cpu" else "cpu")
    elif args.device == "cuda":
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")

    processor, model = load_blip(job["model"], device)

    done_names = set()
    if args.resume and pred_jsonl.exists():
        with pred_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    done_names.add(rec["image_name"])
                except Exception:
                    pass

    pending = [r for r in rows if r["image_name"] not in done_names]

    log("=" * 80)
    log(f"[RUN BLIP] {job['job_id']}")
    log(f"model={job['model']}")
    log(f"prompt_mode={job['prompt_mode']}")
    log(f"device={device}")
    log(f"total={len(rows)} done={len(done_names)} pending={len(pending)}")
    log("=" * 80)

    mode = "a" if args.resume and pred_jsonl.exists() else "w"

    with pred_jsonl.open(mode, encoding="utf-8") as fout:
        for start in tqdm(range(0, len(pending), args.batch), desc=job["job_id"]):
            chunk = pending[start:start + args.batch]

            images = []
            questions = []
            metas = []

            for r in chunk:
                try:
                    img = Image.open(r["image"]).convert("RGB")
                except Exception as e:
                    log(f"[WARN] cannot open {r['image']}: {e}")
                    continue

                q_prompt = make_prompt(r["question"], job["prompt_mode"])
                images.append(img)
                questions.append(q_prompt)
                metas.append((r, q_prompt))

            if not images:
                continue

            try:
                preds = run_blip_batch(
                    processor=processor,
                    model=model,
                    images=images,
                    questions=questions,
                    device=device,
                    max_new_tokens=args.max_new_tokens,
                )
            except RuntimeError as e:
                if "out of memory" in str(e).lower() and device.type == "cuda":
                    log("[WARN] CUDA OOM, retrying this batch on CPU")
                    torch.cuda.empty_cache()
                    model.to("cpu")
                    preds = run_blip_batch(
                        processor=processor,
                        model=model,
                        images=images,
                        questions=questions,
                        device=torch.device("cpu"),
                        max_new_tokens=args.max_new_tokens,
                    )
                    model.to(device)
                else:
                    raise

            for (r, q_prompt), pred in zip(metas, preds):
                rec = {
                    "image": r["image"],
                    "image_name": r["image_name"],
                    "question": r["question"],
                    "prompt": q_prompt,
                    "prediction": pred,
                    "timestamp": time.time(),
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()

    # Load predictions.
    pred_map = {}
    with pred_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            pred_map[rec["image_name"]] = rec["prediction"]

    # Fill any missing with unanswerable.
    for r in rows:
        pred_map.setdefault(r["image_name"], "unanswerable")

    eval_rows = evaluate_rows(rows, job, pred_map)
    metrics = compute_metrics(eval_rows, job)

    save_job_outputs(root, job, eval_rows, metrics)


def save_job_outputs(root, job, eval_rows, metrics):
    root = Path(root)
    exp = root / "EXPERIMENTS_VIZWIZ_AUX"
    job_dir = exp / "jobs" / job["job_id"]
    job_dir.mkdir(parents=True, exist_ok=True)

    write_json(job_dir / "job.json", job)
    write_json(job_dir / "metrics.json", metrics)
    write_json(job_dir / "predictions.json", eval_rows)

    csv_rows = []
    for r in eval_rows:
        csv_rows.append({
            "image": r["image"],
            "image_name": r["image_name"],
            "question": r["question"],
            "prediction": r["prediction"],
            "prediction_norm": r["prediction_norm"],
            "answers": " | ".join(map(str, r["answers"])),
            "answers_norm": " | ".join(map(str, r["answers_norm"])),
            "answerable": r["answerable"],
            "gt_unanswerable": r["gt_unanswerable"],
            "pred_unanswerable": r["pred_unanswerable"],
            "question_type": r["question_type"],
            "soft_accuracy": r["soft_accuracy"],
            "relaxed_accuracy": r["relaxed_accuracy"],
        })

    write_csv(
        job_dir / "predictions.csv",
        csv_rows,
        [
            "image", "image_name", "question", "prediction", "prediction_norm",
            "answers", "answers_norm", "answerable", "gt_unanswerable",
            "pred_unanswerable", "question_type", "soft_accuracy", "relaxed_accuracy"
        ],
    )

    write_json(job_dir / "done.json", {"done": True, "time": now()})

    failed = job_dir / "failed.json"
    if failed.exists():
        failed.unlink()

    log("=" * 80)
    log("[JOB DONE]")
    log(job["job_id"])
    log(json.dumps(metrics["overall"], indent=2, ensure_ascii=False))
    log("=" * 80)


def run_job(root, job_id, args):
    root = Path(root)
    job = get_job(root, job_id)
    job_dir = root / "EXPERIMENTS_VIZWIZ_AUX" / "jobs" / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    try:
        if job["kind"] == "deterministic":
            run_deterministic(root, job)
        elif job["kind"] == "blip":
            run_blip(root, job, args)
        else:
            raise ValueError(job["kind"])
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
# Aggregate
# =============================================================================

def aggregate(root):
    root = Path(root)
    exp = root / "EXPERIMENTS_VIZWIZ_AUX"
    res = root / "RESULTS_VIZWIZ_AUX"
    res.mkdir(parents=True, exist_ok=True)

    jobs = read_json(exp / "jobs.json", default=build_jobs())

    rows = []
    missing = []
    failed = []

    for j in jobs:
        job_dir = exp / "jobs" / j["job_id"]
        mpath = job_dir / "metrics.json"

        if mpath.exists():
            m = read_json(mpath)
            o = m["overall"]
            u = m["unanswerable_detection"]

            row = {
                "job_id": m["job_id"],
                "group": m["group"],
                "method": m["method"],
                "kind": m["kind"],
                "n": o["n"],
                "soft_accuracy": o["soft_accuracy"],
                "relaxed_accuracy": o["relaxed_accuracy"],
                "gt_unanswerable_rate": o["gt_unanswerable_rate"],
                "pred_unanswerable_rate": o["pred_unanswerable_rate"],
                "unanswerable_precision": u["precision"],
                "unanswerable_recall": u["recall"],
                "unanswerable_f1": u["f1"],
            }

            # Question types.
            for qtype, qm in m["by_question_type"].items():
                row[f"{qtype}_n"] = qm["n"]
                row[f"{qtype}_soft_accuracy"] = qm["soft_accuracy"]
                row[f"{qtype}_relaxed_accuracy"] = qm["relaxed_accuracy"]
                row[f"{qtype}_pred_unanswerable_rate"] = qm["pred_unanswerable_rate"]

            rows.append(row)

        elif (job_dir / "failed.json").exists():
            failed.append(j["job_id"])
        else:
            missing.append(j["job_id"])

    qtypes = sorted({
        key.replace("_soft_accuracy", "")
        for r in rows
        for key in r.keys()
        if key.endswith("_soft_accuracy") and key not in {"soft_accuracy"}
    })

    cols = [
        "job_id", "group", "method", "kind", "n",
        "soft_accuracy", "relaxed_accuracy",
        "gt_unanswerable_rate", "pred_unanswerable_rate",
        "unanswerable_precision", "unanswerable_recall", "unanswerable_f1",
    ]

    for q in qtypes:
        cols += [
            f"{q}_n",
            f"{q}_soft_accuracy",
            f"{q}_relaxed_accuracy",
            f"{q}_pred_unanswerable_rate",
        ]

    write_csv(res / "vizwiz_aux_results.csv", rows, cols)

    # Best rows by soft acc and relaxed acc.
    best_soft = max(rows, key=lambda r: float(r["soft_accuracy"])) if rows else {}
    best_relaxed = max(rows, key=lambda r: float(r["relaxed_accuracy"])) if rows else {}

    write_json(res / "best_soft_accuracy.json", best_soft)
    write_json(res / "best_relaxed_accuracy.json", best_relaxed)

    md = []
    md.append("# VizWiz Auxiliary VQA Results\n")
    md.append(f"- Created: `{now()}`")
    md.append(f"- Finished runs: `{len(rows)}/4`")
    md.append(f"- Missing: `{len(missing)}`")
    md.append(f"- Failed: `{len(failed)}`")
    md.append("")
    md.append("## Main table")
    md.append("")
    md.append("| ID | Method | Soft Acc ↑ | Relaxed Acc ↑ | Pred Unans | Unans F1 | OCR Soft | Nav Soft |")
    md.append("|---|---|---:|---:|---:|---:|---:|---:|")

    order = [
        "VZ0_deterministic_unanswerable",
        "VZ1_blip_vqa_base_raw",
        "VZ2_blip_vqa_base_abstain",
        "VZ3_blip_vqa_base_assistive",
    ]

    row_map = {r["job_id"]: r for r in rows}

    def fmt(x):
        if x is None or x == "":
            return ""
        return f"{float(x):.4f}"

    for jid in order:
        if jid not in row_map:
            continue
        r = row_map[jid]
        md.append(
            f"| {jid} | {r['method']} | "
            f"{fmt(r.get('soft_accuracy'))} | "
            f"{fmt(r.get('relaxed_accuracy'))} | "
            f"{fmt(r.get('pred_unanswerable_rate'))} | "
            f"{fmt(r.get('unanswerable_f1'))} | "
            f"{fmt(r.get('ocr_reading_soft_accuracy'))} | "
            f"{fmt(r.get('navigation_proxy_soft_accuracy'))} |"
        )

    md.append("")
    md.append("## By question type")
    md.append("")
    md.append("| Method | generic soft | OCR soft | navigation soft | other soft |")
    md.append("|---|---:|---:|---:|---:|")

    for jid in order:
        if jid not in row_map:
            continue
        r = row_map[jid]
        md.append(
            f"| {r['method']} | "
            f"{fmt(r.get('generic_visual_soft_accuracy'))} | "
            f"{fmt(r.get('ocr_reading_soft_accuracy'))} | "
            f"{fmt(r.get('navigation_proxy_soft_accuracy'))} | "
            f"{fmt(r.get('other_soft_accuracy'))} |"
        )

    md.append("")
    md.append("## Best")
    md.append("")
    if best_soft:
        md.append(f"- Best soft accuracy: `{best_soft['method']}` = `{float(best_soft['soft_accuracy']):.4f}`")
    if best_relaxed:
        md.append(f"- Best relaxed accuracy: `{best_relaxed['method']}` = `{float(best_relaxed['relaxed_accuracy']):.4f}`")

    if missing:
        md.append("")
        md.append("## Missing")
        for x in missing:
            md.append(f"- `{x}`")

    if failed:
        md.append("")
        md.append("## Failed")
        for x in failed:
            md.append(f"- `{x}`")

    (res / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    log("=" * 80)
    log("[AGGREGATE DONE]")
    log(f"summary: {res / 'summary.md'}")
    log(f"csv: {res / 'vizwiz_aux_results.csv'}")
    log("=" * 80)
    log((res / "summary.md").read_text(encoding="utf-8"))


# =============================================================================
# Launch / status
# =============================================================================

def launch(root, args):
    root = Path(root)
    exp = root / "EXPERIMENTS_VIZWIZ_AUX"
    logs = exp / "logs"
    logs.mkdir(parents=True, exist_ok=True)

    if not (exp / "jobs.json").exists():
        make_jobs(root)

    jobs = read_json(exp / "jobs.json")

    for j in jobs:
        job_dir = exp / "jobs" / j["job_id"]
        done = job_dir / "done.json"

        if done.exists() and not args.force:
            log(f"[SKIP DONE] {j['job_id']}")
            continue

        log_file = logs / f"{j['job_id']}.log"

        cmd = [
            sys_executable(),
            str(Path(__file__).resolve()),
            "run-job",
            "--root", str(root),
            "--job-id", j["job_id"],
            "--batch", str(args.batch),
            "--max-new-tokens", str(args.max_new_tokens),
            "--device", args.device,
            "--gpu", args.gpu,
            "--max-samples", str(args.max_samples),
        ]

        if args.resume:
            cmd.append("--resume")
        if args.force:
            cmd.append("--force")

        env = os.environ.copy()
        if args.gpu == "cpu":
            env["CUDA_VISIBLE_DEVICES"] = ""

        log("=" * 80)
        log(f"[LAUNCH] {j['job_id']}")
        log(f"log={log_file}")
        log("=" * 80)

        with log_file.open("w", encoding="utf-8") as f:
            p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
            ret = p.wait()

        log(f"[FINISHED] {j['job_id']} ret={ret}")

        if ret != 0:
            log(f"[ERROR] job failed: {j['job_id']}")
            log(f"see log: {log_file}")
            break


def sys_executable():
    import sys
    return sys.executable


def status(root):
    root = Path(root)
    exp = root / "EXPERIMENTS_VIZWIZ_AUX"

    jobs = read_json(exp / "jobs.json", default=build_jobs())

    done, failed, missing = [], [], []

    for j in jobs:
        d = exp / "jobs" / j["job_id"]
        if (d / "done.json").exists():
            done.append(j["job_id"])
        elif (d / "failed.json").exists():
            failed.append(j["job_id"])
        else:
            missing.append(j["job_id"])

    log("=" * 80)
    log("[VIZWIZ AUX STATUS]")
    log(f"done={len(done)} failed={len(failed)} missing={len(missing)} total={len(jobs)}")
    log("=" * 80)

    if done:
        log("\nDONE:")
        for x in done:
            log(f"  {x}")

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
    exp = root / "EXPERIMENTS_VIZWIZ_AUX"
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

    def common(p):
        p.add_argument("--root", default=str(ROOT_DEFAULT))

    p = sub.add_parser("prepare")
    common(p)

    p = sub.add_parser("make-jobs")
    common(p)

    p = sub.add_parser("run-job")
    common(p)
    p.add_argument("--job-id", required=True)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--max-new-tokens", type=int, default=12)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--gpu", default="0")
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--force", action="store_true")

    p = sub.add_parser("launch")
    common(p)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--max-new-tokens", type=int, default=12)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--gpu", default="0")
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--force", action="store_true")

    p = sub.add_parser("aggregate")
    common(p)

    p = sub.add_parser("status")
    common(p)

    p = sub.add_parser("reset-failed")
    common(p)

    p = sub.add_parser("all")
    common(p)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--max-new-tokens", type=int, default=12)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--gpu", default="0")
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--force", action="store_true")

    return ap


def main():
    args = build_parser().parse_args()
    root = Path(args.root)

    if args.cmd == "prepare":
        build_manifest(root)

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
        build_manifest(root)
        make_jobs(root)
        launch(root, args)
        aggregate(root)
        status(root)

    else:
        raise ValueError(args.cmd)


if __name__ == "__main__":
    main()
