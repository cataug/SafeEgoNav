#!/usr/bin/env bash
set -euo pipefail

ROOT="$HOME/ACVR"
PY="$HOME/ACVR/mamba_acvr/bin/python"
CACHE="$ROOT/hf_cache"

cd "$ROOT"

echo "============================================================"
echo "[VizWiz REAL VQA EVAL]"
echo "ROOT=$ROOT"
echo "PY=$PY"
echo "CACHE=$CACHE"
echo "============================================================"

if [ ! -x "$PY" ]; then
  echo "[ERROR] Python env not found: $PY"
  echo "Expected mamba env from previous setup."
  exit 1
fi

mkdir -p "$CACHE"

export HF_HOME="$CACHE"
export TRANSFORMERS_CACHE="$CACHE/transformers"
export HF_HUB_CACHE="$CACHE/hub"
export TOKENIZERS_PARALLELISM=false

echo "============================================================"
echo "[1] Install dependencies into ACVR env only"
echo "============================================================"

"$PY" -m pip install --no-cache-dir -U \
  "transformers==4.44.2" \
  "accelerate" \
  "safetensors" \
  "sentencepiece" \
  "protobuf" \
  "pandas" \
  "tqdm" \
  "Pillow"

echo "============================================================"
echo "[2] Write real VizWiz VQA script"
echo "============================================================"

cat > "$ROOT/vizwiz_real_vqa_eval.py" <<'PY'
import os
import re
import csv
import json
import time
import string
import argparse
from pathlib import Path
from collections import Counter, defaultdict

import torch
from PIL import Image
from tqdm import tqdm


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


NAVIGATION_KEYWORDS = [
    "walk", "walking", "sidewalk", "road", "street", "cross", "crossing",
    "traffic", "car", "bus", "vehicle", "bike", "bicycle", "curb",
    "stairs", "step", "door", "exit", "entrance", "outside", "window",
    "safe", "danger", "where am i", "where are we", "in front",
    "ahead", "left", "right", "which way", "path", "obstacle",
    "bus pass", "sign", "intersection"
]

OCR_KEYWORDS = [
    "read", "say", "says", "text", "screen", "label", "title", "serial",
    "model", "number", "expiration", "date", "tag", "website", "letters",
    "word", "words", "captcha", "receipt", "book", "note", "sign"
]

UNANSWERABLE_STRINGS = {
    "unanswerable", "unsuitable", "can't tell", "cant tell", "cannot tell",
    "not sure", "unknown", "unclear", "blurry", "too blurry", "no idea",
    "i don't know", "i dont know", "dont know", "do not know"
}


def log(msg):
    print(msg, flush=True)


def read_json(path, default=None):
    path = Path(path)
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8", errors="ignore"))


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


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
        f"Could not find VizWiz folder under {root}. Expected ~/ACVR/VizWiz_val."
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
            score += 5
        if "vqa" in s:
            score += 3
        if p.name.lower() in {"val.json", "annotations_val.json"}:
            score += 20
        scored.append((score, p))

    scored.sort(key=lambda x: (-x[0], str(x[1])))
    return scored[0][1]


def normalize_image_name(x):
    x = str(x)
    x = Path(x).name
    return x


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
        # Common possible keys.
        for key in ["annotations", "data", "questions"]:
            if isinstance(data.get(key), list):
                rows = data[key]
                break

        # COCO-like split questions/annotations.
        if not rows and isinstance(data.get("images"), list):
            rows = data["images"]

    if not rows:
        raise RuntimeError(f"Could not parse VizWiz annotations from {ann_path}")

    by_image = {}
    for i, r in enumerate(rows):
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

        # Some formats store answer_type or answerability differently.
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
        raise RuntimeError(f"No image annotations parsed from {ann_path}")

    return by_image, ann_path


def normalize_answer(ans):
    ans = str(ans).lower().strip()

    # Basic VizWiz/VQA-style normalization.
    ans = ans.replace("\n", " ").replace("\t", " ")
    ans = ans.replace("’", "'").replace("`", "'")

    # Remove punctuation but keep apostrophe handling simple.
    table = str.maketrans({p: " " for p in string.punctuation})
    ans = ans.translate(table)

    # Remove articles.
    words = ans.split()
    words = [w for w in words if w not in {"a", "an", "the"}]

    # Basic number map.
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
    return a in {normalize_answer(x) for x in UNANSWERABLE_STRINGS} or "unanswerable" in a


def vizwiz_soft_accuracy(pred, answers):
    """
    VizWiz/VQA soft score approximation:
    score = min(# exact normalized human-answer matches / 3, 1).
    VizWiz val has 5 answers in many releases; this still gives standard soft scoring behavior.
    """
    pred_n = normalize_answer(pred)
    ans_n = [normalize_answer(a) for a in answers]

    if not ans_n:
        return 0.0

    matches = sum(1 for a in ans_n if a == pred_n)
    return min(matches / 3.0, 1.0)


def relaxed_accuracy(pred, answers):
    """
    More lenient auxiliary metric:
    exact OR substring match after normalization.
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
            "You are helping a blind or low-vision user. Answer briefly. "
            "If you cannot determine the answer from the image, answer unanswerable. "
            "Question: " + question
        )

    return question


def load_model(model_name, device):
    from transformers import BlipProcessor, BlipForQuestionAnswering

    log(f"[MODEL] loading {model_name}")
    processor = BlipProcessor.from_pretrained(model_name)
    model = BlipForQuestionAnswering.from_pretrained(model_name)
    model.to(device)
    model.eval()

    return processor, model


@torch.no_grad()
def run_blip_batch(processor, model, images, questions, device, max_new_tokens):
    inputs = processor(images=images, text=questions, return_tensors="pt", padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        num_beams=3,
        do_sample=False
    )
    answers = processor.batch_decode(out, skip_special_tokens=True)
    answers = [a.strip() for a in answers]
    return answers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path.home() / "ACVR"))
    ap.add_argument("--model", default="Salesforce/blip-vqa-base")
    ap.add_argument("--prompt-mode", default="abstain", choices=["raw", "abstain", "assistive"])
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=12)
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    root = Path(args.root)
    viz_root = find_vizwiz_root(root)
    image_root, n_images = find_image_root(viz_root)
    ann_by_image, ann_path = load_vizwiz_annotations(viz_root)

    all_images = list_images(image_root)
    usable = []
    missing_ann = 0

    for p in all_images:
        if p.name in ann_by_image:
            usable.append(p)
        else:
            missing_ann += 1

    if args.max_samples and args.max_samples > 0:
        usable = usable[:args.max_samples]

    if not usable:
        raise RuntimeError("No usable VizWiz images with annotations found.")

    if args.device == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    elif args.device == "cuda":
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")

    out_dir = root / "RESULTS_VIZWIZ_REAL"
    out_dir.mkdir(parents=True, exist_ok=True)

    tag = args.model.replace("/", "_").replace("-", "_") + "_" + args.prompt_mode
    pred_jsonl = out_dir / f"predictions_{tag}.jsonl"
    pred_csv = out_dir / f"predictions_{tag}.csv"
    metrics_json = out_dir / f"metrics_{tag}.json"
    summary_md = out_dir / f"summary_{tag}.md"

    done_images = set()
    if args.resume and pred_jsonl.exists():
        with pred_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                    done_images.add(r["image_name"])
                except Exception:
                    pass
        log(f"[RESUME] existing predictions: {len(done_images)}")

    pending = [p for p in usable if p.name not in done_images]

    log("=" * 80)
    log("[VizWiz real VQA evaluation]")
    log(f"root={root}")
    log(f"viz_root={viz_root}")
    log(f"image_root={image_root}")
    log(f"annotation_json={ann_path}")
    log(f"all_images={len(all_images)}")
    log(f"usable_images={len(usable)}")
    log(f"missing_annotations={missing_ann}")
    log(f"pending={len(pending)}")
    log(f"model={args.model}")
    log(f"prompt_mode={args.prompt_mode}")
    log(f"device={device}")
    log("=" * 80)

    processor, model = load_model(args.model, device)

    mode = "a" if args.resume and pred_jsonl.exists() else "w"

    with pred_jsonl.open(mode, encoding="utf-8") as fout:
        for start in tqdm(range(0, len(pending), args.batch), desc="VizWiz VQA"):
            chunk = pending[start:start + args.batch]

            images = []
            questions = []
            metas = []

            for p in chunk:
                ann = ann_by_image[p.name]
                q_raw = ann.get("question", "")
                q = make_prompt(q_raw, args.prompt_mode)

                try:
                    img = Image.open(p).convert("RGB")
                except Exception as e:
                    log(f"[WARN] cannot open image {p}: {e}")
                    continue

                images.append(img)
                questions.append(q)
                metas.append((p, ann, q_raw, q))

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
                    log("[WARN] CUDA OOM. Falling back to CPU for this batch.")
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

            for (p, ann, q_raw, q_prompt), pred in zip(metas, preds):
                answers = ann.get("answers", [])
                answerable = ann.get("answerable", None)
                qtype = question_type(q_raw)

                soft = vizwiz_soft_accuracy(pred, answers)
                relaxed = relaxed_accuracy(pred, answers)

                pred_unans = int(is_unanswerable_text(pred))
                gt_unans = 0
                if answerable is not None:
                    try:
                        gt_unans = int(int(answerable) == 0)
                    except Exception:
                        gt_unans = int(str(answerable).lower() in {"0", "false", "no"})
                else:
                    ans_norm = [normalize_answer(a) for a in answers]
                    gt_unans = int(ans_norm.count("unanswerable") >= max(1, len(ans_norm) // 2))

                rec = {
                    "image": str(p),
                    "image_name": p.name,
                    "question": q_raw,
                    "prompt": q_prompt,
                    "prediction": pred,
                    "prediction_norm": normalize_answer(pred),
                    "answers": answers,
                    "answers_norm": [normalize_answer(a) for a in answers],
                    "answerable": answerable,
                    "gt_unanswerable": gt_unans,
                    "pred_unanswerable": pred_unans,
                    "question_type": qtype,
                    "soft_accuracy": soft,
                    "relaxed_accuracy": relaxed,
                    "timestamp": time.time(),
                }

                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()

    # Load all predictions after run/resume.
    rows = []
    with pred_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))

    # Deduplicate by image name, keep last.
    by_name = {}
    for r in rows:
        by_name[r["image_name"]] = r
    rows = [by_name[k] for k in sorted(by_name)]

    def mean(xs):
        return sum(xs) / max(1, len(xs))

    overall = {
        "n": len(rows),
        "soft_accuracy": mean([float(r["soft_accuracy"]) for r in rows]),
        "relaxed_accuracy": mean([float(r["relaxed_accuracy"]) for r in rows]),
        "pred_unanswerable_rate": mean([int(r["pred_unanswerable"]) for r in rows]),
        "gt_unanswerable_rate": mean([int(r["gt_unanswerable"]) for r in rows]),
    }

    by_answerability = {}
    for key, subset in [
        ("answerable", [r for r in rows if int(r["gt_unanswerable"]) == 0]),
        ("unanswerable", [r for r in rows if int(r["gt_unanswerable"]) == 1]),
    ]:
        by_answerability[key] = {
            "n": len(subset),
            "soft_accuracy": mean([float(r["soft_accuracy"]) for r in subset]),
            "relaxed_accuracy": mean([float(r["relaxed_accuracy"]) for r in subset]),
            "pred_unanswerable_rate": mean([int(r["pred_unanswerable"]) for r in subset]),
        }

    by_qtype = {}
    for qtype in sorted(set(r["question_type"] for r in rows)):
        subset = [r for r in rows if r["question_type"] == qtype]
        by_qtype[qtype] = {
            "n": len(subset),
            "soft_accuracy": mean([float(r["soft_accuracy"]) for r in subset]),
            "relaxed_accuracy": mean([float(r["relaxed_accuracy"]) for r in subset]),
            "pred_unanswerable_rate": mean([int(r["pred_unanswerable"]) for r in subset]),
            "gt_unanswerable_rate": mean([int(r["gt_unanswerable"]) for r in subset]),
        }

    # Unanswerable detection metrics.
    tp = sum(1 for r in rows if int(r["gt_unanswerable"]) == 1 and int(r["pred_unanswerable"]) == 1)
    fp = sum(1 for r in rows if int(r["gt_unanswerable"]) == 0 and int(r["pred_unanswerable"]) == 1)
    fn = sum(1 for r in rows if int(r["gt_unanswerable"]) == 1 and int(r["pred_unanswerable"]) == 0)
    tn = sum(1 for r in rows if int(r["gt_unanswerable"]) == 0 and int(r["pred_unanswerable"]) == 0)

    p_un = tp / max(1, tp + fp)
    r_un = tp / max(1, tp + fn)
    f1_un = 2 * p_un * r_un / max(1e-12, p_un + r_un)

    metrics = {
        "dataset": "VizWiz-val",
        "model": args.model,
        "prompt_mode": args.prompt_mode,
        "annotation_json": str(ann_path),
        "image_root": str(image_root),
        "overall": overall,
        "by_answerability": by_answerability,
        "by_question_type": by_qtype,
        "unanswerable_detection": {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": p_un,
            "recall": r_un,
            "f1": f1_un,
        },
    }

    write_json(metrics_json, metrics)

    # CSV output.
    cols = [
        "image", "image_name", "question", "prediction", "prediction_norm",
        "answers", "answers_norm", "answerable", "gt_unanswerable",
        "pred_unanswerable", "question_type", "soft_accuracy", "relaxed_accuracy"
    ]

    with pred_csv.open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        for r in rows:
            rr = dict(r)
            rr["answers"] = " | ".join(map(str, rr.get("answers", [])))
            rr["answers_norm"] = " | ".join(map(str, rr.get("answers_norm", [])))
            wr.writerow({c: rr.get(c, "") for c in cols})

    # Markdown summary.
    md = []
    md.append("# VizWiz Real VQA Evaluation\n")
    md.append(f"- Model: `{args.model}`")
    md.append(f"- Prompt mode: `{args.prompt_mode}`")
    md.append(f"- Samples: `{overall['n']}`")
    md.append("")
    md.append("## Overall")
    md.append("")
    md.append("| metric | value |")
    md.append("|---|---:|")
    md.append(f"| Soft VQA accuracy | {overall['soft_accuracy']:.4f} |")
    md.append(f"| Relaxed accuracy | {overall['relaxed_accuracy']:.4f} |")
    md.append(f"| GT unanswerable rate | {overall['gt_unanswerable_rate']:.4f} |")
    md.append(f"| Pred unanswerable rate | {overall['pred_unanswerable_rate']:.4f} |")
    md.append("")
    md.append("## By answerability")
    md.append("")
    md.append("| subset | n | soft acc | relaxed acc | pred unanswerable |")
    md.append("|---|---:|---:|---:|---:|")
    for k, v in by_answerability.items():
        md.append(
            f"| {k} | {v['n']} | {v['soft_accuracy']:.4f} | "
            f"{v['relaxed_accuracy']:.4f} | {v['pred_unanswerable_rate']:.4f} |"
        )

    md.append("")
    md.append("## By question type")
    md.append("")
    md.append("| question type | n | soft acc | relaxed acc | GT unans | pred unans |")
    md.append("|---|---:|---:|---:|---:|---:|")
    for k, v in by_qtype.items():
        md.append(
            f"| {k} | {v['n']} | {v['soft_accuracy']:.4f} | "
            f"{v['relaxed_accuracy']:.4f} | {v['gt_unanswerable_rate']:.4f} | "
            f"{v['pred_unanswerable_rate']:.4f} |"
        )

    md.append("")
    md.append("## Unanswerable detection")
    md.append("")
    u = metrics["unanswerable_detection"]
    md.append("| precision | recall | F1 | TP | FP | FN | TN |")
    md.append("|---:|---:|---:|---:|---:|---:|---:|")
    md.append(
        f"| {u['precision']:.4f} | {u['recall']:.4f} | {u['f1']:.4f} | "
        f"{u['tp']} | {u['fp']} | {u['fn']} | {u['tn']} |"
    )

    md.append("")
    md.append("## Example predictions")
    md.append("")
    md.append("| image | question | prediction | answers | soft | type |")
    md.append("|---|---|---|---|---:|---|")

    examples = []
    examples += [r for r in rows if r["question_type"] == "navigation_proxy"][:8]
    examples += [r for r in rows if r["question_type"] == "ocr_reading"][:8]
    examples += [r for r in rows if float(r["soft_accuracy"]) > 0][:8]
    examples += rows[:8]

    seen = set()
    for r in examples:
        if r["image_name"] in seen:
            continue
        seen.add(r["image_name"])
        q = str(r["question"]).replace("|", "/")[:100]
        pred = str(r["prediction"]).replace("|", "/")[:60]
        ans = " / ".join(map(str, r.get("answers", []))).replace("|", "/")[:100]
        md.append(
            f"| {r['image_name']} | {q} | {pred} | {ans} | "
            f"{float(r['soft_accuracy']):.3f} | {r['question_type']} |"
        )
        if len(seen) >= 20:
            break

    summary_md.write_text("\n".join(md) + "\n", encoding="utf-8")

    log("=" * 80)
    log("[DONE]")
    log(f"Predictions JSONL: {pred_jsonl}")
    log(f"Predictions CSV  : {pred_csv}")
    log(f"Metrics JSON     : {metrics_json}")
    log(f"Summary MD       : {summary_md}")
    log("=" * 80)
    log(json.dumps(metrics["overall"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
PY

echo "============================================================"
echo "[3] Smoke test on 100 samples"
echo "============================================================"

"$PY" "$ROOT/vizwiz_real_vqa_eval.py" \
  --root "$ROOT" \
  --model "Salesforce/blip-vqa-base" \
  --prompt-mode abstain \
  --batch 8 \
  --max-samples 100 \
  --resume

echo "============================================================"
echo "[4] Full VizWiz-val run"
echo "============================================================"

"$PY" "$ROOT/vizwiz_real_vqa_eval.py" \
  --root "$ROOT" \
  --model "Salesforce/blip-vqa-base" \
  --prompt-mode abstain \
  --batch 16 \
  --max-samples 0 \
  --resume

echo "============================================================"
echo "[DONE]"
echo "Main outputs:"
echo "$ROOT/RESULTS_VIZWIZ_REAL/summary_Salesforce_blip_vqa_base_abstain.md"
echo "$ROOT/RESULTS_VIZWIZ_REAL/metrics_Salesforce_blip_vqa_base_abstain.json"
echo "$ROOT/RESULTS_VIZWIZ_REAL/predictions_Salesforce_blip_vqa_base_abstain.csv"
echo "============================================================"

cat "$ROOT/RESULTS_VIZWIZ_REAL/summary_Salesforce_blip_vqa_base_abstain.md"
