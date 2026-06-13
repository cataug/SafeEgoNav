# SafeEgoNav

**SafeEgoNav** is a compact experimental framework for safety-oriented visual assistance in blind and low-vision navigation. The project studies whether weak segment-level accessibility annotations can be converted into usable safety signals for egocentric navigation support.

The repository contains the full experiment code, logs, metadata, generated results, and paper-ready visualizations for:

- **BLV Binary V3** — weakly supervised unsafe-scene detection on BLV-Road-Nav-Accessibility.
- **VizWiz Auxiliary VQA** — out-of-domain blind-user VQA stress testing on VizWiz-val.

Raw datasets, model checkpoints, environments, and HuggingFace caches are intentionally excluded from the repository.

---

## Core idea

Assistive navigation systems should not only describe a scene; they should also avoid missing unsafe situations. However, compact blind-navigation datasets often provide weak or segment-level annotations rather than dense frame-level hazard labels.

SafeEgoNav therefore reformulates weak accessibility annotations into a safety-first binary task:

```text
non-critical = safe + caution
unsafe       = hazard + blocked
````

The main evaluation focuses on the trade-off between:

* conventional classification quality;
* unsafe recall;
* unsafe miss rate;
* false alarm rate;
* safety-oriented operating points.

---

## Repository structure

```text
SafeEgoNav/
├── src/
│   ├── acvr_binary_v3_pipeline.py
│   ├── vizwiz_aux_pipeline.py
│   ├── acvr_weak_pipeline.py
│   ├── acvr_v2_risk_pipeline.py
│   ├── vizwiz_real_vqa_eval.py
│   └── acvr_vizwiz_eval.py
│
├── scripts/
│   ├── run_binary_v3_all.sh
│   ├── run_vizwiz_aux_all.sh
│   ├── run_acvr_weak.sh
│   ├── run_acvr_v2.sh
│   ├── run_vizwiz_vqa_real.sh
│   ├── run_vizwiz_generalization.sh
│   ├── check_acvr_downloads.sh
│   ├── download_acvr_public_only.sh
│   └── setup_and_run_acvr_mamba.sh
│
├── results/
│   ├── binary_v3/
│   ├── vizwiz_aux/
│   ├── legacy_weak_v2/
│   └── legacy_vizwiz_real/
│
├── figures/
│   ├── fig1_binary_safety_tradeoff.pdf
│   ├── fig2_binary_main_metrics_grouped.pdf
│   ├── fig3_binary_miss_vs_false_alarm.pdf
│   ├── fig4_binary_all_runs_scatter.pdf
│   ├── fig5_binary_selected_operating_points_heatmap.pdf
│   ├── fig6_binary_ablation_deltas.pdf
│   ├── fig7_vizwiz_main_vqa_metrics.pdf
│   ├── fig8_vizwiz_answerability_bias.pdf
│   ├── fig9_vizwiz_by_question_type.pdf
│   ├── fig10_vizwiz_answerability_breakdown.pdf
│   └── fig11_combined_dashboard.pdf
│
├── logs/
│   ├── binary_v3/
│   ├── vizwiz_aux/
│   ├── legacy_weak/
│   └── legacy_weak_v2/
│
├── experiment_metadata/
│   ├── binary_v3_jobs/
│   └── vizwiz_aux_jobs/
│
├── data_metadata/
│   ├── prepared_binary_v3/
│   ├── prepared_vizwiz_aux/
│   └── prepared_weak/
│
├── notebooks/
│   └── Visual.ipynb
│
├── docs/
│   └── STRUCTURE.md
│
├── requirements.txt
└── .gitignore
```

---

## Datasets

This repository does **not** include raw datasets.

The experiments expect the datasets to be available locally under a project root such as:

```text
~/ACVR/BLV-Road-Nav-Accessibility/
~/ACVR/VizWiz_val/
```

The repository only stores lightweight metadata:

```text
data_metadata/prepared_binary_v3/
data_metadata/prepared_vizwiz_aux/
data_metadata/prepared_weak/
```

These metadata files document the prepared splits, weak-label mapping, and dataset statistics used in the experiments.

---

## Main experiments

### 1. BLV Binary V3

The main experiment series evaluates weakly supervised binary unsafe-scene detection.

Task:

```text
non-critical vs unsafe
```

Total runs:

```text
32 runs
```

Experiment groups:

| Group                   | Configurations                                                                |
| ----------------------- | ----------------------------------------------------------------------------- |
| Deterministic baselines | majority non-critical, conservative unsafe                                    |
| Feature baselines       | frozen ResNet18, frozen EfficientNet-B0                                       |
| Fine-tuning baselines   | MobileNetV3, ResNet18                                                         |
| Main methods            | SafeEgoNav-Balanced, SafeEgoNav-Safety                                        |
| Ablations               | no focal loss, no balanced sampler, no safety calibration, no abstention gate |

Run command:

```bash
bash scripts/run_binary_v3_all.sh
```

Main outputs:

```text
results/binary_v3/summary.md
results/binary_v3/all_results.csv
results/binary_v3/method_summary.csv
results/binary_v3/best_overall.json
```

---

### 2. VizWiz Auxiliary VQA

VizWiz is used as an auxiliary blind-user VQA stress test, not as a navigation-risk benchmark. It does not provide safe/caution/hazard/blocked labels, so it is evaluated as a VQA task.

Total runs:

```text
4 runs
```

Experiment configurations:

| ID  | Method                         |
| --- | ------------------------------ |
| VZ0 | Always unanswerable            |
| VZ1 | BLIP-VQA-base raw prompt       |
| VZ2 | BLIP-VQA-base abstain prompt   |
| VZ3 | BLIP-VQA-base assistive prompt |

Run command:

```bash
bash scripts/run_vizwiz_aux_all.sh
```

Main outputs:

```text
results/vizwiz_aux/summary.md
results/vizwiz_aux/vizwiz_aux_results.csv
results/vizwiz_aux/best_soft_accuracy.json
results/vizwiz_aux/best_relaxed_accuracy.json
```

---

## Main BLV Binary V3 results

The strongest conventional baseline is the frozen EfficientNet-B0 linear probe, while SafeEgoNav-Safety shifts the operating point toward unsafe-scene recall.

| Method                          | Bal. Acc ↑ | Macro-F1 ↑ | Unsafe Recall ↑ | Unsafe Miss ↓ |    AUPRC ↑ | False Alarm ↓ |
| ------------------------------- | ---------: | ---------: | --------------: | ------------: | ---------: | ------------: |
| Majority non-critical           |     0.5000 |     0.3771 |          0.0000 |        1.0000 |     0.6459 |        0.0000 |
| Conservative unsafe             |     0.5000 |     0.2830 |          1.0000 |        0.0000 |     0.6459 |        1.0000 |
| Frozen ResNet18 + linear        |     0.5186 |     0.5114 |          0.3559 |        0.6441 |     0.4441 |        0.3186 |
| Frozen EfficientNet-B0 + linear | **0.5663** | **0.5624** |          0.3484 |        0.6516 | **0.5379** |        0.2157 |
| MobileNetV3 binary fine-tune    |     0.4485 |     0.4408 |          0.3283 |        0.6717 |     0.3663 |        0.4314 |
| ResNet18 binary fine-tune       |     0.4415 |     0.4265 |          0.2506 |        0.7494 |     0.3719 |        0.3676 |
| SafeEgoNav-Balanced             |     0.4213 |     0.3981 |          0.5288 |        0.4712 |     0.3732 |        0.6863 |
| SafeEgoNav-Safety               |     0.4966 |     0.4307 |      **0.6942** |    **0.3058** |     0.3990 |        0.7010 |

### Interpretation

The frozen EfficientNet-B0 baseline achieves the strongest average conventional classification scores. However, it detects only 34.84% of unsafe samples, corresponding to an unsafe miss rate of 65.16%.

SafeEgoNav-Safety shifts the model toward a safety-oriented operating point:

```text
Unsafe recall: 0.3484 → 0.6942
Unsafe miss:   0.6516 → 0.3058
```

This improvement comes with a higher false alarm rate, which is expected in a safety-first assistive navigation setting.

---

## Selected operating points

The best individual SafeEgoNav-Safety run provides a stronger balance between classification and safety than the average score alone suggests.

| Operating point               | Bal. Acc ↑ | Macro-F1 ↑ | Unsafe Recall ↑ | Unsafe Miss ↓ | AUPRC ↑ | False Alarm ↓ |
| ----------------------------- | ---------: | ---------: | --------------: | ------------: | ------: | ------------: |
| Frozen EfficientNet-B0 seed42 |     0.5837 |     0.5812 |          0.3684 |        0.6316 |  0.6068 |        0.2010 |
| SafeEgoNav-Safety seed44      | **0.5870** | **0.5836** |      **0.5564** |    **0.4436** |  0.4636 |        0.3824 |

This selected operating point increases unsafe recall while retaining competitive balanced accuracy and macro-F1.

---

## Ablation summary

The ablations show that removing safety-oriented components changes the balance between recall, false alarms, and conventional classification quality.

| Variant                | Bal. Acc ↑ | Macro-F1 ↑ | Unsafe Recall ↑ | Unsafe Miss ↓ | AUPRC ↑ | False Alarm ↓ |
| ---------------------- | ---------: | ---------: | --------------: | ------------: | ------: | ------------: |
| SafeEgoNav-Balanced    |     0.4213 |     0.3981 |          0.5288 |        0.4712 |  0.3732 |        0.6863 |
| w/o focal loss         |     0.4614 |     0.4378 |          0.3885 |        0.6115 |  0.3574 |        0.4657 |
| w/o balanced sampler   |     0.5161 |     0.4734 |          0.3509 |        0.6491 |  0.4400 |        0.3186 |
| w/o safety calibration |     0.4424 |     0.4276 |          0.3308 |        0.6692 |  0.3668 |        0.4461 |
| w/o abstention gate    |     0.4408 |     0.3767 |          0.6692 |        0.3308 |  0.3637 |        0.7876 |

The results show that lower unsafe miss can be achieved, but usually by accepting more conservative warnings.

---

## VizWiz Auxiliary VQA results

VizWiz is used to test off-the-shelf blind-user VQA behavior. It is not used as a navigation-risk benchmark.

| ID  | Method                         | Soft Acc ↑ | Relaxed Acc ↑ | Pred Unans |   Unans F1 |   OCR Soft |   Nav Soft |
| --- | ------------------------------ | ---------: | ------------: | ---------: | ---------: | ---------: | ---------: |
| VZ0 | Always unanswerable            | **0.5352** |    **0.6339** |     1.0000 | **0.4856** | **0.6993** | **0.6496** |
| VZ1 | BLIP-VQA-base raw prompt       |     0.1808 |        0.3003 |     0.0590 |     0.1720 |     0.1137 |     0.1418 |
| VZ2 | BLIP-VQA-base abstain prompt   |     0.0458 |        0.0785 |     0.3320 |     0.4108 |     0.0634 |     0.0695 |
| VZ3 | BLIP-VQA-base assistive prompt |     0.0509 |        0.0836 |     0.2098 |     0.3169 |     0.0670 |     0.0894 |

### Interpretation

The deterministic always-unanswerable baseline obtains the highest overall soft accuracy. This is not a useful assistive model; instead, it reveals a strong answerability bias in VizWiz-val. Overall VQA accuracy on VizWiz can be misleading unless answerable and unanswerable cases are analyzed separately.

The BLIP-VQA raw prompt performs better as an actual answering model, while abstain-style prompts improve caution but substantially reduce answer accuracy.

---

## Visualizations

Paper-ready visualizations are stored in:

```text
figures/
```

Recommended figures for a paper:

| Figure                                              | Purpose                                             |
| --------------------------------------------------- | --------------------------------------------------- |
| `fig1_binary_safety_tradeoff.pdf`                   | Main safety trade-off: unsafe recall vs false alarm |
| `fig2_binary_main_metrics_grouped.pdf`              | Main BLV metrics by method                          |
| `fig3_binary_miss_vs_false_alarm.pdf`               | Unsafe miss vs false alarm comparison               |
| `fig5_binary_selected_operating_points_heatmap.pdf` | Selected operating points                           |
| `fig7_vizwiz_main_vqa_metrics.pdf`                  | VizWiz auxiliary VQA metrics                        |
| `fig8_vizwiz_answerability_bias.pdf`                | VizWiz answerability bias                           |
| `fig11_combined_dashboard.pdf`                      | Combined experiment dashboard                       |

The notebook used to generate these figures is available at:

```text
notebooks/Visual.ipynb
```

---

## Installation

Create an environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The original experiments were run in a local environment under:

```text
~/ACVR/mamba_acvr/
```

That environment is not included in the repository.

---

## Reproducing the experiments

### 1. Prepare datasets externally

Place datasets outside the repository, for example:

```text
~/ACVR/BLV-Road-Nav-Accessibility/
~/ACVR/VizWiz_val/
```

### 2. Run BLV Binary V3

```bash
bash scripts/run_binary_v3_all.sh
```

This creates:

```text
EXPERIMENTS_BINARY_V3/
RESULTS_BINARY_V3/
prepared_binary_v3/
```

In the repository, only the final results, logs, and lightweight metadata are stored.

### 3. Run VizWiz auxiliary VQA experiments

```bash
bash scripts/run_vizwiz_aux_all.sh
```

This creates:

```text
EXPERIMENTS_VIZWIZ_AUX/
RESULTS_VIZWIZ_AUX/
prepared_vizwiz_aux/
```

### 4. Generate visuals

Open:

```text
notebooks/Visual.ipynb
```

or adapt the plotting code to read:

```text
results/binary_v3/
results/vizwiz_aux/
```

---

## Logs and metadata

Experiment logs are included under:

```text
logs/
```

Lightweight per-job metadata is included under:

```text
experiment_metadata/
```

These files make it possible to inspect individual runs without storing large checkpoints or raw predictions.

The repository excludes:

```text
raw datasets
model checkpoints
HuggingFace caches
Python environments
large experiment folders
```

---

## Main takeaway

SafeEgoNav does not claim state-of-the-art visual recognition accuracy. Instead, it demonstrates a safety-oriented weak-supervision protocol for assistive navigation.

The main finding is that safety calibration can substantially reduce missed unsafe scenes under noisy weak labels:

```text
Unsafe miss reduction:
0.6516 → 0.3058
```

This reduction comes with more conservative warnings, which is a meaningful and explicit trade-off in assistive navigation.


---

## License

License information is not specified yet.

````

Quick start

```bash id="snllxv"
cd ~/SafeEgoNav_repo
nano README.md
# вставить текст, сохранить
git add README.md
git commit -m "Add README"
git push
````

[1]: https://github.com/cataug/SafeEgoNav/tree/main "GitHub - cataug/SafeEgoNav · GitHub"
