# VizWiz Auxiliary VQA Results

- Created: `2026-06-13 06:48:31`
- Finished runs: `4/4`
- Missing: `0`
- Failed: `0`

## Main table

| ID | Method | Soft Acc ↑ | Relaxed Acc ↑ | Pred Unans | Unans F1 | OCR Soft | Nav Soft |
|---|---|---:|---:|---:|---:|---:|---:|
| VZ0_deterministic_unanswerable | Always unanswerable | 0.5352 | 0.6339 | 1.0000 | 0.4856 | 0.6993 | 0.6496 |
| VZ1_blip_vqa_base_raw | BLIP-VQA-base raw prompt | 0.1808 | 0.3003 | 0.0590 | 0.1720 | 0.1137 | 0.1418 |
| VZ2_blip_vqa_base_abstain | BLIP-VQA-base abstain prompt | 0.0458 | 0.0785 | 0.3320 | 0.4108 | 0.0634 | 0.0695 |
| VZ3_blip_vqa_base_assistive | BLIP-VQA-base assistive prompt | 0.0509 | 0.0836 | 0.2098 | 0.3169 | 0.0670 | 0.0894 |

## By question type

| Method | generic soft | OCR soft | navigation soft | other soft |
|---|---:|---:|---:|---:|
| Always unanswerable | 0.3866 | 0.6993 | 0.6496 | 0.5423 |
| BLIP-VQA-base raw prompt | 0.2511 | 0.1137 | 0.1418 | 0.1701 |
| BLIP-VQA-base abstain prompt | 0.0053 | 0.0634 | 0.0695 | 0.0625 |
| BLIP-VQA-base assistive prompt | 0.0117 | 0.0670 | 0.0894 | 0.0658 |

## Best

- Best soft accuracy: `Always unanswerable` = `0.5352`
- Best relaxed accuracy: `Always unanswerable` = `0.6339`
