# SafeEgoNav Binary V3 Results

- Created: `2026-06-13 07:46:45`
- Finished runs: `32/32`
- Missing: `0`
- Failed: `0`

## Method summary

| Method | Group | Runs | Bal. Acc ↑ | Macro-F1 ↑ | Unsafe Recall ↑ | Unsafe Miss ↓ | AUPRC ↑ | False Alarm ↓ | Abstain ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Majority non-critical | baseline | 1 | 0.5000 ± 0.0000 | 0.3771 ± 0.0000 | 0.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.6459 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| Conservative unsafe | baseline | 1 | 0.5000 ± 0.0000 | 0.2830 ± 0.0000 | 1.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.6459 ± 0.0000 | 1.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| Frozen ResNet18 + linear | baseline | 3 | 0.5186 ± 0.0533 | 0.5114 ± 0.0515 | 0.3559 ± 0.0897 | 0.6441 ± 0.0897 | 0.4441 ± 0.0795 | 0.3186 ± 0.1963 | 0.0000 ± 0.0000 |
| Frozen EfficientNet-B0 + linear | baseline | 3 | 0.5663 ± 0.0151 | 0.5624 ± 0.0162 | 0.3484 ± 0.0230 | 0.6516 ± 0.0230 | 0.5379 ± 0.0633 | 0.2157 ± 0.0214 | 0.0000 ± 0.0000 |
| MobileNetV3 binary fine-tune | baseline | 3 | 0.4485 ± 0.0764 | 0.4408 ± 0.0663 | 0.3283 ± 0.0978 | 0.6717 ± 0.0978 | 0.3663 ± 0.0381 | 0.4314 ± 0.2250 | 0.0000 ± 0.0000 |
| ResNet18 binary fine-tune | baseline | 3 | 0.4415 ± 0.1098 | 0.4265 ± 0.0998 | 0.2506 ± 0.0722 | 0.7494 ± 0.0722 | 0.3719 ± 0.0782 | 0.3676 ± 0.2807 | 0.0000 ± 0.0000 |
| SafeEgoNav-Balanced | main | 3 | 0.4213 ± 0.0501 | 0.3981 ± 0.0479 | 0.5288 ± 0.0682 | 0.4712 ± 0.0682 | 0.3732 ± 0.0635 | 0.6863 ± 0.0473 | 0.0000 ± 0.0000 |
| SafeEgoNav-Safety | main | 3 | 0.4966 ± 0.0787 | 0.4307 ± 0.1349 | 0.6942 ± 0.1222 | 0.3058 ± 0.1222 | 0.3990 ± 0.0588 | 0.7010 ± 0.2791 | 0.0000 ± 0.0000 |
| w/o focal loss | ablation | 3 | 0.4614 ± 0.0926 | 0.4378 ± 0.0703 | 0.3885 ± 0.3069 | 0.6115 ± 0.3069 | 0.3574 ± 0.0433 | 0.4657 ± 0.2261 | 0.0396 ± 0.0685 |
| w/o balanced sampler | ablation | 3 | 0.5161 ± 0.0249 | 0.4734 ± 0.0802 | 0.3509 ± 0.3093 | 0.6491 ± 0.3093 | 0.4400 ± 0.1093 | 0.3186 ± 0.2773 | 0.0564 ± 0.0803 |
| w/o safety calibration | ablation | 3 | 0.4424 ± 0.0555 | 0.4276 ± 0.0414 | 0.3308 ± 0.1825 | 0.6692 ± 0.1825 | 0.3668 ± 0.0485 | 0.4461 ± 0.2298 | 0.0742 ± 0.0321 |
| w/o abstention gate | ablation | 3 | 0.4408 ± 0.0710 | 0.3767 ± 0.0424 | 0.6692 ± 0.1852 | 0.3308 ± 0.1852 | 0.3637 ± 0.0327 | 0.7876 ± 0.0653 | 0.0000 ± 0.0000 |

## All runs

| Job | Method | Seed | Bal. Acc | Macro-F1 | Unsafe Recall | Unsafe Miss | AUPRC | False Alarm | Abstain |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A1_no_focal_loss_seed42 | w/o focal loss | 42 | 0.5473 | 0.5047 | 0.7368 | 0.2632 | 0.3874 | 0.6422 | 0.1187 |
| A1_no_focal_loss_seed43 | w/o focal loss | 43 | 0.4736 | 0.4441 | 0.1579 | 0.8421 | 0.3769 | 0.2108 | 0.0000 |
| A1_no_focal_loss_seed44 | w/o focal loss | 44 | 0.3633 | 0.3646 | 0.2707 | 0.7293 | 0.3078 | 0.5441 | 0.0000 |
| A2_no_balanced_sampler_seed42 | w/o balanced sampler | 42 | 0.5179 | 0.4955 | 0.6241 | 0.3759 | 0.5102 | 0.5882 | 0.0000 |
| A2_no_balanced_sampler_seed43 | w/o balanced sampler | 43 | 0.4904 | 0.3844 | 0.0150 | 0.9850 | 0.3141 | 0.0343 | 0.0208 |
| A2_no_balanced_sampler_seed44 | w/o balanced sampler | 44 | 0.5401 | 0.5402 | 0.4135 | 0.5865 | 0.4958 | 0.3333 | 0.1484 |
| A3_no_safety_calibration_seed42 | w/o safety calibration | 42 | 0.3842 | 0.3850 | 0.2782 | 0.7218 | 0.3197 | 0.5098 | 0.0831 |
| A3_no_safety_calibration_seed43 | w/o safety calibration | 43 | 0.4483 | 0.4302 | 0.5338 | 0.4662 | 0.4166 | 0.6373 | 0.1009 |
| A3_no_safety_calibration_seed44 | w/o safety calibration | 44 | 0.4946 | 0.4676 | 0.1805 | 0.8195 | 0.3640 | 0.1912 | 0.0386 |
| A4_no_abstention_gate_seed42 | w/o abstention gate | 42 | 0.4733 | 0.4191 | 0.6917 | 0.3083 | 0.3853 | 0.7451 | 0.0000 |
| A4_no_abstention_gate_seed43 | w/o abstention gate | 43 | 0.4897 | 0.3767 | 0.8421 | 0.1579 | 0.3261 | 0.8627 | 0.0000 |
| A4_no_abstention_gate_seed44 | w/o abstention gate | 44 | 0.3594 | 0.3343 | 0.4737 | 0.5263 | 0.3796 | 0.7549 | 0.0000 |
| B0_majority_noncritical | Majority non-critical |  | 0.5000 | 0.3771 | 0.0000 | 1.0000 | 0.6459 | 0.0000 | 0.0000 |
| B1_conservative_unsafe | Conservative unsafe |  | 0.5000 | 0.2830 | 1.0000 | 0.0000 | 0.6459 | 1.0000 | 0.0000 |
| B2_frozen_resnet18_seed42 | Frozen ResNet18 + linear | 42 | 0.4573 | 0.4520 | 0.4586 | 0.5414 | 0.3563 | 0.5441 | 0.0000 |
| B2_frozen_resnet18_seed43 | Frozen ResNet18 + linear | 43 | 0.5535 | 0.5435 | 0.2932 | 0.7068 | 0.4652 | 0.1863 | 0.0000 |
| B2_frozen_resnet18_seed44 | Frozen ResNet18 + linear | 44 | 0.5451 | 0.5388 | 0.3158 | 0.6842 | 0.5110 | 0.2255 | 0.0000 |
| B3_frozen_efficientnet_b0_seed42 | Frozen EfficientNet-B0 + linear | 42 | 0.5837 | 0.5812 | 0.3684 | 0.6316 | 0.6068 | 0.2010 | 0.0000 |
| B3_frozen_efficientnet_b0_seed43 | Frozen EfficientNet-B0 + linear | 43 | 0.5566 | 0.5536 | 0.3534 | 0.6466 | 0.4823 | 0.2402 | 0.0000 |
| B3_frozen_efficientnet_b0_seed44 | Frozen EfficientNet-B0 + linear | 44 | 0.5587 | 0.5525 | 0.3233 | 0.6767 | 0.5246 | 0.2059 | 0.0000 |
| B4_mobilenetv3_binary_ft_seed42 | MobileNetV3 binary fine-tune | 42 | 0.4349 | 0.4307 | 0.4286 | 0.5714 | 0.3504 | 0.5588 | 0.0000 |
| B4_mobilenetv3_binary_ft_seed43 | MobileNetV3 binary fine-tune | 43 | 0.3798 | 0.3801 | 0.3233 | 0.6767 | 0.3388 | 0.5637 | 0.0000 |
| B4_mobilenetv3_binary_ft_seed44 | MobileNetV3 binary fine-tune | 44 | 0.5308 | 0.5116 | 0.2331 | 0.7669 | 0.4098 | 0.1716 | 0.0000 |
| B5_resnet18_binary_ft_seed42 | ResNet18 binary fine-tune | 42 | 0.5017 | 0.4917 | 0.2632 | 0.7368 | 0.4365 | 0.2598 | 0.0000 |
| B5_resnet18_binary_ft_seed43 | ResNet18 binary fine-tune | 43 | 0.5080 | 0.4762 | 0.1729 | 0.8271 | 0.3942 | 0.1569 | 0.0000 |
| B5_resnet18_binary_ft_seed44 | ResNet18 binary fine-tune | 44 | 0.3148 | 0.3116 | 0.3158 | 0.6842 | 0.2850 | 0.6863 | 0.0000 |
| M1_safeegonav_balanced_seed42 | SafeEgoNav-Balanced | 42 | 0.4620 | 0.4421 | 0.5564 | 0.4436 | 0.3818 | 0.6324 | 0.0000 |
| M1_safeegonav_balanced_seed43 | SafeEgoNav-Balanced | 43 | 0.4365 | 0.4050 | 0.5789 | 0.4211 | 0.3058 | 0.7059 | 0.0000 |
| M1_safeegonav_balanced_seed44 | SafeEgoNav-Balanced | 44 | 0.3653 | 0.3471 | 0.4511 | 0.5489 | 0.4320 | 0.7206 | 0.0000 |
| M2_safeegonav_safety_seed42 | SafeEgoNav-Safety | 42 | 0.4438 | 0.3282 | 0.7895 | 0.2105 | 0.3848 | 0.9020 | 0.0000 |
| M2_safeegonav_safety_seed43 | SafeEgoNav-Safety | 43 | 0.4591 | 0.3803 | 0.7368 | 0.2632 | 0.3485 | 0.8186 | 0.0000 |
| M2_safeegonav_safety_seed44 | SafeEgoNav-Safety | 44 | 0.5870 | 0.5836 | 0.5564 | 0.4436 | 0.4636 | 0.3824 | 0.0000 |
