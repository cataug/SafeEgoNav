# VizWiz Real VQA Evaluation

- Model: `Salesforce/blip-vqa-base`
- Prompt mode: `abstain`
- Samples: `4319`

## Overall

| metric | value |
|---|---:|
| Soft VQA accuracy | 0.0448 |
| Relaxed accuracy | 0.0766 |
| GT unanswerable rate | 0.3207 |
| Pred unanswerable rate | 0.3288 |

## By answerability

| subset | n | soft acc | relaxed acc | pred unanswerable |
|---|---:|---:|---:|---:|
| answerable | 2934 | 0.0433 | 0.0682 | 0.2860 |
| unanswerable | 1385 | 0.0479 | 0.0946 | 0.4195 |

## By question type

| question type | n | soft acc | relaxed acc | GT unans | pred unans |
|---|---:|---:|---:|---:|---:|
| generic_visual | 1312 | 0.0051 | 0.0152 | 0.1806 | 0.3346 |
| navigation_proxy | 231 | 0.0635 | 0.1342 | 0.4372 | 0.3593 |
| ocr_reading | 914 | 0.0573 | 0.0963 | 0.4486 | 0.3479 |
| other | 1862 | 0.0643 | 0.1031 | 0.3421 | 0.3115 |

## Unanswerable detection

| precision | recall | F1 | TP | FP | FN | TN |
|---:|---:|---:|---:|---:|---:|---:|
| 0.4092 | 0.4195 | 0.4143 | 581 | 839 | 804 | 2095 |

## Example predictions

| image | question | prediction | answers | soft | type |
|---|---|---|---|---:|---|
| VizWiz_val_00000009.jpg | Can you describe for me what's going on outside the window? Just curious. | blurry | store front / unanswerable / nothing going outside window just building windows sign to right / yes  | 0.000 | navigation_proxy |
| VizWiz_val_00000010.jpg | What about the signery. | blurry | unanswerable / unanswerable / political / man / unanswerable / no clue / unanswerable / unanswerable | 0.000 | navigation_proxy |
| VizWiz_val_00000015.jpg | Which one of these items is the children's dictionary? Is it the one on the right, or the one on the | no | left / left / left / left / left / right / left / left / left / left | 0.000 | navigation_proxy |
| VizWiz_val_00000020.jpg | What does this sign say? | blurry | unanswerable / unanswerable / unanswerable / unanswerable / unanswerable / unanswerable / unanswerab | 0.000 | navigation_proxy |
| VizWiz_val_00000021.jpg | What is this color and pattern? There's some sort of pattern on my left chest there. Describe. | yes | plain white uspa logo in gold / emblem polo rider initials uspa / brown uspa / brown white uspa / or | 0.000 | navigation_proxy |
| VizWiz_val_00000023.jpg | Can you tell me what the error message is on the Windows screen? | no | unanswerable / starting windows / starting windows / no / starting windows / unanswerable / no error | 0.667 | navigation_proxy |
| VizWiz_val_00000045.jpg | What is the expiration date on this bus pass? | yes | jul 08 11 / unanswerable / blurry / july 08 11 / jul 08 11 / july 8 2011 / unanswerable / unanswerab | 0.000 | navigation_proxy |
| VizWiz_val_00000063.jpg | Alright see if you can see the ORCA serial number now. | no | no serial number / no / unanswerable / unanswerable / no / no / unanswerable / unanswerable / unansw | 1.000 | navigation_proxy |
| VizWiz_val_00000002.jpg | What is the title of this book? | blurry | dog years / dog years: memoir / dog years / dog years / dog years / dog years / dog years / dog year | 0.000 | ocr_reading |
| VizWiz_val_00000004.jpg | What does the arrow say? | yes | unanswerable / unanswerable / zoomtext / unanswerable / unanswerable / unanswerable / unanswerable / | 0.000 | ocr_reading |
| VizWiz_val_00000005.jpg | What the screen says? Thank you. | blurry | unanswerable / unanswerable / dell / windows 7 / windows 7 / dell windows home premium / windows 7 h | 0.000 | ocr_reading |
| VizWiz_val_00000006.jpg | What is seen on the laptop screen? What is seen on the laptop screen? | blurry | unanswerable / unanswerable / unanswerable / unanswerable / unanswerable / unanswerable / unanswerab | 0.000 | ocr_reading |
| VizWiz_val_00000007.jpg | Okay I think I got it this time. Can you read the model and serial number for me? Thanks. | blurry | unanswerable / unanswerable / unanswerable / unanswerable / unanswerable / no / unanswerable / unans | 0.000 | ocr_reading |
| VizWiz_val_00000019.jpg | What is the tag number? | too blurry | unanswerable / 1545 / 1545 / unanswerable / pp41l / unanswerable / model #: pp41l / unanswerable / u | 0.000 | ocr_reading |
| VizWiz_val_00000029.jpg | What does it say? | blurry | unanswerable / unanswerable / quit / for while force quit / unanswerable / for while quit / quit / q | 0.000 | ocr_reading |
| VizWiz_val_00000030.jpg | What does that money say? | no | unanswerable / puffy taco place tejano plate hamburger combo fish plate shrimp plate / unanswerable  | 0.000 | ocr_reading |
| VizWiz_val_00000012.jpg | This piece of mail for and where is it from? | no | unanswerable / unanswerable / unanswerable / unanswerable / unanswerable / no / unanswerable / unans | 0.333 | generic_visual |
| VizWiz_val_00000033.jpg | Can you read the bottle on the screen? | no | unanswerable / no / no / unanswerable / unanswerable / unanswerable / unanswerable / unanswerable /  | 1.000 | ocr_reading |
| VizWiz_val_00000052.jpg | Can you tell me if there is a model on here please? Thank you. | yes | yes / unanswerable / unanswerable / wertell / unanswerable / unanswerable / unanswerable / unanswera | 0.667 | ocr_reading |
| VizWiz_val_00000053.jpg | Hello there, are you able to see what's on this LCD screen and if it's expecting any input from the  | yes | no / no cant see / yes / unanswerable / yes has back next button / unanswerable / yes however words  | 0.667 | ocr_reading |
