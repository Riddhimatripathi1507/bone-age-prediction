# Progress record

| Stage | Status | Notes |
|---|---|---|
| 0. Design | Complete | Roadmap approved 22 Dec 2026; Kaggle chosen |
| 1. Setup and data | Complete | Ran on Kaggle 22 Dec 2026; all 6 data checks and the GPU check passed |
| 2. Exploration | Complete | Ran on Kaggle 23 Dec 2026; checkpoint questions answered the same day |
| 3. Preprocessing | Complete | Ran on Kaggle 23 Dec 2026; all 7 checks passed; checkpoint questions answered the same day |
| 4. Baselines and model | Checks passed, questions open | Ran on Kaggle 23 Dec 2026; all 4 checks passed |
| 5. Pilot | Checks passed, questions open | Ran on Kaggle 23 Dec 2026; all 4 checks passed |
| 6. Full training | Checks passed, questions open | Ran on Kaggle 23 Dec 2026; all 4 checks passed |
| 7. Evaluation | Checks passed, questions open | Ran on Kaggle 23 Dec 2026; all 5 checks passed |
| 8. Inference and demo | Checks passed, questions open | Ran on Kaggle 23 Dec 2026; all 3 checks passed. Demo page tested with the trained model in notebook 10; all 8 checks passed |
| 9. Portfolio | Written, needs review | Report with method diagram, slides, README. All 32 tests pass. The notebooks were not rerun from the README |

## Stage 1 record

- Kaggle training labels are identical to RSNA's. All 14,036 images open, and no identical file is in both sets.
- GPU: two Tesla T4s, 14.6 GB each. PyTorch 2.11.0+cu130, CUDA 13.0. Other versions are in requirements.txt.

## Stage 2 record

- 81% of labels are multiples of 6 months. 28% of X-rays have gray or bright edges and about 15% of the sample has very low contrast.
- Average brightness jump at the padding (0 to 255): black 33.7, edge 14.3, background 16.6. Background is recommended because edge padding adds white blocks to framed films.

## Stage 3 record

- Every training X-ray saved at 512 x 512 in two versions: plain and contrast-stretched. Output size 6.61 GB.
- Fixed split: 11,349 training and 1,262 tuning X-rays, matched on sex and age band. Target mean 127.33 and SD 41.14 months, from training rows only.
- Contrast rule, set before any training: use the stretch only if it beats plain images on all three pilot seeds.

## Stage 4 record

- Tuning-set baselines (computed off Kaggle from the same split): mean age 33.9 months, mean for the child's sex 32.7 months.
- Learned 32 X-rays by heart: 2.07 months error after 60 epochs. This shows the code can learn, not how good the model is.
- One T4: 42 X-rays a second at 512 pixels (4.5 minutes an epoch), 165 a second at 256 pixels. Peak memory 4.2 GB at batch 16.

## Stage 5 record

Tuning error in months after 12 epochs, 2,000 training X-rays at 256 pixels. Baseline: 32.7.

| Seed | Plain | Contrast-stretched |
|---|---|---|
| 0 | 8.22 | 8.31 |
| 1 | 8.36 | 8.23 |
| 2 | 8.55 | 8.05 |
| Average | 8.37 | 8.20 |

- Decision: plain images. The stretch was 0.18 months better on average but lost on seed 0, so it failed the rule set beforehand. The gap is about the size of the seed-to-seed variation.
- These are pilot scores on the tuning set, not final results.

## Stage 6 record

Tuning error in months, 11,349 training X-rays at 512 pixels, 20 epochs, 1.4 hours for both models together.

| Model | Best tuning error | Best epoch |
|---|---|---|
| X-ray and sex (main) | 6.54 | 18 |
| X-ray only | 8.22 | 17 |

- The sex input lowered the tuning error by 1.68 months (95% interval 1.37 to 1.98). Each model was trained once, so this does not cover training luck.
- The best epoch was chosen on these same tuning X-rays, so these scores are slightly too good. The final number comes from Stage 7.

## Stage 7 record

1,425 test X-rays (RSNA's official validation set), never used for training or tuning. Months unless stated.

| | MAE | 95% range | Median error | Within 12 months |
|---|---|---|---|---|
| Mean age | 33.99 | 32.75 to 35.23 | 28.67 | 22% |
| Mean for the child's sex | 32.72 | 31.49 to 33.98 | 26.66 | 18% |
| X-ray only | 8.11 | 7.76 to 8.47 | 6.13 | 76% |
| **X-ray and sex (main)** | **6.38** | **6.08 to 6.68** | **4.83** | **85%** |

- The sex input lowered the test error by 1.73 months (95% interval 1.43 to 2.02).
- Boys 6.05 (5.66 to 6.43, n = 773), girls 6.77 (6.32 to 7.26, n = 652).

| Bone age band | n | MAE | 95% range | Bias |
|---|---|---|---|---|
| 0-2 y | 24 | 8.66 | 5.46 to 12.26 | 1.61 |
| 2-5 y | 101 | 7.04 | 5.96 to 8.12 | 4.22 |
| 5-8 y | 244 | 7.05 | 6.33 to 7.78 | 1.57 |
| 8-11 y | 379 | 7.44 | 6.80 to 8.10 | 1.23 |
| 11-14 y | 543 | 5.42 | 5.00 to 5.84 | -1.86 |
| 14-17 y | 119 | 4.59 | 3.94 to 5.28 | -1.01 |
| over 17 y | 15 | 9.28 | 4.91 to 14.63 | -5.49 |

- Overall bias 0.1 months; 95% limits of agreement -16.8 to 16.9 months. So a single child's estimate can be off by more than a year.
- Weakest groups: the youngest and oldest, where there are few X-rays and the ranges are wide.
- Grad-CAM on 8 X-rays: colour falls mostly on the wrist and finger joints. In 2 of the 8 (IDs 9782 and 12112) some colour also falls on the film marker, so markers were tested separately (see Marker check).
- The design was frozen before this test. The notebook was run a second time only because the Grad-CAM figure was drawn wrongly; the model was not changed.

## Stage 8 record

- The one-image tool matches the saved Stage 7 predictions on 100 random X-rays: average difference 0.06 months, largest 0.31.
- Selecting the other sex shifts the estimate by 23.4 months on average (middle 90%: 15.7 to 32.1), always older as a boy. A wrong entry does more harm than the model's usual error.
- A missing file and an unknown sex are refused. Random noise still gets an answer (103 months), so a person must check that the image is a hand X-ray.

## Marker check (notebook 09, 1,176 tuning X-rays)

Rule set before the results: markers matter if covering them could raise the average error by 0.5 months or more (top of the 95% range).

| Covered | Average move | 95% of moves below | Largest move | Extra error (95% range) |
|---|---|---|---|---|
| Letter marker | 0.98 | 2.86 | 14.75 | 0.11 (0.03 to 0.20) |
| Same-size empty background | 0.25 | 0.89 | 6.24 | 0.00 (-0.02 to 0.03) |
| Same-size part of the hand | 1.61 | 5.33 | 25.47 | 0.20 (0.05 to 0.34) |

- Verdict: the model reacts to markers, but no reliance that matters for the average error was found.
- With only the marker on a blank picture, answers still follow bone age weakly (rank correlation 0.40 for boys, 0.30 for girls; blank picture alone 0.08 and -0.04; full X-ray 0.97 and 0.96). The error is then 32.5 months, so the marker alone is nearly useless.
- 0.5% of X-rays moved by more than 6 months. In the six largest moves the boxes covered only the marker.
- The two test X-rays that raised the question moved by 3.0 (ID 9782) and 1.0 months (ID 12112), and both answers came closer to the label.
- Limits: 80 of 1,262 X-rays had no usable marker box, and a faint outline of the marker plate can remain. The model was not changed. The second run added the blank picture and a figure of the largest moves; all other numbers were identical.

## Demo check (notebook 10, trained model)

- Right file: `with_sex/best.pt`, epoch 18, 512 pixels, uses sex. The file was the same before and after.
- 8 test X-rays, one boy and one girl in each of four age groups: every film became 512 x 512 with its width-to-height ratio kept within 0.002.
- The page showed the same answer as the tool for all 8, within 0.5 months of Stage 7. Choosing the other sex moved every answer, by 15 to 29 months.
- One X-ray saved as gray PNG, colour PNG and 16-bit PNG gave the same answer. As JPG it moved by 0.70 months, because JPG loses some detail.
- A missing picture, a missing sex and a broken file are refused. The message for a broken file is vague.
- Fixed before the run: the page used to re-encode some uploads. It now passes the original file to the model.
- On a Mac (M4, Python 3.13), 23 Dec 2026: all 32 tests passed and the running page gave 33 months for 7679 (girl) and 74 for 12132 (boy), the same as Kaggle. 7679 entered as a boy gave 48. The model file was unchanged.
- Installing first failed because requirements.txt listed opencv-python-headless 4.14.0, which is not on PyPI. Corrected to 4.14.0.94, the same OpenCV release.

## Open issues

- The demo page gives a number even if the picture is not a hand X-ray.
- A few single estimates depend on the marker (largest move 14.8 months). Covering markers during training could reduce this, but needs a new training run and a new test set.
