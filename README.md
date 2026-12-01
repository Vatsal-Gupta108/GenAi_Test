# SurfaceGuard AI — Steel Defect Segmentation

**Course:** Introduction to Deep Learning and Generative AI (BSDA2001P), T3 2026
**Name:** Vatsal Gupta | **Roll number:** 23F3002118

## Problem
Grayscale steel images (128 × 800). For every pixel, predict whether it belongs to any of 4 defect types
(`defect_a`, `defect_b`, `defect_c`, `defect_d`). One pixel can have more than one defect, so the model
outputs 4 separate masks (multi-label semantic segmentation). Masks are stored as run-length encoding (RLE).

## Models
| # | Model | Type | Validation score |
|---|---|---|---|
| 1 | My U-Net | built from scratch | 0.5814 |
| 2 | U-Net + EfficientNet-B3, 2x input | pretrained (ImageNet) | 0.7105 |
| 3 | FPN + EfficientNet-B3, 2x input | pretrained (ImageNet) | 0.7205 |
| 4 | DefectNet (U-Net + EfficientNet-B3 + classification head), 3-fold ensemble | final model | 0.7361 |

**Best Kaggle leaderboard score:** 0.72654

## Main ideas
- Loss: BCE + Dice (plus BCE on the "has defect" head for DefectNet)
- Input upscaled 2x for the pretrained encoder, output resized back to 128 × 800
- Oversampling of rare defects (WeightedRandomSampler)
- AdamW + OneCycleLR, mixed precision, gradient clipping
- Stratified 5-fold split (3 folds used), ensemble of fold models
- Post-processing tuned on validation: threshold, minimum area and gate per defect type
- All training runs tracked in Weights & Biases (project `23f3002118-t32026`)

## Repository structure
```
notebooks/   milestone notebooks and final_notebook.ipynb
src/         utils.py (RLE, dataset, models, loss), train.py, inference.py
reports/     milestone and final reports
models/      where the trained weights are kept (weights are not in GitHub)
```

## How to run (Kaggle, GPU)
1. Attach the competition data and the weights dataset (see `models/README.md`).
2. Train: `python src/train.py 0 1 2` (one fold takes about 3.7 hours on a P100).
3. Predict: `python src/inference.py` → writes `submission.csv`.

Or open `notebooks/final_notebook.ipynb` and use **Save & Run All**.

## Branches
`main` holds the latest stable version. Each milestone has its own branch (`milestone-1` … `milestone-5`).

## Milestone completion record
- Milestone 2 — Completed: 30 October 2026.
- Milestone 3 — Completed: 6 November 2026.
