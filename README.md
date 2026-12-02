# Covid-19, Tuberculosis, and Pneumonia Classification: CNN from Scratch vs. Transfer Learning

ECE 1395 — Introduction to Machine Learning
Alex Bogush and Ryan McLister

Everything is in one notebook, `Merged_CNN_vs_Transfer_Learning.ipynb`. It compares a CNN trained from scratch (Ryan) with a fine-tuned ResNet-50 (Alex) on four-class chest X-ray classification: COVID-19, normal, pneumonia, and tuberculosis.

## Requirements

- Python 3 with PyTorch, torchvision, scikit-learn, pandas, NumPy, Pillow, matplotlib, and tqdm
- `grad-cam` (pytorch-grad-cam) and `imagehash`, which the first setup cell installs automatically if they're missing (this needs an internet connection)
- `kagglehub`, only if you download the dataset from inside the notebook

A GPU is optional. The setup cell checks whether CUDA actually works and falls back to the CPU if it doesn't. Training on the CPU is much slower, though.

## Folder Layout

Put the notebook and the raw dataset in the same folder:

```
project/
├── Merged_CNN_vs_Transfer_Learning.ipynb
└── input/
    ├── train/
    ├── test/
    └── val/
```

The notebook creates everything else in that folder.

## How to Run

1. **Get the dataset.** It's "Chest X-Ray (Pneumonia, Covid-19, Tuberculosis)" by jtiptj on Kaggle: https://www.kaggle.com/datasets/jtiptj/chest-xray-pneumoniacovid19tuberculosis. Either download it into `input/` yourself, or uncomment the `kagglehub` lines in Section 2.1.
2. **Run the cells from top to bottom.** The order matters: Section 2 writes `near_duplicates.csv` and `input_224/`, which Section 3 needs, and Section 3 writes `manifest.csv`, which the ResNet-50 in Section 6 needs.
3. **Leave the training flags off unless you want to retrain** (see below).

## Long-Running Steps

The longest ResNet-50 steps are controlled by flags in Section 1. They're all `False` by default, which makes those cells load our saved results instead of retraining.

| Flag | What it runs | Rough time |
|---|---|---|
| `RUN_RESNET_ONESHOT` | First ResNet-50 run, phases 1 and 2 (Section 6.5) | About 10 minutes on a GPU |
| `RUN_TUNING` | 10-trial random search (Section 6.7) | Several hours |
| `RUN_RESNET_FINAL` | Final ResNet-50 runs over several seeds (Section 6.8) | Several hours |
| `RUN_RESNET_CURVES` | Extra seed-51 run that logs the training curves (Section 6.8) | About an hour |

The CNN's training cell (Section 5.3) resumes from `runs/cnn_seed51/last.pt`, so a finished run is loaded rather than retrained. Delete `runs/cnn_seed51/` to train the CNN from scratch, which took about 15 minutes on a Colab GPU.

With a flag off, the files that step would have produced need to already be in the folder (see the next table). Otherwise, turn the flag on to create them.

## Files Used to Show the Results

| File | Created in | Used to show |
|---|---|---|
| `near_duplicates.csv` | 2.2 | Duplicate tables; read by Ryan's grouping in Section 3 |
| `manifest.csv` | 3 | The patient-grouped split; read by the ResNet-50 split in 6.2 |
| `features.csv` | 4 | Shortcut baselines; the normal-miss analysis in 5.5 |
| `data_224.pt` | 5.2 | CNN Grad-CAM images (5.6) |
| `runs/cnn_seed51/best.pt` | 5.3 | CNN test results and Grad-CAM |
| `runs/cnn_seed51/test_preds.npz` | 5.4 | CNN normal-miss analysis (5.5), comparison (7) |
| `resnet50_phase2_best.pt` | 6.5 | First-run Grad-CAM check (6.6) |
| `tuning_results.csv` | 6.7 | Best settings; tuning graphs (6.11) |
| `final_seed51_phase2.pt` to `final_seed54_phase2.pt` | 6.8 | ResNet-50 test results (6.9); seed 51 for Grad-CAM (6.10) |
| `curves_seed51_phase1_history.csv`, `curves_seed51_phase2_history.csv` | 6.8 | Training loss and macro-F1 curves (6.11) |
| `final_test_results.csv` | 6.9 | Per-class sensitivity chart (6.11), four-seed summary (7) |
| `test_preds_resnet.npz` | 6.9 | ResNet-50 confusion matrix (6.11), comparison (7) |

## Saved Figures

`shortcut_balacc.png`, `shortcut_recall_heatmap.png`, `gradcam_grid.png` (CNN), `gradcam_resnet_test_seed51.png`, `tuning_trials.png`, `tuning_by_param.png`, `training_curves.png`, `confusion_matrix_seed51.png`, `per_class_sensitivity.png`, `comparison_confusion_matrices.png`, and `comparison_sensitivity.png`.

## Checking Which Files Are Present

Run this in the project folder to see what's there before starting:

```python
from pathlib import Path

expected_files = {
    "input/ (raw Kaggle data)":                     "input",
    "near_duplicates.csv (Section 2.2)":            "near_duplicates.csv",
    "input_224/ (Section 2.4)":                     "input_224",
    "manifest.csv (Section 3)":                     "manifest.csv",
    "features.csv (Section 4)":                     "features.csv",
    "data_224.pt (Section 5.2)":                    "data_224.pt",
    "CNN checkpoint (Section 5.3)":                 "runs/cnn_seed51/best.pt",
    "CNN test predictions (Section 5.4)":           "runs/cnn_seed51/test_preds.npz",
    "ResNet-50 first run (Section 6.5)":            "resnet50_phase2_best.pt",
    "Tuning results (Section 6.7)":                 "tuning_results.csv",
    "ResNet-50 final model, seed 51 (Section 6.8)": "final_seed51_phase2.pt",
    "Training-curve history (Section 6.8)":         "curves_seed51_phase2_history.csv",
    "ResNet-50 test results (Section 6.9)":         "final_test_results.csv",
    "ResNet-50 test predictions (Section 6.9)":     "test_preds_resnet.npz",
}
for label, p in expected_files.items():
    print("OK     " if Path(p).exists() else "MISSING", label)
```

## Notes

- **Seeds**: Ryan's D value (33) seeds the patient-grouped split and the CNN's checks, and Alex's (51) seeds the ResNet-50 runs. Both models' final runs used seed 51.
- **Outputs**: the outputs saved in the notebook are from our original runs. The cells marked *added during merge* (the Section 7 comparison and the training-curves cell in 6.8) haven't been run yet.
- **AI-assisted code**: the duplicate-check code in Section 2.2 was generated with Claude, as noted in the notebook.
