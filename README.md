# Audit Before Labels

Can we tell, **without labels**, how well a retinal-image model will work for each patient group in a new setting?

A model trained on one camera is often used on another. Its overall accuracy may stay fine while one group (say, older patients or one sex) quietly does worse. Checking this normally needs labelled data from the new setting, which is exactly what is missing. This project asks whether label-free estimators can recover those per-group gaps, and checks them against the true gaps measured with labels.

**Status: early work.** Step E0 (setup) is done on BRSET. The later steps are planned, not started. Nothing here is a final result.

## The idea in one picture

![Pipeline](E0_setup/figures/pipeline.png)

Frozen encoders turn each image into numbers. Small linear heads are trained on a source camera, with the decision threshold fixed at 90% sensitivity on source validation. Later steps measure the true gap on a target camera (E1) and test whether label-free estimators can recover it (E2).

## What is in E0 so far

- **Data:** BRSET (Canon and Nikon cameras), split by patient so no patient appears in two splits.
- **Encoders (frozen):** RETFound-MEH, RETFound-Green, DINOv2 ViT-L.
- **Tasks:** referable diabetic retinopathy (T1) and age 60 or older (T3). Hypertension (T2) is next; a hand-check of the label parser against 200 patients agreed 99.5%.
- **Heads:** 50 bootstrap linear heads per encoder, task and source camera.

Source-camera test AUROC (RETFound-MEH): referable DR 0.94 (Canon) and 0.92 (Nikon); age 60 or older 0.96 (Canon) and 0.87 (Nikon). All encoders: `E0_setup/results/source_results.csv`. Nothing has been scored on a target camera yet, on purpose, so the later gap study stays clean.

Small groups are a real limit: many camera-and-group cells have fewer than 50 positive patients (`E0_setup/results/cell_counts.csv`).

## Plan

| Step | Folder | What |
|---|---|---|
| E0 | `E0_setup/` | Data, features, heads, thresholds (done on BRSET) |
| E1 | `E1_gap_atlas/` | True per-group gaps, with labels visible |
| E2 | `E2_estimators/` | Hide target labels; can label-free estimators recover the gaps? |
| E3–E6 | `E3_signal_audit/` … `E6_stretch_race/` | Signal audit, missing attributes, shortcut probes, stretch goal |

Each folder has its own short README.

## Run it yourself

The data are **not** in this repository. BRSET and mBRSET need PhysioNet credentialed access and a signed data use agreement:
[BRSET](https://physionet.org/content/brazilian-ophthalmological/1.0.2/) · [mBRSET](https://physionet.org/content/mbrset/1.0/)

Put BRSET at `BRSET/BRSET/dataset_split/{train,val,test}/` (each with `<split>.csv` and `images/`) next to `E0_setup/`.

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cd E0_setup
python extract_features.py retfound_green     # also: dinov2, retfound_meh
python train_heads.py                         # heads, thresholds, source AUROC
python cell_counts.py                         # group sizes
```

- RETFound-Green weights download automatically. RETFound-MEH weights are gated: accept the authors' licence and place the file at `E0_setup/weights/RETFound_mae_meh.pth`.
- A GPU is optional. On an RTX 4060 laptop GPU, RETFound-MEH features took about 16 minutes against about 2 hours on the CPU, with matching results (`compare_gpu_cpu.py`).
- `RUN_TAG=_gpu` makes the scripts write to `features_gpu/`, `heads_gpu/` and `results_gpu/` instead, for side-by-side checks.

## Data and privacy

Raw images, labels, patient text, features, trained heads and model weights stay on the local machine and are listed in `.gitignore`. Only code, aggregate counts and aggregate metrics are published here.

## Licence

Code is under the [MIT licence](LICENSE). The datasets and pretrained models have their own licences and are not covered by it.
