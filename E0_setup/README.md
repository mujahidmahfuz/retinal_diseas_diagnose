# E0 — Set up

Status (2026-12-10): BRSET part done. Loader, patient splits, features and 50 heads for RETFound-Green, DINOv2 and RETFound-MEH, thresholds, source AUROC, group counts. G0 passed (99.5%). GPU works and matches the CPU on RETFound-MEH. Not done: mBRSET, T2 runs.

Run (inside this folder): `extract_features.py <encoder>` (`retfound_green`, `dinov2`, `retfound_meh`) → `train_heads.py`; also `cell_counts.py`, `hypertension.py`, `compare_gpu_cpu.py`. Outputs: `features/`, `heads/`, `results/` (features, heads and `private/` hold patient-derived data and are not published).

Goal: Get data and models ready once, for all later steps.

## Work
1. PhysioNet credentialed access (CITI course + data use agreement) for BRSET v1.0.2 and mBRSET v1.0.
2. Build 3 domains: BRSET-Canon, BRSET-Nikon, mBRSET.
3. Build 3 tasks: T1 referable DR (ICDR 2 or higher), T2 hypertension, T3 age 60 or older.
4. Split by patient (no patient in two splits).
5. Extract frozen features once per encoder (RETFound-MEH, RETFound-Green, DINOv2). Cache to disk as float16.
6. Train 50 bootstrap linear heads per task and encoder.
7. Fix the threshold at 90% sensitivity on source validation.
8. Read the CM-ATC paper and code (do its assumptions allow per-group use?).

Outputs: Data tables and splits, cached features, heads, thresholds, source AUROC with intervals.

Gate: G0: hand-check 200 BRSET free-text entries for hypertension (pass mark 95% agreement, proposed). G1: every cell has at least 50 positives and 50 negatives (proposed).

Note: Raw images and labels stay local and are never shared or committed (data use agreement).

Manual: `MANUAL.md` is written in this folder when the step is done (pseudocode, explanations, figures in `figures/`, results, gate outcome).
