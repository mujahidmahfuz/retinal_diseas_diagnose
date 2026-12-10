"""Train 50 bootstrap linear heads per encoder, task and source camera.

Only the source camera is scored here. The other camera is left untouched,
so no gap between sites is seen before E1 is pre-registered.

Run:  python train_heads.py
Output: results/source_results.csv and heads/<encoder>_<task>_<camera>.npz
"""
import csv
import os
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from load_brset import load_split

HERE = Path(__file__).resolve().parent
TAG = os.environ.get("RUN_TAG", "")  # e.g. "_gpu" reads features_gpu/, writes heads_gpu/ and results_gpu/
CAMERAS = {"canon": "Canon CR", "nikon": "NIKON NF5050"}
# Each task gives 1, 0, or None (label unknown) for one record.
TASKS = {
    "T1_referable_dr": lambda r: r["referable"],
    "T3_age60": lambda r: None if r["age"] is None else int(r["age"] >= 60),
}
HEADS, INTERVAL_DRAWS, SENSITIVITY = 50, 1000, 0.90


def load_data(encoder, split, task, camera):
    """Features, labels and patient ids for one camera, known labels only."""
    saved = np.load(HERE / f"features{TAG}" / f"{encoder}_{split}.npz")
    records = load_split(split)
    assert list(saved["image_id"]) == [r["path"].stem for r in records]
    labels = [TASKS[task](r) for r in records]
    keep = [i for i, r in enumerate(records)
            if r["camera"] == CAMERAS[camera] and labels[i] is not None]
    return (saved["features"][keep].astype(np.float32),
            np.array([labels[i] for i in keep]),
            np.array([records[i]["patient_id"] for i in keep]))


def resample_patients(patients, rng):
    """Image indices after drawing whole patients with replacement."""
    groups = {}
    for i, patient in enumerate(patients):
        groups.setdefault(patient, []).append(i)
    groups = list(groups.values())
    drawn = rng.integers(len(groups), size=len(groups))
    return np.concatenate([groups[g] for g in drawn])


def fit(x, y, c):
    return LogisticRegression(C=c, max_iter=3000).fit(x, y)


def threshold_for_sensitivity(y, score):
    """Highest threshold at which at least 90% of positives score >= it."""
    positives = np.sort(score[y == 1])[::-1]
    return positives[int(np.ceil(SENSITIVITY * len(positives))) - 1]


def run(encoder, task, camera):
    rng = np.random.default_rng(0)
    x, y, patients = load_data(encoder, "train", task, camera)
    x_val, y_val, _ = load_data(encoder, "val", task, camera)
    x_test, y_test, test_patients = load_data(encoder, "test", task, camera)
    scaler = StandardScaler().fit(x)
    x, x_val, x_test = (scaler.transform(a) for a in (x, x_val, x_test))

    # Regularisation strength is chosen once, on source validation.
    c = max([1e-4, 1e-3, 1e-2, 1e-1],
            key=lambda c: roc_auc_score(y_val, fit(x, y, c).decision_function(x_val)))

    weights, biases = [], []
    for _ in range(HEADS):
        rows = resample_patients(patients, rng)
        head = fit(x[rows], y[rows], c)
        weights.append(head.coef_[0])
        biases.append(head.intercept_[0])
    weights, biases = np.array(weights), np.array(biases)

    def score(a):  # mean probability over the 50 heads
        return (1 / (1 + np.exp(-(a @ weights.T + biases)))).mean(axis=1)

    val_score, test_score = score(x_val), score(x_test)
    threshold = threshold_for_sensitivity(y_val, val_score)

    aucs, sensitivities = [], []
    while len(aucs) < INTERVAL_DRAWS:
        rows = resample_patients(test_patients, rng)
        if len(set(y_test[rows])) == 2:
            aucs.append(roc_auc_score(y_test[rows], test_score[rows]))
            sensitivities.append((test_score[rows][y_test[rows] == 1] >= threshold).mean())

    np.savez(HERE / f"heads{TAG}" / f"{encoder}_{task}_{camera}.npz", weights=weights,
             biases=biases, mean=scaler.mean_, scale=scaler.scale_,
             threshold=threshold, C=c)
    auc_low, auc_high = np.percentile(aucs, [2.5, 97.5])
    sens_low, sens_high = np.percentile(sensitivities, [2.5, 97.5])
    result = {
        "encoder": encoder, "task": task, "source": camera, "C": c,
        "train_pos": y.sum(), "val_pos": y_val.sum(),
        "test_pos": y_test.sum(), "test_neg": len(y_test) - y_test.sum(),
        "auroc": roc_auc_score(y_test, test_score),
        "auroc_low": auc_low, "auroc_high": auc_high,
        "threshold": threshold,
        "test_sensitivity": (test_score[y_test == 1] >= threshold).mean(),
        "sens_low": sens_low, "sens_high": sens_high,
        "test_specificity": (test_score[y_test == 0] < threshold).mean(),
    }
    return {k: round(float(v), 4) if isinstance(v, (np.floating, float)) and k != "threshold"
            else v for k, v in result.items()}


def main():
    (HERE / f"heads{TAG}").mkdir(exist_ok=True)
    (HERE / f"results{TAG}").mkdir(exist_ok=True)
    encoders = sorted({p.stem.rsplit("_", 1)[0] for p in (HERE / f"features{TAG}").glob("*_train.npz")})
    results = []
    for encoder in encoders:
        for task in TASKS:
            for camera in CAMERAS:
                results.append(run(encoder, task, camera))
                print(results[-1], flush=True)
    with open(HERE / f"results{TAG}" / "source_results.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
