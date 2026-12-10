"""Gate G1: count positives and negatives in every camera / subgroup cell.

A cell passes with at least 50 positive and 50 negative patients.
(The plan does not say images or patients; both are written out.)
Age groups are the source camera's training tertiles, so they are listed
once per source. BRSET only: mBRSET is not available yet.

Run:  python cell_counts.py
Output: results/cell_counts.csv
"""
import csv
from pathlib import Path

from load_brset import load_split

HERE = Path(__file__).resolve().parent
CAMERAS = {"canon": "Canon CR", "nikon": "NIKON NF5050"}
MINIMUM = 50


def age_cuts(train, camera):
    """Two ages that cut the camera's training patients into three equal parts."""
    ages = sorted({r["patient_id"]: r["age"] for r in train
                   if r["camera"] == camera and r["age"] is not None}.values())
    return ages[len(ages) // 3], ages[2 * len(ages) // 3]


def age_group(age, cuts):
    if age is None:
        return None
    low, high = cuts
    if age < low:
        return f"under {low:.0f}"
    return f"{low:.0f} to under {high:.0f}" if age < high else f"{high:.0f} and over"


def count(records, label, group):
    """Return {group value: (pos images, neg images, pos patients, neg patients)}."""
    cells = {}
    for r in records:
        y, g = label(r), group(r)
        if y is None or g is None:
            continue
        images, patients = cells.setdefault(g, ([0, 0], [set(), set()]))
        images[y] += 1
        patients[y].add(r["patient_id"])
    return {g: (i[1], i[0], len(p[1]), len(p[0])) for g, (i, p) in sorted(cells.items())}


def main():
    splits = {s: load_split(s) for s in ["train", "val", "test"]}
    subsets = {"test": splits["test"], "all": sum(splits.values(), [])}
    tasks = {
        "T1_referable_dr": lambda r: r["referable"],
        "T3_age60": lambda r: None if r["age"] is None else int(r["age"] >= 60),
    }
    rows = []
    for source, source_camera in CAMERAS.items():
        cuts = age_cuts(splits["train"], source_camera)
        groups = {
            "sex": lambda r: r["sex"],
            "quality": lambda r: r["quality"],
            "age": lambda r: age_group(r["age"], cuts),
        }
        for domain, camera in CAMERAS.items():
            for subset, records in subsets.items():
                records = [r for r in records if r["camera"] == camera]
                for task, label in tasks.items():
                    for group_name, group in groups.items():
                        if task == "T3_age60" and group_name == "age":
                            continue  # the label is made from age
                        for value, n in count(records, label, group).items():
                            rows.append({
                                "age_cuts_from": source, "domain": domain, "subset": subset,
                                "task": task, "group": group_name, "value": value,
                                "pos_images": n[0], "neg_images": n[1],
                                "pos_patients": n[2], "neg_patients": n[3],
                                "passes": min(n[2], n[3]) >= MINIMUM,
                            })
    (HERE / "results").mkdir(exist_ok=True)
    with open(HERE / "results" / "cell_counts.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

    for subset in subsets:
        for task in tasks:
            cells = [r for r in rows if r["subset"] == subset and r["task"] == task]
            print(f"{task}, {subset}: {sum(r['passes'] for r in cells)}/{len(cells)} cells pass")


if __name__ == "__main__":
    main()
