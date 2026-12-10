"""Load BRSET: read one split's CSV and return a list of simple records.

Each record is a dictionary with:
  path        full path of the image file
  patient_id  the patient (never split one patient across train/val/test)
  camera      "Canon CR" or "NIKON NF5050"
  sex         "male", "female"
  age         years, or None if missing
  referable   1 if DR grade (ICDR) is 2 or higher, else 0
  quality     "Adequate" or "Inadequate"

Run this file to print a short summary of all three splits.
"""
import csv
from pathlib import Path

BRSET_DIR = Path(__file__).resolve().parent.parent / "BRSET" / "BRSET" / "dataset_split"
SEX_NAMES = {"1": "male", "2": "female"}


def load_split(split):
    """split is "train", "val" or "test"."""
    csv_path = BRSET_DIR / split / f"{split}.csv"
    records = []
    with open(csv_path, newline="") as file:
        for row in csv.DictReader(file):
            age = row["patient_age"]
            records.append({
                "path": BRSET_DIR / split / "images" / f"{row['image_id']}.jpg",
                "patient_id": row["patient_id"],
                "camera": row["camera"],
                "sex": SEX_NAMES[row["patient_sex"]],
                "age": float(age) if age else None,
                "referable": int(int(row["DR_ICDR"]) >= 2),
                "quality": row["quality"],
            })
    return records


def check_split(split, records):
    """Print counts and stop with an error if something looks wrong."""
    missing = [r["path"] for r in records if not r["path"].exists()]
    no_age = sum(r["age"] is None for r in records)
    referable = sum(r["referable"] for r in records)
    patients = len({r["patient_id"] for r in records})
    print(f"{split}: {len(records)} images, {patients} patients, "
          f"{referable} referable DR, {no_age} without age, {len(missing)} missing files")
    assert not missing, f"missing image files, for example {missing[0]}"


if __name__ == "__main__":
    patients = {}
    for split in ["train", "val", "test"]:
        records = load_split(split)
        check_split(split, records)
        patients[split] = {r["patient_id"] for r in records}
    shared = (patients["train"] & patients["val"]) | (patients["train"] & patients["test"]) \
        | (patients["val"] & patients["test"])
    print(f"patients found in more than one split: {len(shared)}")
