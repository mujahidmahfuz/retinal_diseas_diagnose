"""Gate G0: find systemic hypertension in BRSET's free-text comorbidities.

Run:  python hypertension.py          make the hand-check sheet (200 patients)
      python hypertension.py score    compare your answers with the parser

The sheet holds patient text. Keep it on this computer.
Fill the column "your_answer" with 1 (hypertension) or 0 (no hypertension),
without looking at the parser's answer, which is stored in a separate file.
The search words were not built from the data, so this check is a real test.
"""
import csv
import random
import re
import sys
from pathlib import Path

from load_brset import BRSET_DIR

PRIVATE = Path(__file__).resolve().parent / "private"
SHEET = PRIVATE / "g0_hand_check.csv"
ANSWERS = PRIVATE / "g0_parser_answers.csv"
PATTERN = re.compile(r"hypertens|hipertens|high blood pressure|\b(sah|has|htn|sh)\b", re.IGNORECASE)
SAMPLE, PASS_MARK = 200, 0.95


def has_hypertension(text):
    return int(bool(PATTERN.search(text)))


def patient_texts():
    """{patient id: all different comorbidity texts of that patient}."""
    texts = {}
    for split in ["train", "val", "test"]:
        with open(BRSET_DIR / split / f"{split}.csv", newline="") as file:
            for row in csv.DictReader(file):
                text = row["comorbidities"].strip()
                if text:
                    texts.setdefault(row["patient_id"], set()).add(text)
    return {p: " | ".join(sorted(t)) for p, t in texts.items()}


def make_sheet():
    if SHEET.exists():
        sys.exit(f"{SHEET} already exists; not overwriting your answers")
    texts = patient_texts()
    sample = random.Random(0).sample(sorted(texts), SAMPLE)
    PRIVATE.mkdir(exist_ok=True)
    with open(SHEET, "w", newline="") as sheet, open(ANSWERS, "w", newline="") as answers:
        sheet_writer, answer_writer = csv.writer(sheet), csv.writer(answers)
        sheet_writer.writerow(["patient_id", "text", "your_answer"])
        answer_writer.writerow(["patient_id", "parser_answer"])
        for patient in sample:
            sheet_writer.writerow([patient, texts[patient], ""])
            answer_writer.writerow([patient, has_hypertension(texts[patient])])
    found = sum(has_hypertension(t) for t in texts.values())
    print(f"patients with any comorbidity text: {len(texts)}; parser finds hypertension in {found}")
    print(f"hand-check sheet: {SHEET}")


def score():
    with open(ANSWERS, newline="") as file:
        parser = {r["patient_id"]: r["parser_answer"] for r in csv.DictReader(file)}
    with open(SHEET, newline="") as file:
        rows = list(csv.DictReader(file))
    unanswered = sum(r["your_answer"].strip() not in ("0", "1") for r in rows)
    if unanswered:
        sys.exit(f"{unanswered} rows still need 0 or 1 in your_answer")
    agreement = sum(r["your_answer"].strip() == parser[r["patient_id"]] for r in rows) / len(rows)
    print(f"agreement {agreement:.1%} -> G0 {'PASS' if agreement >= PASS_MARK else 'FAIL'}")


if __name__ == "__main__":
    score() if sys.argv[1:] == ["score"] else make_sheet()
