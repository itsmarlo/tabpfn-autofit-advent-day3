"""Convert Autofit's class probabilities to Kaggle's submission format."""

import argparse
import csv
import math
from pathlib import Path


parser = argparse.ArgumentParser()
parser.add_argument("--predictions", default="outputs/autofit_predictions.csv")
parser.add_argument("--output", default="outputs/submission_autofit.csv")
args = parser.parse_args()

root = Path(__file__).parent
predictions = root / args.predictions
sample = root / "data/sample_submission.csv"
output = root / args.output

with (
    predictions.open(newline="") as source,
    sample.open(newline="") as reference,
    output.open("w", newline="") as destination,
):
    pred_reader = csv.DictReader(source)
    sample_reader = csv.DictReader(reference)
    assert pred_reader.fieldnames is not None
    assert {"id", "proba_Yes"}.issubset(pred_reader.fieldnames)
    assert sample_reader.fieldnames == ["id", "attrition"]
    writer = csv.writer(destination)
    writer.writerow(["id", "attrition"])
    count = 0
    for prediction, expected in zip(pred_reader, sample_reader, strict=True):
        assert prediction["id"] == expected["id"], f"ID mismatch at row {count}"
        probability = float(prediction["proba_Yes"])
        assert math.isfinite(probability) and 0 <= probability <= 1
        writer.writerow([prediction["id"], probability])
        count += 1

print(f"Wrote {count:,} Kaggle predictions to {output}")
