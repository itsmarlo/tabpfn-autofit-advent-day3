"""Make a reproducible stratified sample for a bounded Autofit run."""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


parser = argparse.ArgumentParser()
parser.add_argument("--rows", type=int, default=200_000)
parser.add_argument("--output", default="data/train_pilot.csv")
args = parser.parse_args()

root = Path(__file__).parent
train = pd.read_csv(root / "data/train.csv")
pilot, _ = train_test_split(
    train,
    train_size=args.rows,
    stratify=train["attrition"],
    random_state=42,
)
output = root / args.output
output.parent.mkdir(parents=True, exist_ok=True)
pilot.sort_values("id").to_csv(output, index=False)
print(f"Wrote {len(pilot):,} rows to {output}")
