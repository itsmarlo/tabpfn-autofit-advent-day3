"""Fit the confirmed XGBoost component and blend with raw TabPFN test predictions."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from xgb_tabpfn_holdout import make_model, prepare_features


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--raw-tabpfn", type=Path, required=True)
    parser.add_argument("--holdout-result", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    holdout = json.loads(args.holdout_result.read_text())
    weight = holdout["selected_xgb_weight"]
    n_estimators = holdout["xgb_best_iteration"] + 1
    train = pd.read_csv(args.train)
    target = train.pop("target")
    if set(target.unique()) != {"Yes", "No"}:
        raise ValueError("Training target must be Yes/No")
    y = (target == "Yes").astype(int).to_numpy()
    test = pd.read_csv(args.test)
    sample = pd.read_csv(args.sample)
    raw = pd.read_csv(args.raw_tabpfn)
    if train.columns.tolist() != [c for c in test.columns if c != "id"]:
        raise ValueError("Train and test feature order differs")
    if not (np.array_equal(test.id, sample.id) and np.array_equal(test.id, raw.id)):
        raise ValueError("Test, sample, and raw TabPFN IDs differ")
    if not np.isfinite(raw.attrition).all() or not raw.attrition.between(0, 1).all():
        raise ValueError("Raw TabPFN probabilities invalid")

    model = make_model(n_estimators=n_estimators, early_stopping_rounds=None)
    model.fit(prepare_features(train), y, verbose=False)
    xgb = model.predict_proba(prepare_features(test))[:, 1]
    result = (1 - weight) * raw.attrition.to_numpy() + weight * xgb
    if not np.isfinite(result).all() or not np.all((0 <= result) & (result <= 1)):
        raise ValueError("Blended probabilities invalid")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": test.id, "attrition": result}).to_csv(args.output, index=False)
    print(json.dumps({"rows": len(result), "xgb_weight": weight,
                      "tabpfn_weight": 1 - weight, "xgb_trees": n_estimators,
                      "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
