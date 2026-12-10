"""Local Kaggle baseline for Playground Series S6E12."""

import json
from pathlib import Path

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).parent
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"


def features(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.drop(columns=["id", "attrition"], errors="ignore").copy()
    for column in result.select_dtypes(include=["object", "bool"]).columns:
        result[column] = result[column].astype("category")
    return result


def model() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        categorical_features="from_dtype",
        learning_rate=0.05,
        max_iter=200,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        random_state=42,
    )


def main() -> None:
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    x = features(train)
    test_x = features(test)
    y = (train["attrition"] == "Yes").astype(int)
    train_idx, valid_idx = train_test_split(
        range(len(train)), test_size=0.2, stratify=y, random_state=42
    )

    fitted = model().fit(x.iloc[train_idx], y.iloc[train_idx])
    valid_probability = fitted.predict_proba(x.iloc[valid_idx])[:, 1]
    auc = roc_auc_score(y.iloc[valid_idx], valid_probability)
    print(f"Validation ROC AUC: {auc:.6f}")

    final = model().fit(x, y)
    submission = pd.DataFrame(
        {"id": test["id"], "attrition": final.predict_proba(test_x)[:, 1]}
    )
    OUTPUTS.mkdir(exist_ok=True)
    submission.to_csv(OUTPUTS / "submission_baseline.csv", index=False)
    (OUTPUTS / "baseline_metrics.json").write_text(
        json.dumps({"validation_roc_auc": auc, "validation_fraction": 0.2}, indent=2)
        + "\n"
    )


if __name__ == "__main__":
    main()
