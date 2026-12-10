"""Test a TabPFN + XGBoost blend on the saved Autofit validation fold.

The saved TabPFN out-of-fold predictions come from the 625k raw baseline.
XGBoost trains on exactly the complementary rows. Half of the held-out rows
choose the blend weight and early-stopping point; the other half confirm it.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "id" in df:
        df = df.drop(columns="id")
    for column in df.select_dtypes(include=["bool"]).columns:
        df[column] = df[column].astype(str)
    for column in df.select_dtypes(include=["object"]).columns:
        df[column] = df[column].astype("category")
    return df


def make_model(n_estimators: int, early_stopping_rounds: int | None) -> XGBClassifier:
    return XGBClassifier(
        n_estimators=n_estimators,
        max_depth=5,
        learning_rate=0.045,
        min_child_weight=8,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=10,
        tree_method="hist",
        eval_metric="auc",
        early_stopping_rounds=early_stopping_rounds,
        random_state=2026,
        n_jobs=4,
        enable_categorical=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    df = pd.read_csv(args.train)
    if "target" not in df or not {"Yes", "No"} == set(df.target.unique()):
        raise ValueError("Expected Autofit train.csv with Yes/No target")
    y = (df.pop("target") == "Yes").astype(int).to_numpy()
    df = prepare_features(df)

    baseline_dir = args.baseline_dir
    heldout = np.load(baseline_dir / "oof_indices.npy")
    probas = np.load(baseline_dir / "oof_probas.npy")
    tabpfn = probas.squeeze()[..., 1]
    if len(heldout) != len(tabpfn) or len(np.unique(heldout)) != len(heldout):
        raise ValueError("Baseline indices/probabilities do not align")
    train_mask = np.ones(len(df), dtype=bool)
    train_mask[heldout] = False
    train_indices = np.flatnonzero(train_mask)

    select_pos, confirm_pos = train_test_split(
        np.arange(len(heldout)), test_size=0.5, stratify=y[heldout], random_state=2026
    )
    select_indices = heldout[select_pos]
    confirm_indices = heldout[confirm_pos]
    model = make_model(n_estimators=1400, early_stopping_rounds=75)
    model.fit(df.iloc[train_indices], y[train_indices],
              eval_set=[(df.iloc[select_indices], y[select_indices])], verbose=False)
    xgb_select = model.predict_proba(df.iloc[select_indices])[:, 1]
    xgb_confirm = model.predict_proba(df.iloc[confirm_indices])[:, 1]

    weights = [0.0, 0.25, 0.5, 0.75, 1.0]  # XGBoost share; 0 = raw TabPFN
    selection = {
        str(weight): roc_auc_score(y[select_indices],
            weight * xgb_select + (1 - weight) * tabpfn[select_pos])
        for weight in weights
    }
    best_weight = max(weights, key=lambda weight: selection[str(weight)])
    confirm = {
        str(weight): roc_auc_score(y[confirm_indices],
            weight * xgb_confirm + (1 - weight) * tabpfn[confirm_pos])
        for weight in weights
    }
    # Paired, stratified bootstrap keeps the two models on identical sampled rows.
    rng = np.random.default_rng(2026)
    confirm_y = y[confirm_indices]
    positive = np.flatnonzero(confirm_y == 1)
    negative = np.flatnonzero(confirm_y == 0)
    blend_confirm = best_weight * xgb_confirm + (1 - best_weight) * tabpfn[confirm_pos]
    gains = []
    for _ in range(200):
        sample = np.concatenate((
            rng.choice(positive, len(positive), replace=True),
            rng.choice(negative, len(negative), replace=True),
        ))
        gains.append(roc_auc_score(confirm_y[sample], blend_confirm[sample])
                     - roc_auc_score(confirm_y[sample], tabpfn[confirm_pos][sample]))
    result = {
        "rows_train": len(train_indices),
        "rows_select": len(select_indices),
        "rows_confirm": len(confirm_indices),
        "xgb_best_iteration": model.best_iteration,
        "selection_auc_by_xgb_weight": selection,
        "selected_xgb_weight": best_weight,
        "confirmation_auc_by_xgb_weight": confirm,
        "confirmation_gain_vs_tabpfn": confirm[str(best_weight)] - confirm["0.0"],
        "gain_bootstrap_95pct": np.quantile(gains, [0.025, 0.975]).tolist(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
