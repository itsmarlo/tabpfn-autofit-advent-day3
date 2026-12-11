"""Check the fixed 5d65f0 baseline and four-member ensemble on all eight folds.

Requires the local Autofit session, TabPFN API access, and the same Autofit
installation used for the run. Results are checkpointed after each fit.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from autofit.core import pickling
from autofit.core import server_cv
from autofit.core.data import load_data


NAMES = (
    "001_baseline",
    "008_oof_target_enc",
    "010_no_sign_flip",
    "020_peer_deviation",
    "004_count_features",
)
MEMBERS = NAMES[1:]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, default=Path.home() / ".autofit/sessions/5d65f0")
    parser.add_argument("--output", type=Path, default=Path("outputs/eightfold_5d65f0"))
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    work = args.session / "work"
    experiments = next(work.glob("experiments_*"))
    X, y = load_data(str(work / "train.csv"), target="target")
    folds = list(StratifiedKFold(8, shuffle=True, random_state=42).split(X, y))
    args.output.mkdir(parents=True, exist_ok=True)

    # Reuse the exact original first-fold predictions; verify its split and scores.
    for name in NAMES:
        path = args.output / f"{name}_fold0.npz"
        original = experiments / name
        idx = np.load(original / "oof_indices.npy")
        proba = np.load(original / "oof_probas.npy")
        if proba.ndim == 3:
            proba = proba[0]
        if not np.array_equal(idx, folds[0][1]):
            raise ValueError(f"{name}: saved first fold differs from seed-42 split")
        if proba.shape != (len(idx), 2):
            raise ValueError(f"{name}: unexpected probability shape {proba.shape}")
        expected = json.loads((original / "result.json").read_text())["metrics"]["score"]
        actual = roc_auc_score(y.iloc[idx].eq("Yes"), proba[:, 1])
        if abs(actual - expected) > 1e-8:
            raise ValueError(f"{name}: saved AUC {actual} differs from {expected}")
        if not path.exists():
            np.savez_compressed(path, idx=idx, proba=proba)
        print(f"fold 1/8 {name}: {actual:.6f} (saved)", flush=True)

    first = folds[0][1]
    saved_probas = []
    for name in MEMBERS:
        with np.load(args.output / f"{name}_fold0.npz") as saved:
            saved_probas.append(saved["proba"][:, 1])
    first_ensemble_auc = roc_auc_score(y.iloc[first].eq("Yes"), np.mean(saved_probas, axis=0))
    if abs(first_ensemble_auc - 0.833350) > 1e-6:
        raise ValueError(f"Saved first-fold ensemble AUC differs: {first_ensemble_auc}")
    print(f"fold 1/8 selected ensemble: {first_ensemble_auc:.6f} (saved)", flush=True)

    if args.check_only:
        return

    for fold_no, (train_idx, val_idx) in enumerate(folds[1:], start=1):
        for name in NAMES:
            path = args.output / f"{name}_fold{fold_no}.npz"
            if path.exists():
                print(f"fold {fold_no + 1}/8 {name}: cached", flush=True)
                continue
            template = pickling.loads_elsewhere((experiments / name / "pipeline.pkl").read_bytes())
            # Use Autofit's original server CV path. Direct client fit/predict
            # consumed substantially more tokens on the first additional fold.
            (proba,), _ = server_cv.cross_val_predict_splits(
                template, X, y,
                [(0, fold_no, 8, train_idx, val_idx)],
                is_classification=True, workers=1, timeout_s=1800,
                unlabeled=True,
            )
            if proba.shape != (len(val_idx), 2) or not np.isfinite(proba).all():
                raise ValueError(f"{name}: invalid probabilities on fold {fold_no + 1}")
            np.savez_compressed(path, idx=val_idx, proba=proba)
            auc = roc_auc_score(y.iloc[val_idx].eq("Yes"), proba[:, 1])
            print(f"fold {fold_no + 1}/8 {name}: {auc:.6f}", flush=True)

    rows = []
    base_oof = np.full(len(y), np.nan)
    ensemble_oof = np.full(len(y), np.nan)
    for fold_no, (_, val_idx) in enumerate(folds):
        data = {}
        for name in NAMES:
            with np.load(args.output / f"{name}_fold{fold_no}.npz") as saved:
                if not np.array_equal(saved["idx"], val_idx):
                    raise ValueError(f"{name}: cached indices differ on fold {fold_no + 1}")
                data[name] = saved["proba"][:, 1]
        base = data[NAMES[0]]
        ensemble = np.mean([data[name] for name in MEMBERS], axis=0)
        labels = y.iloc[val_idx].eq("Yes")
        base_oof[val_idx] = base
        ensemble_oof[val_idx] = ensemble
        rows.append({"fold": fold_no + 1, "rows": len(val_idx),
                     "raw_auc": roc_auc_score(labels, base),
                     "ensemble_auc": roc_auc_score(labels, ensemble)})
    summary = {
        "session": "5d65f0", "selected_on_fold": 1,
        "note": "Ensemble membership was selected using fold 1; folds 2-8 are checks of that fixed choice.",
        "folds": rows,
        "raw_oof_auc": roc_auc_score(y.eq("Yes"), base_oof),
        "ensemble_oof_auc": roc_auc_score(y.eq("Yes"), ensemble_oof),
        "raw_unselected_auc": roc_auc_score(y.iloc[np.concatenate([v for _, v in folds[1:]])].eq("Yes"),
                                         base_oof[np.concatenate([v for _, v in folds[1:]])]),
        "ensemble_unselected_auc": roc_auc_score(y.iloc[np.concatenate([v for _, v in folds[1:]])].eq("Yes"),
                                              ensemble_oof[np.concatenate([v for _, v in folds[1:]])]),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
