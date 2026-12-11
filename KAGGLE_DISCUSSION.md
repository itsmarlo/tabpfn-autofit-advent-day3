# Autofit + TabPFN-4 on S6E12: 20 experiments and a validation lesson

I used Autofit on [Playground S6E12 employee attrition](https://www.kaggle.com/competitions/playground-series-s6e12). The interesting result was a near miss: Autofit tested my domain ideas with fold-safe transformations, but its best 200k-row ensemble improved raw TabPFN-4 by only **0.000057 ROC AUC**. A separate raw-feature model trained on more rows scored higher on Kaggle. That later result is a different experiment, not an Autofit feature-search gain.

## The result in one table

| Step | Training rows | Validation | ROC AUC | Public Kaggle AUC | What changed |
| --- | ---: | --- | ---: | ---: | --- |
| 1. Raw TabPFN-4 baseline | 200,000 | 3-fold CV | 0.834162 | — | Original 27 features; `id` dropped |
| 2. Pay + promotion features | 200,000 | Same 3 folds | 0.834200 | — | Pay relative to role/level and promotion delay relative to tenure; fold-safe medians |
| 3. Stress/engagement interactions | 200,000 | Same 3 folds | 0.833984 | — | Burnout, overtime, engagement and manager support; worse |
| 4. All domain interactions | 200,000 | Same 3 folds | 0.833767 | — | Combined feature ideas; worse |
| 5. Autofit ensemble | 200,000 | Same 3 folds | **0.834219** | **0.83661** | 67% pay/promotion experiment + 33% raw baseline |
| 6. Larger raw TabPFN-4 | 625,000 | 1 fold | 0.835252 | **0.83743** | More rows, no engineered features |

**Read rows 1–5 as the controlled comparison.** The ensemble gained 0.000057 AUC over the raw baseline on the same folds; that is too small to treat as a reliable improvement. Row 6 uses a different training size and validation protocol, so its validation AUC is not comparable with rows 1–5. Its public score is 0.00082 above the pilot submission, but the public leaderboard is only a subset of the hidden test set and does not isolate the effect of more rows. Rank was 296 when checked on 3 December 2026; it can move.

## What I asked Autofit to do

I suggested pay relative to a person's job role and level, and time since promotion relative to tenure. I also suggested burnout, overtime, engagement, work-life balance and manager-support interactions. Autofit separated the ideas, learned group pay medians inside each training fold, scored each experiment on locked folds, and blended only the useful candidate with the baseline. The [200k session report](https://storage.googleapis.com/kaggle-forum-message-attachments/3563836/56383/autofit-report-964d72-public.html) shows the code diffs and ensemble weights; the [complete 625k Autofit session report](https://github.com/itsmarlo/tabpfn-autofit-advent-day3/blob/main/autofit-report-c75bb7-public.html) documents all three experiments and the final ensemble. The earlier baseline-only attachment has been replaced with the complete report below. The stress features losing is part of the result, not a feature to hide.

## Rerun the pilot

1. Download `train.csv`, `test.csv` and `sample_submission.csv` from the [competition data page](https://www.kaggle.com/competitions/playground-series-s6e12/data) into a `data/` folder. Install [Autofit](https://docs.priorlabs.ai/autofit/installation), sign in with `autofit login`, and run `autofit doctor`. The script needs pandas and scikit-learn in your Python environment.
2. Make the same 200,000-row stratified pilot and start an approval-gated run:

```sh
python - <<'PYTHON'
import pandas as pd
from sklearn.model_selection import train_test_split
train = pd.read_csv('data/train.csv')
pilot, _ = train_test_split(train, train_size=200_000,
                            stratify=train['attrition'], random_state=42)
pilot.sort_values('id').to_csv('data/train_pilot.csv', index=False)
PYTHON
autofit start data/train_pilot.csv --target attrition --metric roc_auc \
  --drop id --cv-folds 3 --max-iterations 4 --test-set data/test.csv \
  --approval --context "Predict employee attrition; compare each feature idea with raw TabPFN."
```

3. Use the session ID printed by `autofit start`. After the baseline, steer the run with: `autofit steer -s SESSION "Test pay relative to job_role and job_level with medians fitted inside each training fold, and years since promotion relative to tenure. Separately test burnout, overtime, engagement, work-life balance and manager support interactions."` Use `autofit wait -s SESSION` and `autofit approve -s SESSION` as it pauses. Review the diffs and scores before approving each experiment. Then run `autofit results -s SESSION` and `autofit predict -s SESSION data/test.csv -o outputs/predictions.csv`.
4. Convert `proba_Yes` to Kaggle's `id,attrition` format, checking IDs and probability bounds:

```sh
python - <<'PYTHON'
import pandas as pd
sample = pd.read_csv('data/sample_submission.csv')
pred = pd.read_csv('outputs/predictions.csv')
assert {'id', 'proba_Yes'} <= set(pred.columns)
assert len(pred) == len(sample)
assert pred['id'].equals(sample['id'])
assert pred['proba_Yes'].between(0, 1).all()
sample['attrition'] = pred['proba_Yes']
sample.to_csv('outputs/submission.csv', index=False)
PYTHON
```

This recreates the **protocol**, not the exact agent choices or score. The complete reports in the Day 3 repo record the original experiments. The 625k run needs a larger API budget and changes the validation design, so it is a separate follow-up, not part of this controlled pilot.

**Takeaway:** For this table and budget, Autofit's strongest contribution was an auditable test of plausible feature ideas. The resulting ensemble was effectively tied with the raw TabPFN-4 baseline. I would spend the next experiment on a controlled same-fold training-size comparison before claiming that more rows are the cause of the public-score difference.

## 625k Autofit follow-up — validation gain did not transfer

In the second Autofit session, the agent tested ordinal categorical markers and chose a **2:1 blend of that experiment with the raw TabPFN-4 baseline**. On the same single validation fold, ROC AUC rose from **0.835252 raw to 0.835366 ensemble** (+0.000114). I submitted the saved ensemble predictions on 10 December: **0.83541 public ROC AUC**, below the raw model's **0.83743**. The [complete 625k session report](https://github.com/itsmarlo/tabpfn-autofit-advent-day3/blob/main/autofit-report-c75bb7-public.html) records the experiments and final ensemble; the corrected report is re-attached below. This is a genuine Autofit-generated submission with no community-stack predictions. The single-fold gain did not generalize to this public test subset; it does not establish why. The 200k pilot ensemble remains the best submitted Autofit feature-search result here at **0.83661**.

I filed [PriorLabs/autofit issue #31](https://github.com/PriorLabs/autofit/issues/31) with a public-data repro and a request for a warning or confirmation fold when a tiny single-fold gain becomes the final model. The score reversal itself does not prove a code defect.

## Update: rerun with a stronger validation setup

Thanks to [Prior Labs' feedback on the validation design](https://github.com/PriorLabs/autofit/issues/31#issuecomment-7613236567). Three folds train each model on only 2/3 of the rows, and the 625k run used a single fold of that kind. The suggestion was: for a single fold, split into at least 5 folds (Autofit defaults to 8) and run 20+ experiments, rather than add a significance warning. Treating a positive validation gain as an improvement is by design. I opened [draft PR #32](https://github.com/PriorLabs/autofit/pull/32) before that reply; it remains a proposal, not an accepted fix.

A full-data run (699,689 rows, one fold of 8) scored **0.835341** for raw TabPFN-4. Each experiment cost about 982k TabPFN tokens, so only about 5 fit in my daily quota. I therefore reran on a stratified **100k** sample with **one fold of 8** (87.5k train / 12.5k validation), **20 experiments**, and `test.csv` as a fixed test set:

| Model | One-fold-of-8 ROC AUC | vs raw |
| --- | ---: | ---: |
| Raw TabPFN-4 | 0.833126 | — |
| Best: education rank + out-of-fold target encodings (role, role × level, dept × work mode) | 0.833295 | +0.000169 |
| Autofit ensemble (25% each: best, best without sign flips, + peer-median gaps, + frequency counts) | **0.833350** | +0.000224 |

10 of 19 experiments beat raw. Frequency counts, pay ratios, a logistic-regression risk feature and several TabPFN preprocessing settings did not. I submitted the final ensemble on 11 December: **0.83582 public ROC AUC**. That is above the earlier 625k categorical ensemble's 0.83541 but below the 200k pilot's 0.83661. Training size and validation setup differ, so those comparisons do not isolate the effect of the new setup. I did not submit the 100k raw baseline publicly; the +0.000224 gain is a within-fold result. [Complete 20-experiment session report](https://github.com/itsmarlo/tabpfn-autofit-advent-day3/blob/main/autofit-report-5d65f0-public.html).

## New own TabPFN pipeline: small confirmed blend gain

**New own-pipeline result, separate from Autofit feature search:** I tested a 75% raw TabPFN-4 / 25% XGBoost blend. XGBoost trained on the same 416,666 rows as the saved 625k-session TabPFN validation model. Half of the 208,334 held-out rows selected the tree stopping point and blend weight; the other half was untouched for confirmation. AUC improved from **0.836453 raw to 0.836613 blend** on confirmation (+0.000159). After fitting XGBoost on all 625k rows, the submitted blend scored **0.83756 public**, versus **0.83743 raw** (+0.00013). [Code and exact scores](https://github.com/itsmarlo/tabpfn-autofit-advent-day3) are in the repo. This is my own TabPFN pipeline, **not an Autofit-generated experiment**, and the public result does not guarantee a private-board gain.

## Separate community benchmark (not the Autofit entry)

My best public score is now **0.83899 (rank 33)**, up from **0.83743 (rank 732 immediately before submission)**. I validated the 299,867-row output of [goodpjw2008's public community stack](https://www.kaggle.com/code/goodpjw2008/s6e12-part-4-265-oof-gentf-bag-lb-0-83899) against the competition sample and submitted it through [this reproducible notebook](https://www.kaggle.com/code/itsmarlo/s6e12-community-stack-submission). This is a separate, attributed community-model result. **Autofit did not produce the 0.83899 predictions**, so the controlled Autofit conclusion above is unchanged. The public score uses only part of the hidden test set and does not establish a final private-board ranking.
