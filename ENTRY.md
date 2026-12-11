# Advent Day 3 case study: when Autofit adds almost nothing

**Competition:** [Kaggle Playground S6E12 employee attrition](https://www.kaggle.com/competitions/playground-series-s6e12)  
**Kaggle user:** itsMarlo  
**Public discussion:** [Autofit / TabPFN-4 case study](https://www.kaggle.com/competitions/playground-series-s6e12/discussion/764737)  
**Best public Autofit feature-search submission:** 0.83661 (200k pilot ensemble). The 625k raw model scored 0.83743; a later 625k Autofit ensemble scored 0.83541. My independently tested TabPFN/XGBoost blend scored 0.83756. A separate community stack reached 0.83899 but is not part of this entry's original modelling results.

Autofit did real work here: it turned my pay, promotion and stress ideas into separate, fold-safe experiments and built an ensemble. On the fixed 200k-row, three-fold pilot, that ensemble gained only **0.000057 ROC AUC** over raw TabPFN-4. The stronger public submission came from a separate 625k-row **raw** model, not from feature search.

| Step | Rows | Validation ROC AUC | Public ROC AUC | Interpretation |
| --- | ---: | ---: | ---: | --- |
| Raw TabPFN baseline | 200k | 0.834162, 3 folds | — | Pilot reference |
| Steered pay + promotion | 200k | 0.834200, same folds | — | +0.000038 |
| Steered stress interactions | 200k | 0.833984, same folds | — | Worse |
| All domain interactions | 200k | 0.833767, same folds | — | Worse |
| Autofit ensemble | 200k | **0.834219, same folds** | **0.83661** | +0.000057 vs raw |
| Larger raw TabPFN | 625k | 0.835252, 1 fold | **0.83743** | Separate run; no controlled CV comparison |

The pilot ensemble blended 67% pay/promotion with 33% baseline. Group pay medians were fitted only on each training fold. See the [pilot report](autofit-report-964d72-public.html) for every experiment and code diff, and the [larger raw-model report](autofit-report-c75bb7-public.html) for the second session.

## Second Autofit session: a validation gain that reversed

On 625,000 training rows, Autofit tested ordinal categorical markers and selected a 2:1 ensemble of that experiment and the raw TabPFN-4 baseline. Both were compared on the same single validation fold: **0.835366 ensemble versus 0.835252 raw** ROC AUC. The saved ensemble file passed the competition's ID and probability checks, but its 10 December 2026 public score was **0.83541**, below the raw model's **0.83743**. The second [session report](autofit-report-c75bb7-public.html) records the model choice. This reversal is evidence against trusting the tiny one-fold gain; the public board is itself a subset, so it does not identify a cause.

## Separate leaderboard context

On 10 December 2026, I ran a further **own TabPFN pipeline** experiment using the 625k session's raw TabPFN-4 OOF predictions. XGBoost trained on the same complementary 416,666 rows. I used half of the 208,334 held-out rows to select early stopping and a 25% XGBoost weight, then checked the other untouched half: **0.836613 blend vs 0.836453 raw** AUC, a +0.000159 gain. The [script](xgb_tabpfn_holdout.py) and [result](xgb_tabpfn_holdout_result.json) preserve the design and scores. The final 75% TabPFN / 25% XGBoost submission scored **0.83756 public**, +0.00013 over raw TabPFN's 0.83743. This is not an Autofit-generated experiment and does not establish a private-board gain.

On 10 December 2026, I validated and submitted the output of [goodpjw2008's public S6E12 community stack](https://www.kaggle.com/code/goodpjw2008/s6e12-part-4-265-oof-gentf-bag-lb-0-83899). Its 299,867 IDs matched the competition sample, with finite probabilities between 0 and 1. [My submission notebook](https://www.kaggle.com/code/itsmarlo/s6e12-community-stack-submission) records those checks. Public ROC AUC rose from 0.83743 to 0.83899, and rank moved from 732 to 33 at the time checked. This submission reused a public community model; it did **not** result from the Autofit experiments above. The public board is only a subset of the hidden test set.

The [public discussion draft](KAGGLE_DISCUSSION.md) includes a compact rerun recipe from competition CSVs through a checked submission file. It reproduces the setup, while exact agent experiments and scores may differ. The public leaderboard uses only part of the test set. The 625k run changed training size and validation together, so its higher public score is a useful lead, not proof that more rows caused the gain.

## Third Autofit session: rerun after reviewer feedback

A reviewer advised one fold of 8 instead of 3 folds, and at least 20 experiments. On 699,689 rows that cost about 982k TabPFN tokens per experiment (raw baseline 0.835341), so I reran on a stratified 100k sample: one fold of 8, 20 experiments, with `test.csv` as a fixed test set. Raw TabPFN-4 scored **0.833126**. The best experiment, education rank plus out-of-fold target encodings, scored **0.833295** (+0.000169). Autofit's four-way ensemble scored **0.833350** (+0.000224). Ten of 19 experiments beat raw. The [session report](autofit-report-5d65f0-public.html) has every diff. The submitted ensemble scored **0.83582 public ROC AUC** on 11 December 2026. A raw 100k public counterpart was not submitted, and the changed training size prevents a controlled comparison with the earlier runs.

## Autofit weakness and honest negatives

The stress interactions and combined features lost to raw TabPFN on the pilot folds. The pay/promotion blend's +0.000057 AUC gain is too small to trust. On the 625k session, Autofit chose a categorical ensemble after a +0.000114 one-fold gain, but the public score fell from 0.83743 raw to 0.83541; the corrected categorical-only experiment also scored below raw on that fold. I filed [issue #31](https://github.com/PriorLabs/autofit/issues/31) and opened [draft PR #32](https://github.com/PriorLabs/autofit/pull/32) proposing a warning. [Prior Labs responded](https://github.com/PriorLabs/autofit/issues/31#issuecomment-7613236567) that positive validation gains are accepted by design and recommended a stronger validation setup instead: at least five folds for a single-fold run and at least 20 experiments. The 100k rerun follows that advice; its smaller training set is a separate limitation. The public-board reversal does not prove a code defect or isolate its cause.
