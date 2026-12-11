# Autofit issue draft: flag fragile gains from single-fold ensemble selection

Filed as [PriorLabs/autofit #31](https://github.com/PriorLabs/autofit/issues/31).

**11 December update:** [Prior Labs responded](https://github.com/PriorLabs/autofit/issues/31#issuecomment-7613236567) that accepting any positive validation gain is by design. They attribute the reversal more plausibly to my three-fold, single-fold validation setup and short search, and recommend at least five folds and 20 experiments. I followed that advice in the [100k rerun](README.md#experiment-3-rerun-after-reviewer-feedback), which scored 0.83582 publicly. The issue text below records my original proposal; it should not be read as an established Autofit defect.

## Summary

With `--single-fold`, Autofit selected a 2:1 categorical/raw TabPFN-4 ensemble after a **+0.000114 ROC AUC** gain on the one locked validation fold. That ensemble later scored **0.83541** on Kaggle's public test, while the raw baseline scored **0.83743**. The public reversal does not prove a code bug or identify its cause. It shows a practical weakness in the final-model workflow: a very small one-fold gain can be promoted to the final model without a prominent stability warning or an independent confirmation step.

The greedy ensemble's [selection code](https://github.com/PriorLabs/autofit/blob/main/plugins/autofit/src/autofit/core/ensemble.py) accepts any positive metric improvement. `--single-fold` is explicitly documented as faster and noisier. The request here is a warning or optional validation guard for this combination, not a claim that the score computation is wrong.

## Reproduce from public data

Environment: Autofit `0.1.0`, `tabpfn-client` `0.11.1`, TabPFN-4 `v4_default`; Kaggle [Playground S6E12 employee attrition](https://www.kaggle.com/competitions/playground-series-s6e12/data). Download `train.csv` and `test.csv` after joining the competition. No competition data is attached to this issue.

```python
import pandas as pd
from sklearn.model_selection import train_test_split

train = pd.read_csv("data/train.csv")
sample, _ = train_test_split(
    train, train_size=625_000, stratify=train["attrition"], random_state=42
)
sample.sort_values("id").to_csv("data/train_625k.csv", index=False)
```

Run a single-fold, three-split ROC AUC session with `id` dropped and a fixed test file:

```sh
autofit start data/train_625k.csv --target attrition --metric roc_auc \
  --drop id --cv-folds 3 --single-fold --max-iterations 3 \
  --test-set data/test.csv --approval --report-model none
```

After the raw baseline, steer the agent to test one change on the same fold:

```sh
autofit steer -s SESSION "On the same fixed validation fold, mark job_level, stock_option_level, education_level, performance_rating, work_life_balance_score, and manager_support_score as categorical for TabPFN-4. Keep every original column and other model setting unchanged. Report the exact ROC AUC delta versus raw TabPFN-4."
autofit wait -s SESSION
autofit approve -s SESSION
autofit wait -s SESSION
autofit results -s SESSION
```

`SESSION` is the ID printed by `autofit start`. Review the proposed code before `approve`. (`education_level` is already text; `work_life_balance_score` and `manager_support_score` have many floating values. I later corrected the categorical list in a third experiment; that correction scored worse.) The agent's exact code may vary, so the [saved session report](https://github.com/itsmarlo/tabpfn-autofit-advent-day3/blob/main/autofit-report-c75bb7-public.html) and [full case study](https://github.com/itsmarlo/tabpfn-autofit-advent-day3/blob/main/ENTRY.md) preserve the observed run.

## Observed

| Model | Same-fold ROC AUC | Kaggle public AUC |
| --- | ---: | ---: |
| Raw TabPFN-4 | 0.8352519053 | 0.83743 |
| Categorical experiment | 0.8353409295 | not submitted alone |
| Autofit final ensemble, categorical 2/3 + raw 1/3 | 0.8353663019 | 0.83541 |

The validation ensemble gain was only **0.0001143967**. The public score was **0.00202 lower** than the raw submission. Kaggle's public score uses only a subset of its hidden test set, so this is not a private-board conclusion or proof that the fold alone caused the reversal.

## Requested behavior

- Prominently mark a selected final model as **single-fold and unconfirmed** in `results` and the HTML report when `--single-fold` was used, especially when the gain is small.
- Offer an optional independent confirmation fold or repeated-CV check before choosing/refitting a final ensemble. A metric-aware threshold or uncertainty estimate would also help; a universal hard-coded AUC cutoff would not generalize to other metrics.
- Keep the raw baseline easy to select when the candidate's gain is inconclusive, and show both predictions/weights clearly.

This would make it harder to mistake an exact positive validation delta for a dependable improvement while preserving the current fast single-fold option.

## Current diagnostic status

The experiment completed on 3 December. At filing on 10 December, `autofit doctor` found the TabPFN token set but could not check API status; Claude Code 2.1.336 and uv 0.12.6 were available. The current shell had no Claude login and could not write to the default session directory because of its sandbox. Those current conditions were not the state during the completed experiment and are not the behavior reported in the issue.
