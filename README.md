# Autofit on Kaggle S6E12: a near tie with raw TabPFN-4

**Start with the [public case study](https://www.kaggle.com/competitions/playground-series-s6e12/discussion/764737).** Autofit tested fold-safe pay, promotion and stress features on a 200,000-row pilot. Its best three-fold ensemble gained only **0.000057 ROC AUC** over the raw TabPFN-4 baseline. A separate 625,000-row raw model scored higher publicly, but used a different validation setup.

**Autofit results:** The 200k pilot ensemble scored **0.83661** publicly. A second 625k Autofit session found an ordinal categorical experiment and blended it 2:1 with the raw baseline. On one fixed fold, the ensemble improved ROC AUC from **0.835252 to 0.835366**, yet scored only **0.83541** publicly versus **0.83743** for the raw 625k model. The validation gain did not transfer to the public subset; see [ENTRY.md](ENTRY.md) and the [second session report](autofit-report-c75bb7-public.html). Autofit produced the experiments and the submitted predictions.

| Pilot, same three folds | ROC AUC |
| --- | ---: |
| Raw TabPFN-4 | 0.834162 |
| Pay + promotion | 0.834200 |
| Stress interactions | 0.833984 |
| All domain interactions | 0.833767 |
| Autofit ensemble | **0.834219** |

The larger raw model scored **0.835252** on one fold and **0.83743** publicly. Its validation score is not a controlled comparison with the pilot. See [ENTRY.md](ENTRY.md) for the full six-row table, [KAGGLE_DISCUSSION.md](KAGGLE_DISCUSSION.md) for the published rerun recipe, and the [pilot](autofit-report-964d72-public.html) and [larger raw-model](autofit-report-c75bb7-public.html) reports for experiment details. [WALKTHROUGH_SCRIPT.md](WALKTHROUGH_SCRIPT.md) is a ready-to-record 90-second walkthrough.

**Separate leaderboard context:** A later [public community stack](https://www.kaggle.com/code/goodpjw2008/s6e12-part-4-265-oof-gentf-bag-lb-0-83899) reached **0.83899, rank 33** through [this submission notebook](https://www.kaggle.com/code/itsmarlo/s6e12-community-stack-submission). It is **not** an Autofit result and is excluded from the Autofit comparisons above. Public rank may differ from the final private ranking.

## Local files

Download the competition's `train.csv`, `test.csv` and `sample_submission.csv` into ignored `data/`. The public discussion contains a self-contained sample → Autofit → checked submission recipe. The local equivalents are:

```sh
python prepare_pilot.py
~/.autofit/bin/autofit start data/train_pilot.csv --target attrition --metric roc_auc \
  --drop id --cv-folds 3 --max-iterations 4 --test-set data/test.csv --approval
```

Steer and approve the experiments as described in the public discussion. After `autofit predict -s SESSION data/test.csv -o outputs/autofit_predictions.csv`, run `python make_submission.py` to check IDs and write `outputs/submission_autofit.csv`. `baseline.py` is a separate histogram-gradient-boosting reference, not the raw TabPFN baseline in the table.

`data/` and `outputs/` are excluded from Git. Exact agent choices may vary on rerun; the HTML reports preserve the original experiment diffs and scores. The earlier `thinking_resume.py` is exploratory follow-up work and was not part of this Advent entry.
