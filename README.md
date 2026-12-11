# Advent Day 3: what Autofit learned on Kaggle S6E12

This is my [Prior Labs Advent Day 3](https://platform.priorlabs.ai/advent/day/3) Track A case study on [Kaggle's employee-attrition competition](https://www.kaggle.com/competitions/playground-series-s6e12). I asked whether **Autofit could improve raw TabPFN-4** by testing ideas about pay, promotion and stress. Autofit ran the modelling experiments and made predictions. The first run ended in a near tie; a small validation gain in the second run reversed on Kaggle's public test. A third run followed reviewer feedback on the validation setup: one fold of 8 and 20 experiments.

The target is the probability that an employee leaves. Kaggle scores predictions by ROC AUC: higher means the model ranks leavers ahead of non-leavers more often. I kept Kaggle's test labels hidden and used validation rows from the training set to choose models. The public leaderboard uses only part of the hidden test set, so its score and rank are not the final result.

## Experiment 1: a 200,000-row pilot

I took a stratified 200,000-row sample from the competition training data and dropped `id`, which is a row identifier. Autofit compared ideas on the **same three validation folds**:

| Model or feature idea | Three-fold validation AUC | Public Kaggle AUC |
| --- | ---: | ---: |
| Raw TabPFN-4 baseline | 0.834162 | Not submitted separately |
| Pay relative to job role/level, plus promotion delay | 0.834200 | Not submitted separately |
| Burnout, overtime, engagement and support interactions | 0.833984 | Not submitted separately |
| All domain interactions together | 0.833767 | Not submitted separately |
| Autofit ensemble: 67% pay/promotion + 33% raw | **0.834219** | **0.83661** |

I steered Autofit toward pay relative to a person's job role and level, time since promotion relative to tenure, and stress-related interactions. It tested these separately, fitted group pay medians **inside each training fold** to avoid leaking validation data, and blended the one useful candidate with the baseline. The ensemble beat raw TabPFN-4 by **0.000057 AUC** on the same folds. That difference is too small to call a dependable improvement; the stress features made validation worse. The [pilot session report](autofit-report-964d72-public.html) records the experiments, code changes and ensemble weights.

## Experiment 2: 625,000 rows and categorical steering

I ran a separate Autofit session on 625,000 rows to check a larger-data setup. Autofit tested whether explicitly treating low-cardinality ordinal columns as categorical helped TabPFN-4. It selected a **2:1 blend of that experiment and the raw baseline**. This run used one fixed validation fold, so its validation numbers cannot be compared directly with the three-fold pilot.

| 625k model | One-fold validation AUC | Public Kaggle AUC |
| --- | ---: | ---: |
| Raw TabPFN-4 baseline | 0.835252 | **0.83743** |
| Autofit categorical ensemble | **0.835366** | 0.83541 |

The ensemble gained **0.000114 AUC** on its validation fold but lost **0.00202 AUC** against raw TabPFN-4 on the public test. I submitted the saved Autofit ensemble on 10 December 2026 after checking that its 299,867 IDs matched Kaggle's sample and that every probability was finite and between 0 and 1. This reversal shows that the tiny one-fold gain did not transfer to the public subset; it does not tell us whether the cause was fold selection, the categorical choices or public-test variation. The [second session report](autofit-report-c75bb7-public.html) records Autofit's choices and scores.

## Follow-up: an independently tested TabPFN blend

I tested whether a small XGBoost component complements the **raw** 625k TabPFN-4 model. This is my own TabPFN pipeline experiment, **not an Autofit-generated experiment**. It uses the saved raw TabPFN out-of-fold predictions from the second session. XGBoost trained on exactly the complementary 416,666 rows. I split the 208,334 held-out rows in half: one half selected XGBoost's stopping point and a weight from `{0, 0.25, 0.5, 0.75, 1}`; the other half was untouched until confirmation.

| Held-out slice | Raw TabPFN-4 AUC | 75% TabPFN + 25% XGBoost AUC | Gain |
| --- | ---: | ---: | ---: |
| Select, 104,167 rows | 0.834045 | 0.834204 | +0.000159 |
| Confirm, 104,167 rows | 0.836453 | 0.836613 | +0.000159 |

The paired stratified bootstrap 95% interval for the confirmation gain is **+0.000063 to +0.000260 AUC** (200 resamples). I then fitted XGBoost on all 625k rows, kept the preselected 25% weight, and submitted the blend. It scored **0.83756 public AUC**, a **+0.00013** gain over the raw TabPFN submission's 0.83743. This is a modest public-subset gain, not a final private-board result. [The holdout script](xgb_tabpfn_holdout.py), [saved summary](xgb_tabpfn_holdout_result.json) and [submission builder](make_xgb_tabpfn_submission.py) document the test and final fit. Rerunning the analysis requires the original 625k Autofit session's raw baseline OOF files and predictions, which are not redistributed with Kaggle data. The blend never includes the public community stack.

## Experiment 3: rerun after reviewer feedback

A reviewer pointed out that the first two runs had a weak validation design. Three folds train on only 2/3 of the rows, and the 625k run scored on a single fold of that kind. Their advice: if you use one fold, split into at least 5 folds (Autofit's default is 8), so each model trains on most of the data; run at least 20 experiments; and do not expect a significance warning to fix a weak validation setup. They also noted that the public leaderboard is only 20% of the test set.

I first tried that on all 699,689 rows (session 60753b, one fold of 8). Its raw TabPFN-4 baseline scored **0.835341**, but one experiment cost about 982,000 TabPFN tokens against a 5M daily quota. That meant about 5 experiments a day, so I stopped it. I reran on a new stratified **100,000-row** sample (`prepare_pilot.py --rows 100000`, seed 42) with **one fold of 8** (87,500 training rows, 12,500 validation rows) and **20 experiments**. That run cost about 28,000 tokens per experiment. Kaggle's `test.csv` was given as a fixed test set, so features could use its unlabelled rows. I ran no approval step this time and only gave Autofit context: the earlier results, the feedback, and a request to explore broadly while keeping group statistics fold-safe.

| Session 5d65f0, one fold of 8 | Validation ROC AUC | vs raw |
| --- | ---: | ---: |
| 001 Raw TabPFN-4 baseline | 0.833126 | — |
| 006 `education_level` as an ordered rank | 0.833174 | +0.000048 |
| 008 Education rank + out-of-fold target encodings of `job_role`, role × level, department × work mode | **0.833295** | +0.000169 |
| 010 As 008, TabPFN sign flips off | 0.833293 | +0.000167 |
| 020 As 008, plus gaps from role × level peer medians | 0.833199 | +0.000073 |
| 004 Value-frequency counts over train + test rows | 0.833110 | −0.000016 |
| 005 Pay relative to role/level and tenure ratios | 0.832905 | −0.000221 |
| 012 Logistic-regression risk score as a feature | 0.832947 | −0.000179 |
| **Autofit ensemble: 25% each of 008, 010, 020, 004** | **0.833350** | +0.000224 |

Ten of the 19 experiments after the baseline scored above it; nine did not. The [session report](autofit-report-5d65f0-public.html) has all 20 experiments with their code diffs. Autofit's own closing note says nothing clearly beat raw TabPFN-4. It found changes that add nothing still moving the score by about −0.0003 to +0.0001 on this 12,500-row fold. It also noticed that `total_working_years` is a whole number in 49.6% of rows, against about 10% for other one-decimal columns, which suggests two generation modes; flagging this did not help TabPFN. The ensemble was refitted on all 100k rows and its test predictions passed the same ID and probability checks (`outputs/submission_autofit_5d65f0.csv`). Submitted on 11 December 2026, it scored **0.83582 public ROC AUC**. This is above the earlier 625k categorical ensemble's 0.83541 but below the 200k pilot's 0.83661; different training sizes and validation setups prevent a controlled comparison. No raw 100k public submission was made, so the +0.000224 validation gain has no matched public-baseline test.

This rerun tests the recommended split proportion and search depth within the available token budget. Because it trains on 87,500 rows per experiment rather than the larger run's hundreds of thousands, its score cannot verify the full-data public-score estimate in the feedback or isolate the effect of the validation change.

## What I told Autofit, and what changed because of it

Both sessions started from raw TabPFN-4 with only `id` dropped. Each later experiment came from my steering, and the session reports show the code diff Autofit wrote for each one.

**200k pilot ([report](autofit-report-964d72-public.html), 3 fixed folds).** My session context described the data (independent employees, stratified folds, ROC AUC on probability of Yes) and pointed at burnout, engagement, overtime, work-life balance, manager support, tenure, salary and promotion history. After the baseline, I told Autofit to try pay relative to job role and level, plus promotion stagnation relative to tenure, with group statistics computed on training rows only. I also asked it to try the stress interactions and report which helped.

| | Before steering | After steering |
| --- | --- | --- |
| What Autofit built | Raw TabPFN-4, 0.834162 | Its own combined interactions (0.833767); an isolated pay/promotion experiment with medians fitted inside each fold (0.834200); separate stress interactions (0.833984) |
| What it kept | — | 67% pay/promotion + 33% raw ensemble, **0.834219** (+0.000057); stress features dropped |

**625k session ([report](autofit-report-c75bb7-public.html), 1 fixed fold).** I asked for one isolated change: mark low-cardinality ordinal columns as categorical for TabPFN-4. My first list was wrong. `education_level` is already a string, and `work_life_balance_score` and `manager_support_score` have about 90 float values each. I sent a correction and asked for a rerun with only `job_level`, `stock_option_level` and `performance_rating` marked.

| Experiment | One-fold AUC | vs raw |
| --- | ---: | ---: |
| 001 Raw TabPFN-4 | 0.835252 | — |
| 002 My first list (6 columns, including the two float scores) | 0.835341 | +0.000089 |
| 003 Corrected list (3 true ordinal integers) | 0.835212 | −0.000040 |
| Autofit ensemble: 67% of 002 + 33% raw | **0.835366** | +0.000114 |

The steering clearly changed what Autofit built. Without it, the 625k session would have ended at the raw baseline, which is where the original report snapshot stopped. It did not produce a dependable gain, though. The corrected categorical list scored below raw, so the ensemble's small validation gain rests on the experiment that treated two float scores as categories. On Kaggle's public test, that ensemble scored 0.83541, against 0.83743 for raw TabPFN-4.

**Experiment 3 (100k, one fold of 8).** I did no per-experiment steering. The session context gave Autofit the earlier results (pay ratios and stress interactions were weak; categorical marking hurt) and asked it to explore count features, group statistics, binning and TabPFN settings. It retested pay relative to role/level anyway (005, −0.000221 against raw) and moved on to target encodings, which made up most of the final ensemble.

## What did not work

- Stress/engagement features and the combined domain features both lost to raw TabPFN-4 on the pilot's locked folds. The pay/promotion blend gained only **0.000057 AUC**, too little to call a dependable improvement.
- The 625k Autofit categorical ensemble gained **0.000114 AUC** on one fold, then scored **0.83541 public**, below the raw model's **0.83743**. The corrected experiment marking only `job_level`, `stock_option_level` and `performance_rating` categorical scored **0.835212**, also below the same-fold raw baseline's **0.835252**.
- The later XGBoost blend's **+0.00013 public AUC** is modest. It did not beat the separate attributed community stack, and the private leaderboard may rank it differently.

I initially interpreted the small gain as a model-selection weakness and filed [issue #31](https://github.com/PriorLabs/autofit/issues/31) with a [repro summary](AUTOFIT_WEAKNESS.md). I also opened [draft PR #32](https://github.com/PriorLabs/autofit/pull/32) to show a warning for gains below 0.001 ROC AUC. The PR passes 1,223 tests but has not been accepted. The public-score reversal does **not** prove a code defect or isolate the cause.

[Prior Labs clarified](https://github.com/PriorLabs/autofit/issues/31#issuecomment-7613236567) that accepting any positive validation gain is by design. Their diagnosis is that my three-fold, single-fold setup and three experiments were not robust enough; they recommend at least five folds (eight by default) and at least 20 experiments. They do not expect a significance estimate to help. Experiment 3 follows that advice while documenting the 100k-sample tradeoff. The issue and draft PR remain open for the maintainers to decide.

## What the experiments mean

Autofit did real work: it turned my suggestions into separate, auditable tests and built the submitted ensembles. **The best submitted Autofit feature-search score is 0.83661** from the 200k pilot; the 100k rerun reached **0.83582**. The 625k raw baseline reached 0.83743, and my separate TabPFN/XGBoost blend reached **0.83756**. These runs differ in training size and validation design, so their public scores cannot isolate either effect. I would test training size on the same folds before claiming a benefit, and require a larger repeatable gain before adopting either engineered feature set.

My account later reached **0.83899, rank 33** using [goodpjw2008's public community stack](https://www.kaggle.com/code/goodpjw2008/s6e12-part-4-265-oof-gentf-bag-lb-0-83899), checked and submitted through [this notebook](https://www.kaggle.com/code/itsmarlo/s6e12-community-stack-submission). **Autofit did not produce that submission.** It is leaderboard context, not evidence that Autofit improved the model. The [Kaggle discussion](https://www.kaggle.com/competitions/playground-series-s6e12/discussion/764737) and [full entry](ENTRY.md) keep these results separate.

## Reproduce the pilot

Download the competition's `train.csv`, `test.csv` and `sample_submission.csv` into ignored `data/`. Install [Autofit](https://docs.priorlabs.ai/autofit/installation), sign in with `autofit login`, and run `autofit doctor`. The scripts also need pandas and scikit-learn. Then:

```sh
python prepare_pilot.py
autofit start data/train_pilot.csv --target attrition --metric roc_auc \
  --drop id --cv-folds 3 --max-iterations 4 --test-set data/test.csv --approval
```

Use the session ID returned by `autofit start`. Steer and approve the experiments as described in the [public discussion](https://www.kaggle.com/competitions/playground-series-s6e12/discussion/764737), which has the exact prompts and commands. When the run finishes:

```sh
mkdir -p outputs
autofit results -s SESSION
autofit predict -s SESSION data/test.csv -o outputs/autofit_predictions.csv
python make_submission.py
```

To rerun Experiment 3 (no steering needed; it uses about 570k TabPFN tokens):

```sh
python prepare_pilot.py --rows 100000 --output data/train_100k.csv
autofit start data/train_100k.csv --target attrition --metric roc_auc \
  --drop id --cv-folds 8 --single-fold --max-iterations 20 \
  --test-set data/test.csv --context "Kaggle S6E12 employee attrition; ..."
autofit predict -s SESSION data/test.csv -o outputs/autofit_5d65f0_predictions.csv
python make_submission.py --predictions outputs/autofit_5d65f0_predictions.csv \
  --output outputs/submission_autofit_5d65f0.csv
```

The full context text is in the [Experiment 3 report](autofit-report-5d65f0-public.html). `make_submission.py` checks IDs and probability bounds, then writes `outputs/submission_autofit.csv` by default. This reruns the **protocol**, not the agent's exact choices or scores; the two public HTML reports preserve the original sessions. `data/` and `outputs/` are excluded from Git. `baseline.py` is a separate histogram-gradient-boosting reference, not the raw TabPFN-4 baseline in the tables.
