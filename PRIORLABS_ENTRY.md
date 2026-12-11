# Prior Labs Day 3 submission fields

- **Write-up URL:** https://github.com/itsmarlo/tabpfn-autofit-advent-day3
- **Kaggle username:** `itsMarlo`
- **Short description:**

  Track A — Autofit tested pay/promotion and stress ideas on Kaggle S6E12. Its 200k pilot ensemble gained +0.000057 CV AUC and scored 0.83661 public. A 625k categorical ensemble gained +0.000114 on one fold but fell to 0.83541 public versus 0.83743 for raw TabPFN. I filed issue #31 and opened draft PR #32 proposing a warning. Prior Labs explained that accepting positive validation gains is by design and recommended a stronger setup. I reran with one fold of 8 and 20 experiments on a 100k sample: Autofit's target-encoding ensemble gained +0.000224 AUC on its fold and scored 0.83582 public. The smaller training set and lack of a matched raw 100k public submission limit that comparison. My separate TabPFN/XGBoost blend scored 0.83756; the attributed 0.83899 community stack is not an Autofit result. The repo has the reports, steering and honest negatives.

- **Video URL:** leave blank unless a walkthrough is recorded and published

The 10 December update points the entry to the dedicated Day 3 repo and links the public Kaggle discussion there.
