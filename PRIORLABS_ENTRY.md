# Prior Labs Day 3 submission fields

- **Write-up URL:** https://github.com/itsmarlo/tabpfn-autofit-advent-day3
- **Kaggle username:** `itsMarlo`
- **Short description:**

  Track A — Autofit tested my fold-safe pay/promotion and stress ideas on Kaggle S6E12, then built a 200k ensemble: +0.000057 CV AUC, 0.83661 public. A 625k categorical Autofit ensemble gained +0.000114 on one fold but fell from 0.83743 raw to 0.83541 publicly. I filed PriorLabs/autofit issue #31 with a repro and a proposed single-fold warning. After reviewer feedback, I reran with one fold of 8 and 20 experiments on a 100k sample. Autofit's target-encoding ensemble scored 0.833350 against raw TabPFN-4's 0.833126 (+0.000224). Separately, my own TabPFN/XGBoost pipeline scored 0.83756 public, +0.00013 over raw. The repo has reports, code, exact scores and honest negatives. The 0.83899 community stack is attributed, not claimed as our model.

- **Video URL:** leave blank unless a walkthrough is recorded and published

The 10 December update points the entry to the dedicated Day 3 repo and links the public Kaggle discussion there.
