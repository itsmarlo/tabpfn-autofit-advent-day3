# 90-second walkthrough script

**0:00–0:15 — Show the case-study title and results table.** “I used Autofit on Kaggle's employee attrition table to ask whether domain feature search improves a strong raw TabPFN-4 baseline.”

**0:15–0:40 — Point to rows 1–5.** “The baseline was 0.834162 AUC on three fixed folds. I steered Autofit toward pay relative to role and level, promotion delay, and stress interactions. It tested them separately with fold-safe pay medians. Stress interactions lost. The best pay experiment gained only 0.000038.”

**0:40–0:58 — Open the pilot Autofit report and show the experiment diffs and ensemble weights.** “Autofit blended the pay experiment with the baseline. Final AUC was 0.834219, only 0.000057 above raw TabPFN. This is a near tie, not a meaningful win.”

**0:58–1:15 — Return to row 6 and the public scores.** “A later 625,000-row raw TabPFN run scored 0.83743 publicly, above the pilot's 0.83661. Its validation used one fold, so I cannot attribute the difference cleanly to training size.”

**1:15–1:30 — Show the rerun commands in the discussion.** “You can download the competition CSVs, create the same stratified pilot, run Autofit with locked folds, inspect each change and generate a checked Kaggle submission. My takeaway: the experiment harness was valuable even when the features were not.”

Record the table, report and terminal commands at readable zoom. Publish the recording, then add its URL to `PRIORLABS_ENTRY.md` and the public discussion.
