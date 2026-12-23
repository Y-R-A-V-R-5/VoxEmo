# Roadmap, experiments, and how to present this project

## Honest assessment of the original notebook
Strong: separate val/test, scaler fit on train, fixed shapes, corrected BiLSTM input bug, checkpointing.
Gaps: random utterance split with 24 actors → **speaker leakage** (92% is speaker-dependent); a single seed; only weighted metrics;
one acted corpus; RAVDESS song files would be silently included if present; code in a notebook, no inference path.
Adding datasets helps only if evaluated across corpora; more files alone just increases leakage risk and class imbalance (CREMA-D ≈ 7.4k clips dominates).

## Current plan
Baseline `bilstm` + `mfcc-0/40/40`; suites `arch`, `features`, `coeffs`, `combine` (see README and `src/suites.py`).
Run them with 3 seeds, report mean ± std, then test the winner across corpora with `--protocol lodo`.

## Resume bullets (replace X with measured numbers)
* Built a config-driven SER pipeline over 4 corpora with dataset adapters, QC, speaker-independent and leave-one-corpus-out evaluation, and automated leakage checks.
* Designed a controlled ablation (architecture, 6 feature families, MFCC/mel coefficient ranges, correlation/PCA reduction) against a fixed baseline; best combination reached X macro-F1 vs Y for the best single family.
* Measured accuracy against parameters, training time and time-to-best-epoch; selected the deployed model on the validation Pareto trade-off.
* Shipped a FastAPI + browser app that explains the model: architecture, features, coefficient ranges, live feature heat-maps; pytest suite covering data, features, models, API.

## Interview talking points
Why speaker-independent? Why is MFCC partly redundant with log-mel? What does dropping c0 do? Why mean pooling over padded sequences? Why macro-F1 and UAR? Why fit scalers and filters on train only? What did unseen-corpus results show, and why?
