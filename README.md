# Speech Emotion Recognition: what do the models and the features actually learn?

CREMA-D, RAVDESS, SAVEE and TESS (6 shared emotions) with a controlled comparison of **architecture**, **voice feature
family**, **coefficient range** and **feature combination / redundancy reduction**, a research notebook, and a
multi-page web app that explains the deployed model.

## The baseline and the six models
Baseline = **`rnn` (basic SimpleRNN) + `mfcc-0/40/40`**, mean pooling. Change it in `configs/models.yaml` (`baseline:`).

| Preset | Cell | Notes |
|---|---|---|
| `rnn` | SimpleRNN, 1 layer | **baseline** |
| `deep_rnn` | SimpleRNN, 3 layers | depth without gating |
| `bilstm` | BiLSTM, 2 layers | |
| `bigru` | BiGRU, 2 layers | |
| `cnn_bilstm` | 2 conv blocks + BiLSTM | local patterns, then context |
| `cnn_bigru` | 2 conv blocks + BiGRU | |

## One split, one experiment per configuration
* **One fixed speaker-independent split** (`data.split.seed: 42`) for every experiment. The training seed only changes weight
  initialisation and batch order, so the spread over seeds is training noise and runs are directly comparable.
* **Experiment ids are deterministic**: `rnn__s42`, `bigru__s26`, `rnn__mel__s42`, `rnn__mfcc-0-13-40__s42`, `rnn__all6__corr0.9__s42`.
  The same configuration always gets the same id, so it is trained **once** and shared by every suite containing it
  (the baseline is also the `rnn` architecture run, the `mfcc` family run and the full-MFCC-range run: one experiment, four suites).
  Finished experiments are skipped, so an interrupted `benchmark.py` can simply be restarted. `--dry-run` shows the plan, `--force` retrains.
* **Parameters and latency are architecture properties**, so they are measured once per architecture
  (`python execute.py --stage profile` -> `reports/model_comparison/architecture_profile.csv`: same input, 1 CPU thread, median of 100+ runs),
  not re-measured in every experiment.

## Voice features and coefficient notation
Six families: `mfcc`, `mel`, `chroma`, `spectral`, `energy`, `pitch` (extras: `mfcc_delta`, `mfcc_delta2`, `voice_quality`).
Write a coefficient range as **`name-x/y/N`**: compute N, keep indices x to y-1 (Python slice, 0-based).

```
mfcc-0/13/40    classic MFCC-13           mfcc-1/13/40    same without c0 (level term)
mfcc-13/40/40   fine detail only          mel-0/32/64     lowest 32 of 64 mel bands
```
Features are cached per family, so a new combination or slice costs seconds. Redundancy reduction is configured in
`features.transform`: `corr_threshold` (drop columns correlated above it with an earlier kept column), `pca_components`,
`select_k`. All are fitted on training data only. See `configs/experiments/custom_example.yaml`.

## Run order
```bash
pip install -r requirements.txt
python execute.py --stage download && python execute.py --stage manifest
pytest -q
python benchmark.py all --dry-run                          # what would run, what is finished
python benchmark.py all --seeds 42 123 26                  # 21 unique configurations x 3 seeds
python tune.py --model <best_arch> --features <best_features>   # optional; then:
python execute.py --stage all --experiment configs/experiments/tuned_<model>.yaml --seeds 42 123 26
python execute.py --stage compare
jupyter lab notebooks/
python deploy.py --export && python deploy.py              # http://127.0.0.1:8000
```
Own feature set: `python execute.py --features mfcc-0/13/40 chroma pitch --corr 0.95 --model bigru`

Migrating results from the previous layout: `python migrate_experiments.py` (dry run) then `--apply`.

## Notebooks (one per experiment)
`01_audio_concepts_and_features` (what each feature is) · `02_experiment_architectures` · `03_experiment_features` ·
`04_experiment_coefficients` · `05_experiment_combination` · `06_summary_and_final_model`.
Each experiment notebook reports accuracy, total training time, time to best epoch, per-epoch time, convergence, per-emotion changes and the delta against the baseline.

## Outputs
* `reports/model_comparison/comparison_table.csv` (one row per unique configuration), `architecture_profile.csv`, plots under `reports/`
* `artifacts/experiments/<id>/record.json`: the per-run record (the comparison is rebuilt from these folders; there is no separate log)
* per run: total training time, **time to best epoch**, mean epoch time, epochs run, all metrics
* `reports/feature_analysis/<exp>/family_importance.png`: which family is most informative (train data only)
* `artifacts/experiments/<exp>/reduction.json`: exactly which columns were dropped as redundant

## Web app (`python deploy.py`)
Demo (record or upload, heat-maps of every feature), Architecture (layers, parameters, training curves, timing),
Voice features (families, coefficient ranges, reduction), Experiments (the comparison table). For Docker:
`python deploy.py --export`, then `docker build -t ser .`.

## Notes
* Speaker-independent splits throughout; TESS (2 speakers) and SAVEE (4, all male) give very small test sets.
* All four corpora are acted English speech. Check dataset licences before publishing a demo.
* Pitch (pYIN) is by far the slowest feature to extract.
