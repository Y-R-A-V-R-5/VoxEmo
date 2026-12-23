# SER Research Report

**VoxEmo: A Comparative Study of Acoustic Representations and Recurrent Neural Networks for Speech Emotion Recognition**
***A Comparative Study of Acoustic Feature Representations and Recurrent Neural Architectures for Speech Emotion Recognition Across Multiple Datasets***

Report date: 23 December 2026

> **How to read the numbers**
> - **(s42)** means a single-seed result, taken from your executed notebooks and `comparison_table.csv`.
> - **(3 seeds)** means recomputed for this report from the saved `by_dataset_test.csv` and `by_speaker_test.csv` files of seeds 42, 123 and 26. These are *not* notebook outputs. Seed 42 accuracy recomputed this way matches the comparison table for all 21 configurations.
> - **Accuracy** is pooled over all 2,629 test clips. **Speaker F1** is macro-F1 computed per test speaker, then averaged over the 20 speakers. **Test F1** is pooled macro-F1. They are different metrics and can rank models differently.
> - Cross-dataset (leave-one-dataset-out) experiments have **not been executed**.

## 1. Abstract
Twenty-one configurations were compared on four acted English emotion corpora (11,311 clips, six emotions) using one fixed speaker-independent split. CNN-BiLSTM with 40 MFCCs gave the highest and most stable three-seed accuracy (0.599 ± 0.006). Feature families differed strongly: mel and MFCC far outperformed pitch. Several rankings seen with one seed did not hold over three. The model currently selected for deployment, CNN-BiGRU, was chosen on seed-42 validation F1 and should be treated as provisional. Generalisation to an unseen corpus is untested.

## 2. Introduction
Speech Emotion Recognition (SER) predicts an emotion label from the sound of an utterance. This project compares what goes into a model (acoustic features), what the model is (recurrent architectures) and what each choice costs.

## 3. Research motivation
A larger model or feature set is not automatically better. Each choice should be justified by performance, cost and stability, so it can be defended in an interview or research discussion.

## 4. Problem statement
Given a short speech clip from an unseen speaker, classify it as angry, disgust, fearful, happy, neutral or sad, and determine which representation and model do this with a reasonable cost.

## 5. Research objectives
Compare feature families, coefficient ranges, combinations, redundancy reduction and architectures; study per-emotion difficulty; test cross-dataset generalisation; select a final model.

## 6. Datasets
| Corpus | Clips | Speakers | Angry | Disgust | Fearful | Happy | Neutral | Sad | Main limitation |
|---|---|---|---|---|---|---|---|---|---|
| CREMA-D | 7,437 | 91 | 1271 | 1271 | 1270 | 1271 | 1086 | 1268 | Acted; largest, so it dominates training |
| RAVDESS | 1,055 | 24 | 192 | 192 | 192 | 191 | 96 | 192 | Two fixed sentences; few neutral clips |
| SAVEE | 420 | 4 | 60 | 60 | 60 | 60 | 120 | 60 | Male British speakers only |
| TESS | 2,399 | 2 | 400 | 400 | 400 | 400 | 399 | 400 | Two female speakers only |

![dataset class balance](figures/dataset_class_balance.png)

**Test set:** 20 speakers and 2,629 clips: 14 CREMA-D speakers (1,148 clips), 4 RAVDESS (176), 1 SAVEE (105) and **1 TESS speaker (1,200 clips, 46 % of the test set)**. Pooled scores are therefore heavily influenced by one voice.

## 7. Audio preprocessing
Audio is resampled to 16 kHz, trimmed of edge silence, peak-normalised and padded or cropped to 3 s. Frames use a 1,024-sample window (64 ms) and a 256-sample hop (16 ms), giving about 188 frames. Models pool over time by averaging. Scalers and feature filters are fitted on training data only. Peak normalisation also removes absolute loudness, which carries emotional information.

![standardisation](figures/standardisation.png)

## 8. Acoustic feature representations
| Family | Columns | What it captures | Extraction (ms/clip) | Limitation |
|---|---|---|---|---|
| MFCC | 40 | Spectral envelope, timbre | 1.9 | Low orders drop fine pitch detail |
| Mel spectrogram | 64 | Energy per perceptual band | 1.7 | Correlated columns |
| Chroma | 12 | Energy per pitch class | 2.2 | Designed for music |
| Spectral | 10 | Brightness, spread, noisiness | 5.8 | Sensitive to recording conditions |
| Energy (RMS, ZCR) | 2 | Loudness, noisiness | 0.9 | Affected by normalisation |
| Pitch (pYIN) | 2 | Intonation and voicing | 45.7 | Slow; differs by speaker |

Extraction times are one machine's measurement on one clip, averaged over repeats.

![waveform](figures/waveform.png)
![mel scale and spectrogram](figures/mel_scale_and_spectrogram.png)
![mfcc heatmap](figures/mfcc_heatmap.png)

## 9. Model architectures
| Model | Cell | Bidirectional | Recurrent layers | CNN front end | Hidden size |
|---|---|---|---|---|---|
| RNN, MFCC 40 (baseline) | RNN | no | 1 | no | 128 |
| Deep RNN | RNN | no | 3 | no | 128 |
| BiLSTM | LSTM | yes | 2 | no | 128 |
| BiGRU | GRU | yes | 2 | no | 128 |
| CNN-BiLSTM | LSTM | yes | 2 | yes | 128 |
| CNN-BiGRU | GRU | yes | 2 | yes | 128 |

## 10. Experimental methodology
- One speaker-independent train/validation/test split; seeds 42, 123 and 26 change only initialisation and batch order.
- Models and configurations are chosen on validation; test is used for judging.
- **Decision rule:** *Supported* needs 3 seeds and a 95 % bootstrap interval (over test speakers) of the paired speaker-F1 difference above 0, or above −0.02 for "no worse" claims. *Not supported* if the interval's upper end is below 0.01 (improvement claims) or −0.02 ("no worse" claims). Otherwise *Inconclusive*.
- The interval reflects variation between these 20 speakers. It does not reflect a different split, and no correction is made for testing several claims.
- A 30-trial tuning file exists for the RNN (best validation score 0.536), but the RNN compared here is the 1-layer, 128-unit version. Treat the comparisons as not equally tuned.
- Full training hyperparameters are not included in the supplied material.

## 11. Research questions
| ID | Question |
|---|---|
| RQ1 | Which architecture best balances performance and efficiency? |
| RQ2 | Do feature families contribute differently? |
| RQ3 | Does increasing coefficient count consistently help? |
| RQ4 | Does combining families help? |
| RQ5 | Can redundant features be removed without substantial loss? |
| RQ6 | Does performance differ across emotions? |
| RQ7 | How does performance change on an unseen dataset? |
| RQ8 | Which model should be chosen? |

The notebook `models_architecture` labels its architecture analysis "RQ3" and repeats RQ1. This report keeps RQ3 as the coefficient question.

## 12. Experimental configurations
21 unique configurations: 6 architectures on 40 MFCCs; 6 single feature families with the RNN; MFCC and mel slices with the RNN; and 4 combined or reduced sets with the RNN. Each has saved results for three seeds. Two-family combinations were not run.

## 13. Architecture results
| Configuration | Inputs | Val F1 (s42) | Test F1 (s42) | Accuracy (s42) | Accuracy (3 seeds) | Speaker F1 (3 seeds) |
|---|---|---|---|---|---|---|
| CNN-BiLSTM | 40 | 0.550 | 0.590 | 0.595 | 0.599 ± 0.006 | 0.528 |
| CNN-BiGRU | 40 | 0.555 | 0.567 | 0.569 | 0.554 ± 0.037 | 0.519 |
| BiGRU | 40 | 0.548 | 0.560 | 0.561 | 0.547 ± 0.017 | 0.491 |
| RNN, MFCC 40 (baseline) | 40 | 0.478 | 0.504 | 0.507 | 0.538 ± 0.027 | 0.436 |
| BiLSTM | 40 | 0.525 | 0.524 | 0.523 | 0.535 ± 0.025 | 0.463 |
| Deep RNN | 40 | 0.501 | 0.511 | 0.520 | 0.531 ± 0.010 | 0.433 |

![Architectures, three seeds](figures/architecture_three_seed.png)
![architecture single seed](figures/architecture_single_seed.png)

**Per corpus, macro-F1 (3 seeds)**

| Configuration | CREMA-D | RAVDESS | SAVEE | TESS |
|---|---|---|---|---|
| RNN, MFCC 40 (baseline) | 0.481 ± 0.021 | 0.365 ± 0.035 | 0.233 ± 0.025 | 0.587 ± 0.024 |
| Deep RNN | 0.476 ± 0.012 | 0.350 ± 0.056 | 0.293 ± 0.072 | 0.577 ± 0.018 |
| BiLSTM | 0.496 ± 0.019 | 0.405 ± 0.032 | 0.415 ± 0.059 | 0.576 ± 0.052 |
| BiGRU | 0.541 ± 0.004 | 0.404 ± 0.005 | 0.422 ± 0.050 | 0.573 ± 0.036 |
| CNN-BiLSTM | 0.563 ± 0.017 | 0.467 ± 0.056 | 0.437 ± 0.032 | 0.636 ± 0.036 |
| CNN-BiGRU | 0.560 ± 0.017 | 0.443 ± 0.098 | 0.498 ± 0.034 | 0.517 ± 0.120 |

CNN-BiLSTM leads on accuracy with the smallest seed spread. CNN-BiGRU varies much more between seeds. The plain RNN is especially weak on SAVEE.

## 14. Acoustic feature results
| Configuration | Inputs | Val F1 (s42) | Test F1 (s42) | Accuracy (s42) | Accuracy (3 seeds) | Speaker F1 (3 seeds) |
|---|---|---|---|---|---|---|
| RNN, MFCC 40 (baseline) | 40 | 0.478 | 0.504 | 0.507 | 0.538 ± 0.027 | 0.436 |
| Mel 64 | 64 | 0.502 | 0.515 | 0.527 | 0.512 ± 0.020 | 0.431 |
| Spectral | 10 | 0.400 | 0.433 | 0.456 | 0.460 ± 0.019 | 0.365 |
| Chroma | 12 | 0.362 | 0.383 | 0.377 | 0.384 ± 0.014 | 0.303 |
| Energy | 2 | 0.409 | 0.305 | 0.330 | 0.357 ± 0.023 | 0.343 |
| Pitch | 2 | 0.226 | 0.222 | 0.270 | 0.250 ± 0.021 | 0.183 |

![Single feature families, three seeds](figures/feature_three_seed.png)
![feature per emotion](figures/feature_per_emotion.png)

With one seed, mel scored above MFCC on pooled F1. Over three seeds MFCC has higher accuracy, and the two cannot be separated on speaker F1. Pitch alone is weakest.

## 15. Coefficient results
The coefficient notebook was not executed; these numbers come from the saved run files.

| Configuration | Inputs | Val F1 (s42) | Test F1 (s42) | Accuracy (s42) | Accuracy (3 seeds) | Speaker F1 (3 seeds) |
|---|---|---|---|---|---|---|
| RNN, MFCC 40 (baseline) | 40 | 0.478 | 0.504 | 0.507 | 0.538 ± 0.027 | 0.436 |
| Mel 64 | 64 | 0.502 | 0.515 | 0.527 | 0.512 ± 0.020 | 0.431 |
| MFCC 0–19 | 20 | 0.487 | 0.509 | 0.522 | 0.501 ± 0.035 | 0.427 |
| Mel bands 0–15 | 16 | 0.433 | 0.460 | 0.468 | 0.454 ± 0.027 | 0.382 |
| MFCC 13–39 | 27 | 0.327 | 0.398 | 0.415 | 0.430 ± 0.021 | 0.311 |
| MFCC 0–12 | 13 | 0.494 | 0.323 | 0.343 | 0.405 ± 0.065 | 0.413 |
| MFCC 1–12 (no c0) | 12 | 0.457 | 0.384 | 0.394 | 0.391 ± 0.020 | 0.392 |
| Mel bands 32–63 | 32 | 0.409 | 0.309 | 0.316 | 0.320 ± 0.012 | 0.315 |

![Coefficient ranges, three seeds](figures/coefficient_three_seed.png)

- MFCC accuracy rises from 13 to 20 to 40 coefficients, but the speaker-F1 intervals include zero.
- MFCC 0–12 is unstable: TESS macro-F1 is 0.309 ± 0.176 across seeds, and its seed-42 validation F1 (0.494) is far above its test F1 (0.323).
- Low mel bands (0–15) outperform high bands (32–63).

## 16. Feature combination results
| Configuration | Inputs | Val F1 (s42) | Test F1 (s42) | Accuracy (s42) | Accuracy (3 seeds) | Speaker F1 (3 seeds) |
|---|---|---|---|---|---|---|
| All six, raw | 130 | 0.494 | 0.509 | 0.524 | 0.557 ± 0.032 | 0.458 |
| RNN, MFCC 40 (baseline) | 40 | 0.478 | 0.504 | 0.507 | 0.538 ± 0.027 | 0.436 |
| All six, correlation 0.90 | 68 | 0.499 | 0.529 | 0.534 | 0.532 ± 0.003 | 0.459 |
| All six, PCA 95 % | 37 | 0.494 | 0.509 | 0.523 | 0.521 ± 0.002 | 0.462 |
| Compact five | 39 | 0.505 | 0.530 | 0.541 | 0.517 ± 0.023 | 0.465 |
| Mel 64 | 64 | 0.502 | 0.515 | 0.527 | 0.512 ± 0.020 | 0.431 |

![Combinations and best single families, three seeds](figures/combination_three_seed.png)
![combination single seed](figures/combination_single_seed.png)

With one seed the compact set looked best and raw all-six no better than a single family. Over three seeds raw all-six has the highest accuracy of the combinations, with a larger spread than the reduced sets.

## 17. Redundancy analysis
On a sample of frames, a correlation filter keeps 62, 69 and 99 of 130 columns at thresholds 0.80, 0.90 and 0.95. PCA needs 36 components for 95 % of the variance. In the training-run filter at 0.90, 130 columns became 68: **59 mel**, 2 spectral and 1 pitch column removed. MFCC is computed from log-mel, and MFCC is listed first, so mel columns are the ones dropped.

![feature correlation](figures/feature_correlation.png)

| Set | Inputs | Parameters | Train time s (s42) | Extraction ms/clip | Accuracy (3 seeds) |
|---|---|---|---|---|---|
| All six, raw | 130 | 34,054 | 27.9 | 58.1 | 0.557 ± 0.032 |
| All six, correlation 0.90 | 68 | 26,118 | 42.1 | 58.1 | 0.532 ± 0.003 |
| All six, PCA 95 % | 37 | 22,150 | 26.3 | 58.1 | 0.521 ± 0.002 |
| Compact five | 39 | 22,406 | 36.4 | 56.4 | 0.517 ± 0.023 |

Correlation filtering and PCA run after extraction, so they do not save extraction time. Dropping mel saves only about 1.7 ms; pitch is the expensive part. Training time did not fall consistently with fewer columns.

## 18. Emotion category analysis
Selected model (CNN-BiGRU, **seed 42 only**):

| Emotion | Precision | Recall | F1 |
|---|---|---|---|
| Disgust | 0.585 | 0.632 | 0.607 |
| Angry | 0.542 | 0.664 | 0.597 |
| Sad | 0.489 | 0.698 | 0.575 |
| Happy | 0.555 | 0.521 | 0.538 |
| Fearful | 0.808 | 0.418 | 0.551 |
| Neutral | 0.598 | 0.478 | 0.532 |

Most frequent confusions: neutral → sad (42 % of neutral clips), happy → angry (29 %), angry → disgust (21 %), fearful → sad (20 %) and fearful → happy (19 %).

![selected model confusion](figures/selected_model_confusion.png)
![architecture per emotion](figures/architecture_per_emotion.png)

The hardest emotion depends on the model. For the MFCC RNN, happy is hardest (F1 0.30) and neutral easiest (0.71); for CNN-BiGRU the scores are much closer.

## 19. Cross-dataset generalization
**Not executed.** No saved run holds out a whole corpus. The per-corpus scores in this report come from models trained on all four corpora and tested on held-out speakers, so they say nothing about an unseen corpus.

## 20. Computational efficiency analysis
| Model | Parameters | Size (MB) | CPU latency (ms) | Train time (s) | Time to best (s) | ECE | Accuracy (3 seeds) |
|---|---|---|---|---|---|---|---|
| RNN, MFCC 40 (baseline) | 22,534 | 0.09 | 0.98 | 46.8 | 28.1 | 0.060 | 0.538 ± 0.027 |
| Deep RNN | 88,582 | 0.35 | 3.07 | 116.2 | 93.6 | 0.209 | 0.531 ± 0.010 |
| BiLSTM | 570,886 | 2.28 | 2.93 | 73.0 | 40.2 | 0.363 | 0.535 ± 0.025 |
| BiGRU | 428,550 | 1.71 | 12.14 | 43.4 | 17.2 | 0.237 | 0.547 ± 0.017 |
| CNN-BiLSTM | 693,830 | 2.77 | 2.05 | 26.0 | 10.9 | 0.153 | 0.599 ± 0.006 |
| CNN-BiGRU | 528,966 | 2.12 | 6.51 | 24.3 | 9.0 | 0.211 | 0.554 ± 0.037 |

Latency is for one CPU thread and 40 input columns; it was not measured for other feature sets. Training time and ECE (calibration error, lower is better) are seed 42 only. Memory and FLOPs were not measured.

![architecture size latency](figures/architecture_size_latency.png)
![accuracy vs cost](figures/accuracy_vs_cost.png)
![pareto training time](figures/pareto_training_time.png)

The Pareto plot uses seed-42 test F1, so read it as descriptive, not as a selection tool.

## 21. Final model selection
| Role | Model | Basis |
|---|---|---|
| Currently selected (`selected_model.json`) | CNN-BiGRU | Highest seed-42 validation F1 (0.555 against 0.550 for CNN-BiLSTM) |
| Strongest candidate to re-evaluate | CNN-BiLSTM | 3-seed accuracy 0.599 ± 0.006; 2.05 ms latency against 6.51 ms |
| Smallest and fastest | RNN | 22,534 parameters, 0.98 ms; accuracy 0.538 ± 0.027 |

**Recommendation:** do not finalise yet. CNN-BiLSTM looks like the better model, but that observation uses test results, and switching on that basis would leak test information into selection. Compute validation F1 for all three seeds, select on the mean, then report test once. CNN-BiLSTM's higher accuracy does not show up clearly in speaker F1 (see RQ1).

## 22. Research question evaluation

### RQ1. Architecture and efficiency
1. **Question:** Which architecture best balances performance and cost?
2. **Motivation:** Higher scores may not justify higher cost.
3. **Design:** Six architectures, same features and split. Hypothesis: a model smaller than the best-validation one is within 0.02 of it.
4. **Variables:** Architecture.
5. **Metrics:** Accuracy, F1, parameters, latency, training time.
6. **Results:** Section 13 and 20.
7. **Evidence (3 seeds):**

| Claim | Speaker F1 difference | 95 % interval | Accuracy difference | Verdict |
|---|---|---|---|---|
| BiGRU is within 0.02 of CNN-BiGRU | -0.028 | [-0.044, -0.013] | -0.007 | Inconclusive |
| CNN-BiGRU beats RNN, MFCC 40 (baseline) | +0.083 | [+0.046, +0.121] | +0.015 | Supported |
| CNN-BiLSTM beats RNN, MFCC 40 (baseline) | +0.092 | [+0.059, +0.123] | +0.061 | Supported |

Added after seeing results (exploratory):

| Claim | Speaker F1 difference | 95 % interval | Accuracy difference | Verdict |
|---|---|---|---|---|
| CNN-BiLSTM beats CNN-BiGRU | +0.009 | [-0.008, +0.026] | +0.045 | Inconclusive |

8. **Interpretation:** The CNN models clearly beat the plain RNN on speaker F1. BiGRU, which is smaller than CNN-BiGRU, could not be shown to be within 0.02 of it, and was slower on CPU.
9. **Conclusion: Inconclusive** for the stated hypothesis. That the CNN recurrent models beat the RNN is supported.
10. **Limitations:** One split; unequal tuning; latency measured once per architecture.

### RQ2. Acoustic feature families
1. **Question:** Do families contribute differently?
2. **Motivation:** Locate the emotional information.
3. **Design:** Each family alone with the RNN.
4. **Variables:** Feature family.
5. **Metrics:** Speaker F1, accuracy, per-emotion F1.
6. **Results:** Section 14.
7. **Evidence (3 seeds):**

| Claim | Speaker F1 difference | 95 % interval | Accuracy difference | Verdict |
|---|---|---|---|---|
| Mel 64 beats Pitch | +0.247 | [+0.204, +0.292] | +0.261 | Supported |
| Mel 64 beats RNN, MFCC 40 (baseline) | -0.005 | [-0.030, +0.019] | -0.027 | Inconclusive |

8. **Interpretation:** Families differ greatly. Per emotion (s42), spectral is strongest on angry (0.61), mel on fearful and sad, MFCC on neutral. This suggests they may complement each other, but does not prove it.
9. **Conclusion: Supported** (mel against pitch, the best and weakest by validation). Mel against MFCC is inconclusive.
10. **Limitations:** RNN only; per-emotion values are one seed.

### RQ3. Coefficient count
1. **Question:** Do more coefficients consistently help?
2. **Motivation:** Avoid inputs that add only cost.
3. **Design:** MFCC 13, 20 and 40 with the RNN.
4. **Variables:** Coefficient count.
5. **Metrics:** Speaker F1, accuracy, training time.
6. **Results:** Section 15.
7. **Evidence (3 seeds):**

| Claim | Speaker F1 difference | 95 % interval | Accuracy difference | Verdict |
|---|---|---|---|---|
| MFCC 0–19 beats MFCC 0–12 | +0.015 | [-0.009, +0.040] | +0.097 | Inconclusive |
| RNN, MFCC 40 (baseline) beats MFCC 0–19 | +0.009 | [-0.015, +0.033] | +0.037 | Inconclusive |

8. **Interpretation:** Accuracy rises with count, but neither step is established on speaker F1. Training time (s42) was 34, 66 and 47 s, so it does not track count.
9. **Conclusion: Inconclusive.**
10. **Limitations:** Three points only; unstable 13-coefficient run.

### RQ4. Feature combination
1. **Question:** Does combining beat the best single family?
2. **Motivation:** Test for complementary information.
3. **Design:** Best-validation combination against best-validation single family.
4. **Variables:** Feature set.
5. **Metrics:** Speaker F1, accuracy.
6. **Results:** Section 16.
7. **Evidence (3 seeds):**

| Claim | Speaker F1 difference | 95 % interval | Accuracy difference | Verdict |
|---|---|---|---|---|
| Compact five beats Mel 64 | +0.034 | [+0.006, +0.062] | +0.006 | Supported |

Additional comparison against the MFCC baseline (exploratory):

| Claim | Speaker F1 difference | 95 % interval | Accuracy difference | Verdict |
|---|---|---|---|---|
| All six, raw beats RNN, MFCC 40 (baseline) | +0.022 | [-0.005, +0.048] | +0.018 | Inconclusive |

8. **Interpretation:** The compact set beats mel on speaker F1, but the accuracy gain is under 1 point, and it is below the MFCC baseline on accuracy.
9. **Conclusion: Supported** under the stated rule, with weak practical value.
10. **Limitations:** No two-family runs; result depends on which single family is the reference.

### RQ5. Feature redundancy
1. **Question:** Can redundant columns be removed without substantial loss?
2. **Motivation:** Reduce input size and cost.
3. **Design:** Three reduced sets against raw all-six.
4. **Variables:** Reduction method.
5. **Metrics:** Speaker F1, accuracy, size, time.
6. **Results:** Section 17.
7. **Evidence (3 seeds):**

| Claim | Speaker F1 difference | 95 % interval | Accuracy difference | Verdict |
|---|---|---|---|---|
| All six, correlation 0.90 is within 0.02 of All six, raw | +0.001 | [-0.017, +0.019] | -0.024 | Supported |
| All six, PCA 95 % is within 0.02 of All six, raw | +0.004 | [-0.019, +0.025] | -0.036 | Supported |
| Compact five is within 0.02 of All six, raw | +0.007 | [-0.021, +0.035] | -0.040 | Inconclusive |

8. **Interpretation:** Correlation filtering and PCA keep speaker F1, but pooled accuracy falls by 2 to 4 points. The metrics disagree, probably because pooled accuracy is dominated by the single TESS speaker.
9. **Conclusion: Inconclusive** overall (two of three claims supported; accuracy points the other way).
10. **Limitations:** Fewer columns did not reliably reduce training time and did not reduce extraction time.

### RQ6. Emotion categories
1. **Question:** Does performance differ by emotion?
2. **Motivation:** Averages hide weak classes.
3. **Design:** Per-class scores of the selected model. Rule: best-to-worst F1 gap above 0.10, with 3 seeds.
4. **Variables:** Emotion.
5. **Metrics:** Precision, recall, F1, confusions.
6. **Results:** Section 18.
7. **Evidence:** Gap 0.076, one seed. Three-seed per-emotion scores were not recomputed.
8. **Interpretation:** Recall varies far more (0.42 to 0.70) than F1. Fearful is predicted rarely but precisely.
9. **Conclusion: Inconclusive.**
10. **Limitations:** One model, one seed.

### RQ7. Cross-dataset generalization
1. **Question:** How does performance change on an unseen corpus?
2. **Motivation:** Real use differs from training data.
3. **Design:** Train on three corpora, test on the fourth.
4. **Variables:** Held-out corpus.
5. **Metrics:** Unseen-corpus macro-F1.
6. **Results:** None.
7. **Evidence:** None.
8. **Interpretation:** Nothing can be claimed.
9. **Conclusion: Inconclusive (not executed).**
10. **Limitations:** The central generalisation question is open.

### RQ8. Final model
1. **Question:** Which model gives the best overall trade-off?
2. **Motivation:** One metric is not enough.
3. **Design:** Validation selection, reviewed against cost and generalisation.
4. **Variables:** All 21 configurations.
5. **Metrics:** Validation F1, test results, cost.
6. **Results:** Section 21.
7. **Evidence:** Validation F1 is available for seed 42 only; no LODO.
8. **Interpretation:** CNN-BiGRU is selected; CNN-BiLSTM is a serious alternative.
9. **Conclusion: Inconclusive.**
10. **Limitations:** As above.

## 23. Limitations
- Acted English speech only.
- One fixed speaker split; TESS contributes one test speaker and 46 % of test clips.
- The comparison table aggregates only seed 42 although seeds 123 and 26 were saved. The cause should be checked.
- Pooled macro-F1 and validation F1 were not recomputed for seeds 123 and 26.
- Scores are modest: the best three-seed accuracy is 59.9% on six classes.
- No LODO, memory, FLOPs, two-family combinations or per-feature-set latency.

## 24. Future work
1. Fix the aggregation so the comparison table includes all three seeds, then rerun notebooks 02 to 06.
2. Run leave-one-dataset-out for the leading candidates.
3. Use several speaker splits or cross-validation, and report per-corpus averages.
4. Tune each architecture with the same budget.
5. Test CNN-BiLSTM with the compact and all-six feature sets.
6. Try augmentation and speaker normalisation, judged on validation.

## 25. Conclusion
Feature choice and architecture both matter. Mel and MFCC carry much more usable information than pitch alone, and CNN recurrent models beat the plain RNN for unseen speakers. Smaller differences, including coefficient count and several reduction results, depend on seed or metric. CNN-BiGRU remains the provisional selection until all seeds and cross-dataset tests are in.

## 26. Interview preparation notes
**Why speaker-independent?** Otherwise the model can learn voices instead of emotions.

**Why macro-F1?** It weights each emotion equally.

**Why do three seeds matter here?** The CNN-BiGRU lead over the RNN was 6 points of accuracy with seed 42 and about 1.5 points over three seeds.

**Why do accuracy and speaker F1 disagree?** Accuracy counts clips, so one TESS speaker with 1,200 clips weighs heavily. Speaker F1 counts each of 20 people once.

**Why not pick the model with the best test score?** That turns the test set into a selection set and makes its score optimistic.

**Why is MFCC partly redundant with mel?** MFCC is a transform of the log-mel spectrum.

**Did PCA help?** It cut inputs from 130 to 37 and kept speaker F1, but lost pooled accuracy and saved no extraction time.

**How well does it generalise to new datasets?** Say plainly that it has not been tested.
