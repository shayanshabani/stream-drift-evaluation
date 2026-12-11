# Part 3.3: Effect of Drift Detectors in Stream Classifiers

Mohammadshayan Shabani (22601496)
CS533 Information Retrieval Systems, Assignment No. 3

## 3.3.1 Setup

In this part I put the three detectors of Part 2 (HDDMAverage, CUSUM, ADWIN) inside two
classifiers: (a) a single HoeffdingTree that is reset when the detector fires, and (b) the
Adaptive Random Forest. All runs use the same prequential protocol as Part 3.1 (first
100,000 instances, windows of 5,000, `random_seed=1`), on all five streams. Every run gets a
new stream, a new classifier and a new detector object.

**(a) Single model: `DriftResetHT`.** I implemented the wrapper in `src/methods.py` as a
subclass of `capymoa.base.Classifier`, as given in the assignment. `predict` and
`predict_proba` simply call the current tree. In every training step, `train`:

1. computes the 0/1 error of the current tree on the incoming instance (a `None`
   prediction counts as class 0) and feeds it to the detector with `add_element`,
2. if `detected_change()` is true, throws the tree away and creates a new, empty
   HoeffdingTree with the same hyperparameters (through `make_classifier("HT", schema)`,
   so also `random_seed=1`), and saves the position in `self.resets`,
3. trains the (possibly new) tree on the instance.

The detector is not reset by the wrapper. All three MOA detectors start a new test by
themselves after they signal a drift. I ran HT+D for each of the three detectors on all
five streams, and compared it with the plain HT and with HAT.

I also added one reference that the assignment does not ask for: **HT+Oracle**, the same
wrapper with a "perfect detector" that fires exactly at the four true drift centres
(synthetic streams only). It shows what a reset-based single model can reach with perfect
detection, so it helps to judge the real detectors.

**(b) Ensemble: ARF.** I ran the five configurations of Table 4 of the assignment
(`ensemble_size=10`, `random_seed=1`):

| Configuration | Setting |
|---|---|
| ARF (no detection) | `disable_drift_detection=True` |
| ARF + HDDMAverage / CUSUM / ADWIN | `drift_detection_method=<detector with default settings>`, `disable_background_learner=True` |
| ARF (default) | the default ARF of Part 3.1 (ADWIN with background trees) |

I checked in the MOA command line that the detector really replaces ARF's drift detector
(for example `-x (CusumDM)`) and that `-q` (no background learner) is set. To report the
number of resets for ARF too, I read the counter `numberOfDriftsDetected` of each of the
10 trees after the run. MOA keeps it in a protected field, so I read it with Java
reflection (`arf_drift_count()` in `src/methods.py`). With the background learner
disabled, each detected drift resets one tree. For the default ARF, it is the number of
trees that were replaced.

**(c) Stress test (extra).** To answer the question "what hurts more, a missed drift or a
false alarm?" with measurements, I also ran HT+D and ARF+D on the three synthetic streams
with the **most sensitive** and the **least sensitive** parameter value of each detector
from Table 3. These are HDDMAverage 5e-3 / 1e-6, CUSUM λ = 10 / 150 and ADWIN δ = 0.05 /
1e-5. A very sensitive setting adds many false alarms, and a very insensitive one adds
missed and late drifts.

**Runtime.** The wrapper is a Python classifier, so `prequential_evaluation` must use its
Python loop for HT+D. To keep the runtimes in (a) comparable, I also ran HT and HAT with the
Python loop (`optimise=False`). This loop is slower than the JVM loop of Part 3.1 (plain HT:
5.6 s here vs 1.1 s there on average), so the runtimes of (a) cannot be compared with Part
3.1. All (b) configurations are MOA learners, so they use the JVM loop, like Part 3.1. Same
laptop as before (Intel i7-1065G7, 15 GB RAM), one run at a time.

## 3.3.2 Results: (a) single model with detector-triggered reset

**Table 16.** (a) Overall accuracy (%). The average rank is over the five streams (1 = best,
without the oracle, which only exists for the synthetic streams). The best real configuration
of each stream is in bold.

| Stream | HT | HAT | HT+HDDMAverage | HT+CUSUM | HT+ADWIN | HT+Oracle |
|---|--:|--:|--:|--:|--:|--:|
| CovtypeNorm | 85.13 | 86.92 | 87.64 | **87.73** | 85.48 | – |
| Airlines | **66.70** | 64.40 | 65.94 | 66.28 | 65.87 | – |
| S1_AGR_Abrupt | 75.20 | 80.45 | 82.00 | 81.98 | **82.47** | 82.09 |
| S2_SEA_Gradual | 84.88 | 86.78 | 86.82 | **87.08** | 86.89 | 87.08 |
| S3_LED_Mixed | 63.08 | 70.23 | **72.11** | 71.88 | 71.73 | 71.33 |
| *Mean (synthetic)* | 74.39 | 79.15 | 80.31 | 80.31 | 80.36 | 80.17 |
| *Average rank* | 4.20 | 4.00 | 2.20 | **1.80** | 2.80 | – |

**Table 17.** (a) Cohen's κ (%).

| Stream | HT | HAT | HT+HDDMAverage | HT+CUSUM | HT+ADWIN | HT+Oracle |
|---|--:|--:|--:|--:|--:|--:|
| CovtypeNorm | 70.71 | 74.13 | 75.54 | **75.73** | 71.40 | – |
| Airlines | **21.40** | 16.87 | 18.58 | 21.26 | 19.43 | – |
| S1_AGR_Abrupt | 50.14 | 60.85 | 63.91 | 63.88 | **64.86** | 64.19 |
| S2_SEA_Gradual | 67.21 | 71.45 | 71.50 | **72.05** | 71.66 | 72.04 |
| S3_LED_Mixed | 58.98 | 66.92 | **69.01** | 68.75 | 68.59 | 68.14 |
| *Average rank* | 4.20 | 4.00 | 2.40 | **1.80** | 2.60 | – |

**Table 18.** (a) Prequential accuracy: the **worst** of the 20 window accuracies (%), i.e.
the depth of the deepest drop over time. All 20 window values are in
`tables/windowed_accuracy.md`, and Figure 12 shows them.

| Stream | HT | HAT | HT+HDDMAverage | HT+CUSUM | HT+ADWIN | HT+Oracle |
|---|--:|--:|--:|--:|--:|--:|
| CovtypeNorm | 59.30 | 62.96 | **70.00** | 68.44 | 68.58 | – |
| Airlines | 59.12 | 57.04 | 58.74 | 57.98 | **59.30** | – |
| S1_AGR_Abrupt | 51.20 | 60.42 | **63.36** | 62.88 | 63.30 | 62.50 |
| S2_SEA_Gradual | 78.88 | 83.50 | 84.50 | **84.78** | 84.26 | 84.60 |
| S3_LED_Mixed | 44.16 | 64.48 | **67.58** | 67.00 | 65.88 | 63.78 |
| *Average rank* | 4.40 | 4.20 | **1.60** | 2.60 | 2.20 | – |

**Table 19.** (a) Total runtime in seconds (Python loop) and number of resets of HT+D.

| Stream | HT (s) | HAT (s) | HT+HDDMAverage (s / resets) | HT+CUSUM (s / resets) | HT+ADWIN (s / resets) | HT+Oracle (s / resets) |
|---|--:|--:|--:|--:|--:|--:|
| CovtypeNorm | 8.73 | 10.17 | 14.11 / **464** | 11.64 / 10 | 12.30 / 134 | – |
| Airlines | 5.20 | 7.54 | 7.87 / 21 | 7.18 / 6 | 7.80 / 35 | – |
| S1_AGR_Abrupt | 5.15 | 5.56 | 6.68 / 4 | 6.73 / 3 | 6.79 / 14 | 6.47 / 4 |
| S2_SEA_Gradual | 4.31 | 4.65 | 5.65 / 4 | 5.61 / 4 | 5.70 / 16 | 5.34 / 4 |
| S3_LED_Mixed | 4.75 | 5.44 | 6.26 / 12 | 6.33 / 9 | 6.31 / 30 | 6.01 / 4 |
| *Mean (s)* | 5.63 | 6.67 | 8.11 | 7.50 | 7.78 | 5.94 |

![Figure 12](figures/single_windowed.png)

**Figure 12.** (a) Prequential accuracy per window of 5,000 instances for HT, HAT, the three
HT+D and the oracle. Dashed lines are the true drift centres, and grey bands are the gradual
drift windows.

![Figure 13](figures/reset_overlay.png)

**Figure 13.** (a) Rolling accuracy over the last 1,000 instances of HT, HT+D and the oracle
on the synthetic streams (upper panels), and the positions of the tree resets (lower
panels). Green bands are the acceptance windows of the true drifts.

**What I observed in (a):**

- **A detector-triggered reset helps a lot.** On the synthetic streams, all three HT+D gain
  about **+5.9 points** over the plain HT (80.31–80.36% vs 74.39%), and they are also better
  than HAT on S1 and S3 (by 1.5–2.0 points) and equal on S2. Over all 15 detector–stream
  pairs, HT+D beats HAT in 14. The only exception is HT+ADWIN on CovtypeNorm. HT+D also has
  much smaller worst drops (Table 18). On S3 the worst window of the plain HT is 44%, but it
  is 66–68% for HT+D. After a reset, a new tree learns the new concept from clean data,
  while the plain HT keeps its old splits and recovers very slowly (Figure 13).
- **The real detectors are as good as the oracle.** The oracle gets 80.17% on average,
  which is even slightly below the three detectors (80.31–80.36%). On S3 it is the worst
  of the four (71.33%). There are two reasons, both visible in Figure 13:
  1. On S3, the detectors also reset the tree about 15,500 instances after each reset
     (for CUSUM at 15,522 / 35,554 / 55,005 / 75,522 / 94,751). This is the "first split"
     effect of Part 3.2: a new tree is a single leaf for about 15,000 instances, then its
     first splits make the error go up for a short time. The detector resets this tree, and
     the new one does not have the problem. These resets count as **false alarms** against the
     true drifts, but for the model they are useful.
  2. At gradual drifts, the oracle resets once at the centre, so its new tree is trained on
     a mix of the old and new concepts for 2,500 more instances. The detectors often reset
     again later in the transition (e.g. HDDMAverage at 39,141 and 40,553 on S3), and they
     are better in the window after the drift (40k–45k on S3: 69.0% vs 67.5% for the oracle).

  Also, in S1 the oracle is much better than the detectors in 40k–60k (it resets at 40k,
  which all three detectors missed), but much worse in 60k–80k (75% vs 88–90%), although
  all of them reset within 600 instances of 60k. A Hoeffding tree never changes a split
  after it is made. I think the oracle's new tree made a poor early split on its first
  instances and kept it, while the trees that started a few hundred instances later did not.
  So a reset at the "right" moment does not guarantee a good new model.
- **A full reset also throws away useful knowledge.** In S1 between 20k and 40k, the plain HT
  (77–82% per window) is much better than all reset models, including the oracle (about 67%,
  Figure 13). Agrawal's functions 1 and 2 both use the age of the person, so the old tree is still
  partly correct for the new concept. A full reset loses this, but HAT, which only replaces
  subtrees, is in this case no better.
- **On the real streams the detectors behave very differently.** On CovtypeNorm,
  HDDMAverage resets the tree **464 times** and CUSUM only 10 times, but both gain about
  2.5 points. CovtypeNorm has strong local order (Part 3.1: No-Change accuracy 90.6%), so a
  tree that only knows the recent data is good here. This is the same reason why KNN did well
  on this stream. HT+ADWIN (134 resets) gains only 0.35 points. On Airlines, every reset model
  is slightly worse than the plain HT (−0.4 to −0.8 points), just like HAT (−2.3) and the
  ensembles in Part 3.1. There is not much to learn in Airlines, and every reset throws away
  the little that was learned. CUSUM loses the least, because it resets the least (6 times).
- **Runtime.** The wrapper costs 1.3–5.4 s more than the plain HT per 100,000 instances
  (Table 19). This comes from the second prediction in `train` and the detector call through
  Python. HAT costs 0.3–2.3 s more than HT. HT+D is still much cheaper than ARF: HT+CUSUM is
  about as accurate as the default ARF over the five streams (78.99% vs 78.94%), but takes
  7.5 s on average even with the slow Python loop, against 21.7 s for ARF with the JVM loop.

## 3.3.3 Results: (b) ensemble (ARF)

**Table 20.** (b) Overall accuracy (%) of the ARF configurations.

| Stream | ARF (no detection) | ARF+HDDMAverage | ARF+CUSUM | ARF+ADWIN | ARF (default) |
|---|--:|--:|--:|--:|--:|
| CovtypeNorm | 93.23 | 93.40 | 93.27 | 93.52 | **93.56** |
| Airlines | **65.23** | 64.74 | 64.58 | 65.15 | 64.84 |
| S1_AGR_Abrupt | 70.28 | 72.37 | 75.55 | 73.90 | **76.29** |
| S2_SEA_Gradual | 85.76 | 88.12 | **88.47** | 88.31 | 88.31 |
| S3_LED_Mixed | 61.72 | 71.36 | 71.22 | **71.86** | 71.70 |
| *Mean (synthetic)* | 72.58 | 77.29 | 78.41 | 78.03 | 78.77 |
| *Average rank* | 4.20 | 3.60 | 3.20 | **2.00** | **2.00** |

**Table 21.** (b) Cohen's κ (%).

| Stream | ARF (no detection) | ARF+HDDMAverage | ARF+CUSUM | ARF+ADWIN | ARF (default) |
|---|--:|--:|--:|--:|--:|
| CovtypeNorm | 86.45 | 86.80 | 86.52 | 87.05 | **87.15** |
| Airlines | **20.89** | 18.89 | 19.22 | 20.02 | 19.42 |
| S1_AGR_Abrupt | 40.12 | 44.30 | 50.77 | 47.44 | **52.37** |
| S2_SEA_Gradual | 69.19 | 74.37 | **75.10** | 74.75 | 74.75 |
| S3_LED_Mixed | 57.47 | 68.18 | 68.02 | **68.73** | 68.56 |
| *Average rank* | 4.20 | 3.80 | 3.00 | **2.00** | **2.00** |

**Table 22.** (b) Worst of the 20 window accuracies (%).

| Stream | ARF (no detection) | ARF+HDDMAverage | ARF+CUSUM | ARF+ADWIN | ARF (default) |
|---|--:|--:|--:|--:|--:|
| CovtypeNorm | **78.40** | 76.48 | 75.48 | 75.80 | 75.92 |
| Airlines | 57.28 | 58.40 | 58.70 | 59.00 | **59.34** |
| S1_AGR_Abrupt | 51.30 | 59.68 | 61.16 | 60.40 | **61.80** |
| S2_SEA_Gradual | 78.70 | 84.24 | **85.94** | 85.74 | 84.96 |
| S3_LED_Mixed | 37.88 | 64.50 | 65.86 | **66.80** | 65.94 |
| *Average rank* | 4.20 | 3.60 | 2.80 | 2.40 | **2.00** |

**Table 23.** (b) Total runtime in seconds (JVM loop) and number of tree resets (sum over the
10 trees; for the default ARF, the number of trees replaced by a background tree).

| Stream | ARF (no detection) | ARF+HDDMAverage | ARF+CUSUM | ARF+ADWIN | ARF (default) |
|---|--:|--:|--:|--:|--:|
| CovtypeNorm | 23.73 / 0 | 23.74 / **837** | 22.79 / 64 | 21.64 / 155 | 26.10 / 136 |
| Airlines | 20.00 / 0 | 36.98 / 73 | 42.33 / 110 | 40.61 / 100 | 45.46 / 84 |
| S1_AGR_Abrupt | 16.59 / 0 | 18.92 / 62 | 20.43 / 146 | 19.43 / 78 | 19.49 / 51 |
| S2_SEA_Gradual | 5.42 / 0 | 5.54 / 38 | 5.57 / 41 | 5.73 / 40 | 6.09 / 39 |
| S3_LED_Mixed | 11.13 / 0 | 11.43 / 479 | 11.08 / 283 | 10.28 / 81 | 11.59 / 64 |
| *Mean (s)* | 15.37 | 19.32 | 20.44 | 19.54 | 21.74 |

![Figure 14](figures/ensemble_windowed.png)

**Figure 14.** (b) Prequential accuracy per window of 5,000 instances for the ARF
configurations.

**What I observed in (b):**

- **Drift detection is very important for ARF as well.** Without detection, ARF falls to 38%
  in the worst window of S3 and to 51% in S1 (Table 22). With any detector, the synthetic
  mean goes from 72.58% to 77.29–78.41% (+4.7 to +5.8 points). ARF without detection is even
  worse than the plain HT on S1 and S3. The ensemble alone does not handle drift: all 10
  trees keep learning the old concept, so voting cannot fix it.
- **ADWIN is the best detector inside ARF** (average rank 2.0 for accuracy and κ, the same as
  the default ARF). ADWIN is also a "careful" detector inside the trees: on S3 it
  resets trees 81 times, against 283 for CUSUM and 479 for HDDMAverage, and its accuracy is
  still the best there. This is the opposite of Part 3.2, where ADWIN raised the most alarms
  on the single HT error signal.
- **The background learner helps.** The default ARF (ADWIN with background trees) is within 0.4
  points of the best configuration on every stream. Its biggest advantage is on S1 (76.29% vs 73.90% for
  ARF+ADWIN without background trees). A background tree has already learned the new concept
  for a while before it replaces the old tree, so the ensemble does not lose a whole tree's
  accuracy at once.
- **The real streams change little.** On CovtypeNorm all configurations are within 0.35 points.
  On Airlines, ARF without detection is the best (65.23%), as for the single model: the
  resets do not help when there is no clear drift to adapt to.
- **Runtime.** The detector itself is cheap: on four streams all configurations take almost
  the same time. Airlines is the exception: ARF without detection takes 20 s, but all
  configurations with resets take 37–45 s. I could not find a clear reason for this. My guess
  is that new trees on Airlines' nominal attributes with many values (airports) are more
  expensive to grow than old trees whose leaves are no longer split.

## 3.3.4 How detection quality translates into classification performance

**Table 24.** Detection characteristics from Part 3.2 (pooled over the 12 synthetic drifts)
next to the mean accuracy gain of each detector: HT+D over the plain HT, and ARF+D over ARF
without detection.

| Detector | F1 (3.2) | Recall (3.2) | False alarms (3.2) | Mean delay (3.2) | HT+D gain, synthetic | HT+D gain, real | ARF+D gain, synthetic | ARF+D gain, real |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| HDDMAverage | 0.828 | 0.833 | 3 | 1,217 | +5.93 | **+0.88** | +4.70 | −0.16 |
| CUSUM | **0.923** | **0.917** | **1** | 1,812 | +5.93 | **+1.09** | **+5.83** | −0.31 |
| ADWIN | 0.757 | 0.750 | 13 | 1,431 | **+5.98** | −0.24 | +5.44 | **+0.10** |

**Table 25.** Detection quality **inside the loop**: the resets of HT+D scored against the
true drifts in the same way as in Part 3.2 (pooled over the 12 drifts). Here the detector
watches the tree that it resets itself, not a HT that is never reset.

| Configuration | Resets | TP | FP | Missed | Precision | Recall | F1 | F1 in 3.2 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| HT+HDDMAverage | 20 | 12 | 8 | 2 | 0.600 | 0.833 | 0.698 | 0.828 |
| HT+CUSUM | 16 | 11 | 5 | 1 | 0.688 | 0.917 | 0.786 | 0.923 |
| HT+ADWIN | 60 | 42 | 18 | 2 | 0.700 | 0.833 | 0.761 | 0.757 |
| HT+Oracle | 12 | 12 | 0 | 0 | 1.000 | 1.000 | 1.000 | – |

![Figure 15](figures/f1_vs_gain.png)

**Figure 15.** Detection F1 of each detector on each synthetic stream (from Part 3.2) against
the accuracy gain it gives in HT+D (left) and in ARF+D (right).

**Table 26.** Stress test on the synthetic streams: the default, the most sensitive and the
least sensitive setting of each detector. "False resets" and "missed drifts" are the resets
of HT+D scored against the true drifts (12 drifts). Accuracies are the mean over S1–S3. The
change is relative to the default setting.

| Detector | Setting | HT+D resets | False resets | Missed drifts | HT+D acc. | Change | ARF+D tree resets | ARF+D acc. | Change |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|
| HDDMAverage | default (1e-3) | 20 | 8 | 2 | 80.31 | – | 579 | 77.29 | – |
| | most sensitive (5e-3) | 34 | 20 | 3 | 79.79 | −0.52 | 1,751 | 76.98 | −0.30 |
| | least sensitive (1e-6) | 15 | 7 | 4 | 80.19 | −0.12 | 145 | 77.60 | +0.31 |
| CUSUM | default (λ = 50) | 16 | 5 | 1 | 80.31 | – | 470 | 78.41 | – |
| | most sensitive (λ = 10) | 136 | **109** | 1 | 79.53 | −0.79 | **7,521** | **69.07** | **−9.34** |
| | least sensitive (λ = 150) | 15 | 8 | **5** | 79.11 | **−1.21** | 140 | 77.63 | −0.79 |
| ADWIN | default (δ = 2e-3) | 60 | 18 | 2 | 80.36 | – | 199 | 78.03 | – |
| | most sensitive (δ = 0.05) | 75 | 32 | 1 | 80.12 | −0.24 | 412 | 78.14 | +0.11 |
| | least sensitive (δ = 1e-5) | 60 | 21 | 2 | 79.95 | −0.41 | 129 | 77.71 | −0.32 |

### How do the detection characteristics influence HT+D and ARF?

- **HDDMAverage** was the fastest and very precise on abrupt drifts in Part 3.2 (F1 = 1.0 on
  S1). In HT+D it gives the best worst-window accuracy (average rank 1.6 in Table 18): it
  reacts fastest, so the drops are the shortest. But it is also the most "nervous" detector
  on real data: 464 resets on CovtypeNorm for HT and 837 tree resets for ARF. In the single
  tree this was fine (CovtypeNorm rewards a short memory), but in ARF it is the weakest
  detector (average rank 3.6). Its perfect F1 on S1 did not help ARF there either: ARF+HDDMAverage
  is the worst ARF+D on S1 (72.37% vs 75.55% for CUSUM).
- **CUSUM** had the best F1, the fewest false alarms and the longest delay in Part 3.2. In HT+D
  it is the best overall (average rank 1.8), mainly because it resets the least on the real
  streams (10 and 6 times), so it does not throw away a good model without reason. Its longer
  delay costs almost nothing: on S2 it gets exactly the oracle's accuracy (87.08%).
- **ADWIN** had the lowest F1 and the most false alarms in Part 3.2, but it gives the largest
  gain for HT+D on the synthetic streams (+5.98) and the best ARF+D. Most of its "false alarms"
  were repeated alarms in a burst right after a drift (for example 4 resets between 20,064 and
  20,160 on S1). For a classifier, a second reset 32 instances after the first one costs almost
  nothing, because the tree that is thrown away is almost empty. Its weak point is CovtypeNorm
  in HT+D (134 resets, only +0.35).

### Does a higher detection F1 always give a higher accuracy?

**No.** The three detectors have quite different F1 values in Part 3.2 (0.757, 0.828, 0.923),
but in HT+D they give almost the **same** gain on the synthetic streams (+5.93 to +5.98 points),
and the detector with the **lowest** F1 (ADWIN) gives the highest gain. In Figure 15 the points
form groups by **stream**, not by F1: about +2 points on S2, +7 on S1 and +9 on S3 for HT+D. So
the gain depends mostly on how much the drifts hurt a model that does not adapt, and much less on
which detector is used. Single cases show the same: on S1, ADWIN (F1 0.764) gives HT+D +7.27,
more than CUSUM with F1 = 1.0 (+6.78). On S3, HDDMAverage (F1 0.875) gives more than ADWIN
(F1 0.939).

I see three reasons why F1 is not a good predictor of accuracy:

1. **F1 punishes alarms that do not hurt the classifier.** Repeated alarms during a drift
   (ADWIN), and alarms that are a bit late, count as false alarms. But for the model, a second
   reset of an almost empty tree is free, and a late reset still helps.
2. **F1 punishes alarms that even help the classifier.** The resets at the "first split" bump of
   S3 and the second resets during gradual drifts are false alarms for the scoring, but they
   improve the model. This is why the oracle (F1 = 1.0) is not better than the detectors.
3. **The detector sees a different signal inside the loop.** After a reset, it watches a new,
   weak tree, so its alarms change. Inside the loop the F1 of HDDMAverage drops from 0.828 to
   0.698 and that of CUSUM from 0.923 to 0.786 (Table 25), mostly because of more false alarms
   on S3. For example, all three detectors miss the drift at 40k in S1 inside the loop. I think
   this is because the tree had been reset at 20k and was still weak (about 67% accuracy), so the
   drift did not make its error much higher.

### What hurts more: a missed drift or a false alarm? Is it the same for a single model and an ensemble?

**For the single model, a missed drift hurts more.** Not detecting at all (plain HT) costs about
6 points on the synthetic streams (74.39% vs 80.3%), and it gives the deepest drops (worst window
44% on S3). In the stress test (Table 26), the least sensitive CUSUM (λ = 150) misses 4 more drifts
and loses **1.21 points**, while the most sensitive CUSUM (λ = 10) makes 104 more false resets and
loses only **0.79 points**. Per event, a missed drift costs about 0.3 points of mean accuracy, and a
false reset less than 0.01. A false reset is cheap for a single Hoeffding tree on these streams,
because a new tree learns the concept again within a few hundred to a few thousand instances.
A missed drift leaves a wrong tree in place for the whole concept (up to 20,000 instances). There
is one exception: on Airlines, where there is no clear drift, every reset model is slightly worse
than the plain HT, so there the false alarms are what costs.

**For the ensemble, the answer is different: too many false alarms are the bigger danger.** With
CUSUM λ = 10, ARF resets its trees **7,521 times** on the three streams and loses **9.34 points**.
This is even worse than ARF without any detection (69.07% vs 72.58%), so here "too many alarms"
is worse than "no alarms at all". The same setting in HT+D costs only 0.79 points. In ARF every tree
has its own detector, which watches the error of a weaker tree (each tree only sees a random subset
of the features and Poisson-weighted data). So the over-sensitive detector fires much more often per
tree (about 250 resets per tree per stream, so a tree lives only about 400 instances) than for the
single HT (about 45 resets per stream). The trees never grow, and since all trees have the same
problem, voting cannot fix it. On the other hand, missing some drifts costs the ensemble little:
the least sensitive HDDMAverage is even 0.31 points better than the default, and the least sensitive
CUSUM loses only 0.79 points. If some trees miss a drift, the other trees and the voting still adapt
the ensemble. ARF misses drifts "completely" only when detection is turned off.

So for a single model the bigger risk is **missing** a drift, and for an ensemble it is **raising too
many** alarms.

## 3.3.5 Stability–plasticity trade-off and the role of the ensemble

**Which detector gives the best trade-off?**

- **For the single model, CUSUM.** It has the best average rank for accuracy and κ (1.8), it
  resets the least on the real streams (10 and 6 times, so it does not overreact to noise), it
  still finds the synthetic drifts (recall 0.92 in Part 3.2, 0.92 inside the loop), and on S2 it
  reaches the oracle. Its only weakness is speed: it detects later than the others. HDDMAverage is
  the most **plastic** detector: it has the shortest drops (best worst-window rank, 1.6), but it
  overreacts on real data (464 resets on CovtypeNorm). ADWIN is in between, but its bursts of
  resets made it the weakest of the three on CovtypeNorm.
- **For the ensemble, ADWIN.** It has the best average rank of the three ARF+D (2.0, equal to the
  default ARF), it resets the fewest trees on S3 and far fewer than HDDMAverage on CovtypeNorm
  (155 vs 837), and it is the most robust in the stress test (−0.32 to +0.11 points for δ from 1e-5 to 0.05). This
  makes sense, since ARF's default design also uses ADWIN.

**Does the ensemble make the choice of detector more or less critical?** My results say **not less
critical, and with extreme settings much more critical**:

- With default settings, the gap between the best and the worst detector is a little larger for ARF
  than for HT+D (1.00 vs 0.76 points on average per stream). For ARF the largest gap is on S1 (3.18
  points), and for HT+D on CovtypeNorm (2.25 points). On the real streams the ensemble makes the
  detectors closer (CovtypeNorm: 0.25 points for ARF vs 2.25 for HT+D), but on the synthetic streams
  it makes them further apart (synthetic mean gain: 4.70–5.83 for ARF+D vs 5.93–5.98 for HT+D).
- With an over-sensitive setting, the ensemble is much more fragile (CUSUM λ = 10: −9.34 vs −0.79
  points), because the setting is applied to 10 detectors at once, each on a noisier signal.
- What makes ARF robust is not the number of trees but the **background learner**. The default ARF
  is within 0.4 points of the best on every stream, and it is never hurt badly by one bad reset,
  because a tree is only replaced by a background tree that has already learned the new concept.

So an ensemble can reduce the effect of one bad reset (one tree out of 10), but each tree still
depends on its detector, and a badly tuned detector hurts all of them together. In my opinion, the
choice and tuning of the detector matter **at least as much** in an ensemble as in a single model,
unless the ensemble also uses background learners.

## 3.3.6 How to reproduce

```bash
python src/part3_3_adaptation.py             # all 89 runs (about 18 minutes), then tables and plots
python src/part3_3_adaptation.py --skip-run  # only tables and plots, from data/cache
```

It needs the synthetic streams from Part 1 and the detection results of Part 3.2
(`report/part3_2/tables/detection_results.csv`). The tables are written to
`report/part3_3/tables/` and the figures to `report/part3_3/figures/`.
