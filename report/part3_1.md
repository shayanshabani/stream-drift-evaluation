# Part 3.1: Evaluating the Classifiers on the Data Streams

Mohammadshayan Shabani (22601496)
CS533 Information Retrieval Systems, Assignment No. 3

## 3.1.1 Setup

I evaluated the five classifiers of Part 2 (HT, HAT, KNN, LB, ARF) on the five
streams of Part 1, so 25 runs in total. All runs use the interleaved test-then-train
(prequential) protocol on the first N = 100,000 instances: each instance is first
used to test the model and then to train it.

**Implementation.** For all 25 runs I used CapyMOA's `prequential_evaluation`
(in `src/evaluation.py`), with `max_instances=100_000` and `window_size=5000`. All five
classifiers are MOA learners, so the loop runs inside the JVM in every run, and the
runtimes can be compared fairly. Some details:

- Every run gets a **new stream object** from `load_stream()` and a new classifier
  from `make_classifier()`, so no run continues where the previous one stopped.
  The code also checks that exactly 100,000 instances were evaluated.
- The cumulative accuracy, κ and κt come from the cumulative evaluator. The 20
  window accuracies come from the windowed evaluator (20 windows of 5,000 instances).
- I also stored the predictions and the true labels (`store_predictions=True`,
  `store_y=True`). From them I made the 0/1 error signal of every run (a `None`
  prediction counts as class 0, the same as in the evaluator). I used this signal for
  a more detailed analysis of the drops after each drift (Section 3.1.4).
- **Timing.** The runtime is the wall-clock time measured by `prequential_evaluation`
  (`results.wallclock()`), and the runtime per instance is this time divided by
  100,000. The 25 runs were done one after another, in one process, and the laptop
  was not used for anything else during the runs. Before the first timed run, the
  script does a short warm-up run (2,000 instances), so the start-up time of the
  JVM is not added to the first classifier. Each run was timed once.
- **Hardware.** Intel Core i7-1065G7 @ 1.30 GHz (4 cores / 8 threads), 15 GB RAM,
  Ubuntu 26.04 (Linux 7.0), Python 3.12.15, OpenJDK 17.0.21, CapyMOA 0.15.1.

The script saves the raw results to `data/cache/`, so the tables and plots can be
made again with `--skip-run` without running the classifiers again.

## 3.1.2 Accuracy and Cohen's kappa

**Table 5.** Overall prequential accuracy (%). The best value of each stream is in bold.
The last row is the average rank over the five streams (1 = best).

| Stream | HT | HAT | KNN | LB | ARF |
|---|--:|--:|--:|--:|--:|
| CovtypeNorm | 85.13 | 86.92 | 92.34 | 92.40 | **93.56** |
| Airlines | **66.70** | 64.40 | 65.58 | 64.26 | 64.84 |
| S1_AGR_Abrupt | 75.20 | 80.45 | 66.48 | **82.21** | 76.29 |
| S2_SEA_Gradual | 84.88 | 86.78 | 84.71 | 87.88 | **88.31** |
| S3_LED_Mixed | 63.08 | 70.23 | 55.12 | **71.96** | 71.70 |
| *Average rank* | 3.60 | 3.20 | 4.00 | 2.20 | **2.00** |

**Table 6.** Cohen's kappa κ (%).

| Stream | HT | HAT | KNN | LB | ARF |
|---|--:|--:|--:|--:|--:|
| CovtypeNorm | 70.71 | 74.13 | 84.77 | 84.84 | **87.15** |
| Airlines | 21.40 | 16.87 | **23.21** | 16.44 | 19.42 |
| S1_AGR_Abrupt | 50.14 | 60.85 | 32.73 | **64.13** | 52.37 |
| S2_SEA_Gradual | 67.21 | 71.45 | 67.10 | 73.81 | **74.75** |
| S3_LED_Mixed | 58.98 | 66.92 | 50.13 | **68.84** | 68.56 |
| *Average rank* | 3.80 | 3.20 | 3.80 | 2.20 | **2.00** |

**Top-performing models.** ARF has the best average rank (2.0) for both accuracy
and κ, and LB is very close (2.2). LB has a slightly higher mean accuracy over the
five streams (79.74% vs 78.94% for ARF), because it is much better than ARF on
S1_AGR_Abrupt. So the two ensembles are clearly the best models. HAT is third
(3.2), and it is better than HT on four of the five streams. KNN is last (4.0).

Some more observations:

- **The ensembles win on four streams**, but **Airlines is an exception**: there,
  the simple HT is the most accurate model (66.70%), and all models are within 2.5
  points of each other. All κ values on Airlines are low (16–23%), so no model learns
  much more than the class distribution. The majority class alone already gives 64.12%
  (Part 1). With so little to learn, the drift-adaptive models (HAT, LB, ARF) are a
  little worse than HT here. I think they react to the noise and replace parts of the
  model that were still useful.
- **κ and accuracy agree on the ranking in almost every case.** The only change is on
  Airlines, where KNN has the best κ (23.21) but not the best accuracy. I think KNN
  predicts the minority class more often than HT, which helps κ but not accuracy.
- **KNN depends a lot on the stream.** It is very good on CovtypeNorm (92.34%, close to
  the ensembles), but it is the worst on S1 (66.48%) and S3 (55.12%). AGR has several
  attributes that the class does not depend on, and LED has 17 irrelevant attributes
  out of 24. KNN gives all attributes the same weight in its distance, so these
  irrelevant attributes make the neighbours less useful. The trees choose only the
  useful attributes for their splits, so they do not have this problem.
- On the synthetic streams, all models with drift handling (HAT, LB, ARF) beat HT,
  which has no drift handling: by 1.1 to 7.0 points on S1, 1.9 to 3.4 on S2, and
  7.2 to 8.9 on S3.

## 3.1.3 Temporal kappa (κt)

κt compares a classifier with the **No-Change classifier**, which always predicts the
label of the previous instance: κt = (acc − acc_NC) / (100 − acc_NC). κt < 0 means
that the classifier is worse than simply repeating the last label.

**Table 7.** Temporal kappa κt (%). Negative values are in bold.

| Stream | HT | HAT | KNN | LB | ARF |
|---|--:|--:|--:|--:|--:|
| CovtypeNorm | **−58.86** | **−39.66** | 18.21 | 18.85 | 31.24 |
| Airlines | 18.03 | 12.36 | 15.27 | 12.01 | 13.46 |
| S1_AGR_Abrupt | 47.37 | 58.50 | 28.87 | 62.25 | 49.67 |
| S2_SEA_Gradual | 67.36 | 71.46 | 66.99 | 73.83 | 74.76 |
| S3_LED_Mixed | 58.94 | 66.90 | 50.09 | 68.82 | 68.53 |
| *Average rank* | 3.60 | 3.20 | 4.00 | 2.20 | 2.00 |

To explain these values, I computed the accuracy of the No-Change classifier and of
the majority-class classifier on every stream, from the true labels (Table 8).

**Table 8.** Accuracy of the two trivial baselines and of the best classifier (%).

| Stream | No-Change | Majority class | Best classifier | κt < 0 |
|---|--:|--:|--:|---|
| CovtypeNorm | **90.64** | 66.75 | 93.56 (ARF) | HT, HAT |
| Airlines | 59.38 | 64.12 | 66.70 (HT) | – |
| S1_AGR_Abrupt | 52.88 | 52.54 | 82.21 (LB) | – |
| S2_SEA_Gradual | 53.67 | 62.08 | 88.31 (ARF) | – |
| S3_LED_Mixed | 10.08 | 10.22 | 71.96 (LB) | – |

**Cases with κt < 0:** HT (−58.86) and HAT (−39.66) on **CovtypeNorm**. Both have a
good accuracy (85.13% and 86.92%), but the No-Change classifier gets 90.64% on this
stream. The reason is that CovtypeNorm has a strong **temporal dependence** between
the labels. The instances are areas of a forest, and in the file, areas that are near
each other come one after another, so they usually have the same cover type. In 90.64%
of the cases, the label is the same as the previous label. A model that ignores this
order and only looks at the attributes can have a high accuracy and still lose to
"repeat the last label". Even the best model, ARF, has only κt = 31.24%, although its
accuracy is 93.56%. Its κ is 87.15%, so κ (against chance) and κt (against
No-Change) give very different pictures here.

HT and HAT are below No-Change and the others are not, because they are the slowest to
learn this stream. Figure 2 shows that they have several windows with low accuracy
(e.g. HT drops to 74% in the window that ends at 25k and stays at 81–84% until 40k),
while KNN, LB and ARF stay at 90–99%. KNN uses only the last 1,000 instances, and in a stream
where neighbouring instances are alike, this local memory is very useful. This is also
why KNN does so well on CovtypeNorm but not on the other streams.

On the other streams, κt is positive for all models:

- On **Airlines**, the No-Change accuracy (59.38%) is lower than the majority-class
  accuracy (64.12%), so the labels are not very dependent on each other. κt (12–18%)
  is only a little lower than κ (16–23%).
- In the **synthetic streams**, every instance is generated independently, so there is
  no temporal dependence. No-Change is then about as good as random guessing with the
  class distribution (52.88%, 53.67% and 10.08%), and κt is almost the same as κ
  (for example 74.76 vs 74.75 for ARF on S2).

So κt mainly tells us how strong the order (autocorrelation) of the labels is. When it
is strong, as in CovtypeNorm, a negative κt shows that the model is missing an easy
source of information.

## 3.1.4 Prequential accuracy over time

Figures 2–6 show the accuracy in each of the 20 windows of 5,000 instances, with one
line per classifier. On the synthetic streams, the dashed lines show the true drift
centres and the grey bands show the gradual drift windows.

![Figure 2](../figures/part3_1_prequential_1_CovtypeNorm.png)

**Figure 2.** Prequential accuracy over time on CovtypeNorm (windows of 5,000 instances).

![Figure 3](../figures/part3_1_prequential_2_Airlines.png)

**Figure 3.** Prequential accuracy over time on Airlines.

![Figure 4](../figures/part3_1_prequential_3_S1_AGR_Abrupt.png)

**Figure 4.** Prequential accuracy over time on S1_AGR_Abrupt (abrupt drifts at 20k, 40k, 60k, 80k).

![Figure 5](../figures/part3_1_prequential_4_S2_SEA_Gradual.png)

**Figure 5.** Prequential accuracy over time on S2_SEA_Gradual (gradual drifts, width 5,000).

![Figure 6](../figures/part3_1_prequential_5_S3_LED_Mixed.png)

**Figure 6.** Prequential accuracy over time on S3_LED_Mixed (abrupt at 20k and 60k, gradual at 40k and 80k).

**Real streams.** On CovtypeNorm (Figure 2), all models are weak in the first 15,000
instances, where all seven classes appear (Part 1). They all jump up at 20k, when the
stream becomes mostly classes 1 and 2. After that, KNN, LB and ARF stay high (90–99%),
but HT and HAT drop several times (for example around 25k–40k and 60k–80k). On Airlines
(Figure 3), all five lines move together between about 57% and 75%. They go up and
down at the same windows, so these changes come from the data (some periods are harder
to predict) and not from a specific model.

**How deep are the drops, and how fast do the models recover?** A window of 5,000
instances is too wide to see how fast a model recovers, so I also used a rolling
accuracy over the last 1,000 instances (Figure 7). For every drift and classifier, I
measured:

- **Accuracy before:** accuracy on the 5,000 instances before the drift starts.
- **Lowest accuracy:** the lowest rolling accuracy in the 10,000 instances after the
  drift starts.
- **Drop** = accuracy before − lowest accuracy.
- **Recovery time:** the number of instances from the drift start until the rolling
  accuracy is back to the normal level. I define the normal level as the lower of the
  accuracy before the drift and the accuracy on the last 5,000 instances of the new
  concept, minus 2 points of tolerance. (The new concept can be harder than the old
  one, so I cannot always expect the old accuracy again.)

![Figure 7](../figures/part3_1_rolling_accuracy_synthetic.png)

**Figure 7.** Rolling accuracy over the last 1,000 instances on the three synthetic streams.

**Table 9.** Drop and recovery after the four drifts of each synthetic stream (mean
over the four drifts; the maximum drop is also given). Every classifier got back to
its normal level before the next drift in all 12 cases. The values for each single
drift are in `results/part3_1_drift_response_detail.md`.

| Stream | Classifier | Mean drop (points) | Max drop (points) | Mean recovery (instances) |
|---|---|--:|--:|--:|
| S1_AGR_Abrupt | HT | 22.0 | 34.8 | 8,565 |
| | HAT | 21.5 | 41.9 | **2,589** |
| | KNN | **6.0** | 11.6 | 3,120 |
| | LB | 18.7 | 27.9 | 8,577 |
| | ARF | 20.1 | 36.5 | 4,151 |
| S2_SEA_Gradual | HT | 6.5 | 9.0 | 6,849 |
| | HAT | 7.6 | 8.3 | 5,911 |
| | KNN | **5.5** | 8.5 | **4,517** |
| | LB | 8.6 | 11.8 | 6,111 |
| | ARF | 7.6 | 8.5 | 5,200 |
| S3_LED_Mixed | HT | 28.7 | 35.8 | 10,941 |
| | HAT | 25.6 | 29.5 | **3,094** |
| | KNN | **15.2** | 17.7 | 3,154 |
| | LB | 18.4 | 22.1 | 3,925 |
| | ARF | 20.2 | 24.3 | 3,825 |

What I observed:

- **HT (no drift handling) recovers the slowest.** On S3 it needs about 11,000 instances
  on average, and up to 16,848 for the last drift. Its windowed accuracy falls from
  about 70% to 44% at 45k and 65k (Figure 6). On S1, after the last drift (80k), it
  drops by 28 points and is still only at about 70% at the end of the stream, while
  HAT and LB are back at 97% within about 1,300–1,700 instances. HT never forgets: it
  keeps the old tree and can only slowly grow new branches, so its recovery depends on
  how much the old tree disagrees with the new concept.
- **HAT recovers the fastest** on the abrupt S1 and on S3 (about 2,600–3,100
  instances). When its ADWIN detectors see that a subtree has become worse, it builds a
  new subtree and switches to it. But HAT also has the **deepest single drop** (41.9
  points at 20k in S1). Its quick reaction does not prevent the first big drop; it only
  shortens it. HAT also has some sharp drops where **there is no drift**, for example
  around 12k, 32k, 72k and 92k in S3 (Figure 7). I think these come from false alarms
  inside the tree that replace a good subtree. This is the price of its plasticity.
- **KNN has the smallest drops** on all three streams, because it only remembers the
  last 1,000 instances. After this many new instances the old concept is completely
  gone. But its accuracy before each drift is already low (for example 55–57% on S3),
  so a small drop does not mean that KNN is a good model. It is very plastic but not
  accurate.
- **The ensembles (LB, ARF) have smaller drops than HT on S1 and S3**, because only some
  members are reset when a drift is detected, and the other members still vote. On S3,
  both recover in less than 4,000 instances. On S1, LB has a long mean recovery
  (8,577). This is not a slow reaction: LB is the best model on S1 (Figure 4). After
  the 20k and 40k drifts the new concepts are harder, and LB keeps slowly improving for
  10,000 instances or more before it reaches its final level, and my recovery time
  counts this slow learning too. ARF recovers fast at 40k, but after the last drift
  (80k) it is clearly slower than LB and HAT (Figure 4): it only reaches about 94% in
  the last window (95k–100k), while LB and HAT are at 97% from 90k.
- **Gradual drifts give smaller but longer drops.** On S2, the drops are only 5.5–8.6
  points (also because SEA has 10% noise, so accuracy is never much above 90%), and
  the recovery times (4,500–6,800 instances) include the 5,000-instance transition
  window. On S3, the drops at the gradual drifts (40k and 80k) are about as deep as at
  the abrupt ones, but they last longer (Figure 7). For example, HAT needs 4,570 and
  5,037 instances at 40k and 80k, but only 1,416 and 1,353 at the abrupt drifts at 20k
  and 60k.
- **Not every drift causes a drop.** At 40k in S1, HAT and ARF dropped by only 2.3 and
  1.5 points, because they had not yet learned the previous concept well (about 67%).
  When a model is still weak on the old concept, a drift costs it little.

## 3.1.5 Runtime

**Table 10.** Total runtime (s) and runtime per instance (µs) of every classifier on
every stream (N = 100,000). The last row is the mean over the five streams.

| Stream | HT (s) | HT (µs) | HAT (s) | HAT (µs) | KNN (s) | KNN (µs) | LB (s) | LB (µs) | ARF (s) | ARF (µs) |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| CovtypeNorm | 2.13 | 21.3 | 2.56 | 25.6 | 30.79 | 307.9 | 13.53 | 135.3 | 24.19 | 241.9 |
| Airlines | 1.04 | 10.4 | 2.76 | 27.6 | 8.97 | 89.7 | 43.74 | 437.4 | 42.85 | 428.5 |
| S1_AGR_Abrupt | 0.88 | 8.8 | 0.97 | 9.7 | 11.84 | 118.4 | 6.79 | 67.9 | 17.73 | 177.3 |
| S2_SEA_Gradual | 0.57 | 5.7 | 0.73 | 7.3 | 4.95 | 49.5 | 2.59 | 25.9 | 5.72 | 57.2 |
| S3_LED_Mixed | 0.87 | 8.7 | 1.33 | 13.3 | 36.79 | 367.9 | 9.41 | 94.1 | 10.77 | 107.7 |
| *Mean* | 1.10 | 11.0 | 1.67 | 16.7 | 18.67 | 186.7 | 15.21 | 152.1 | 20.25 | 202.5 |

- **HT is the fastest on every stream** (6–21 µs per instance), and **HAT is almost as
  cheap** (1.1–2.7 times the time of HT).
- **The ensembles are about 5–40 times slower than HT** (LB 4.6–42 times, ARF 10–41
  times), which makes sense with 10 trees. Their cost depends a lot on the stream: on S2 (3 numeric attributes) ARF needs
  57 µs, but on Airlines it needs 428 µs. Airlines has nominal attributes with many
  values (for example the airports), and I think the trees have to keep statistics for
  every value in every leaf, so they become much more expensive.
- **KNN's cost grows with the number of attributes**, because it computes the distance
  to all 1,000 instances in its window for every prediction: 49 µs on S2 (3 attributes),
  118 µs on S1 (9), 308 µs on CovtypeNorm (54) and 368 µs on S3 (24). On average it is
  as slow as the ensembles, but less accurate.
- Each run was timed once. On a laptop the CPU speed can change a little (for example
  with temperature), so small differences (like LB vs ARF on Airlines: 43.7 vs 42.9 s)
  are not meaningful. The big differences (a factor of 10 or more) are clear.

## 3.1.6 Effectiveness–efficiency trade-off

Figure 8 shows the accuracy against the runtime per instance (log scale) for every
stream. The dotted line connects the **Pareto-optimal** classifiers: those for which
no other classifier is both at least as accurate and at least as fast (and strictly
better in one of the two).

![Figure 8](../figures/part3_1_tradeoff.png)

**Figure 8.** Accuracy vs. runtime per instance (log scale). The dotted line is the Pareto front.

**Table 11.** The fastest and the most accurate classifier on each stream, how much
accuracy we gain by using the most accurate one, and how much slower it is.

| Stream | Fastest | Most accurate | Accuracy gain (points) | Slow-down (×) | Pareto-optimal (fast → accurate) |
|---|---|---|--:|--:|---|
| CovtypeNorm | HT (85.13%, 21.3 µs) | ARF (93.56%, 241.9 µs) | 8.44 | 11.4 | HT, HAT, LB, ARF |
| Airlines | HT (66.70%, 10.4 µs) | HT | 0.00 | 1.0 | HT |
| S1_AGR_Abrupt | HT (75.20%, 8.8 µs) | LB (82.21%, 67.9 µs) | 7.01 | 7.7 | HT, HAT, LB |
| S2_SEA_Gradual | HT (84.88%, 5.7 µs) | ARF (88.31%, 57.2 µs) | 3.43 | 10.1 | HT, HAT, LB, ARF |
| S3_LED_Mixed | HT (63.08%, 8.7 µs) | LB (71.96%, 94.1 µs) | 8.88 | 10.8 | HT, HAT, LB |

**Are the most accurate models also the fastest?** No, except on Airlines, where HT
is both. On the other four streams, the most accurate model (LB or ARF) is **7.7 to
11.4 times slower** than the fastest one (HT), and it gains **3.4 to 8.9 points** of
accuracy. So in general, higher accuracy costs more computation, and the relation is
clearly positive along the Pareto front.

But the relation is not simple, for three reasons:

1. **HAT gives most of the gain for very little cost.** Compared with HT, HAT is 1.1–1.5
   times slower on the synthetic streams and gains 1.9–7.2 points. On S1 it gets 75% of
   LB's gain over HT (5.25 of 7.01 points) for about 14% of LB's time, and on S3 it gets 81%
   (7.15 of 8.88 points) for 14% of LB's time. HAT is Pareto-optimal on four streams.
2. **The last points are the most expensive.** From HAT to the most accurate ensemble,
   we pay another 7–9.5 times the runtime for only 1.5–6.6 more points (for example on S3:
   +1.7 points for 7 times the time).
3. **A slow model is not always an accurate one.** KNN is never Pareto-optimal: on every
   stream, there is a model that is both faster and more accurate. ARF is dominated by
   LB on S1 and S3 (slower and less accurate). On Airlines, all four models with drift
   handling (or forgetting) are slower and less accurate than HT.

**Pareto-optimal classifiers:** HT is on the front of all five streams (it is always the
fastest). HAT and LB are on the front of four streams (all except Airlines), and ARF on
two (CovtypeNorm and S2). KNN is never on the front. If I had to choose one model for
these streams, **LB** is the most accurate on average (79.74%), while **HAT** gives the
best accuracy for its runtime.

## 3.1.7 How to reproduce

```bash
python src/part3_1_classifiers.py             # run all 25 evaluations, then tables and plots
python src/part3_1_classifiers.py --skip-run  # only tables and plots, from data/cache
```

It needs the synthetic streams from Part 1. The full run takes about 5 minutes on my
laptop (about 4.5 minutes of it is the 25 timed runs). The tables are written to
`results/part3_1_*` and the figures to `figures/part3_1_*`.
