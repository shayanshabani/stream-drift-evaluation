# Part 3.2: Evaluating Drift Detectors on the Synthetic Streams

Mohammadshayan Shabani (22601496)
CS533 Information Retrieval Systems, Assignment No. 3

## 3.2.1 Setup

**Protocol.** For each synthetic stream (S1, S2, S3), I ran a HoeffdingTree with
default hyperparameters prequentially on all 100,000 instances, without ever
resetting it, and recorded its error signal e_t ∈ {0, 1} (e_t = 1 if instance t is
misclassified). A `None` prediction counts as class 0, the same as in CapyMOA's
evaluator. In Part 2 I checked that the accuracy from this signal is exactly the
accuracy of the evaluator (75.20%, 84.88% and 63.08%). Then I fed the **same** signal
to each of the three detectors chosen in Part 2 (HDDMAverage, CUSUM, ADWIN), with
default hyperparameters and a new detector object for every run. Since every detector
sees exactly the same input, the differences come only from the detectors.

**Scoring.** I scored the alarm positions (`detector.detection_index`) with
`EvaluateDriftDetector(max_delay=1000)`. An alarm is correct if it falls in the
acceptance window [drift start, drift end + 1,000]. For an abrupt drift this is
[p, p + 1,000]. For a gradual drift with width 5,000 it is [p − 2,500, p + 3,500].
For each detector and stream I report:

- the number of alarms (`m.n_alarms`), correct detections (`m.tp`), false alarms
  (`m.fp`) and missed drifts (`m.fn`)
- Precision = TP / (TP + FP) (`m.precision`)
- Recall = fraction of the true drifts detected (`m.episode_recall`)
- F1 = 2·P·R / (P + R), computed from these two. I did not use `m.recall` and `m.f1`,
  as the assignment says.
- the mean detection delay of the first correct alarm (`m.mdt`), measured from the
  **drift start**

**Pooled totals.** For the pooled row of each detector (3 streams, 12 drifts) I
added up the counts, computed precision, recall and F1 again from the sums, and
averaged the delay over all detected drifts (`pool_scores()` in `src/detection.py`).

To answer the analysis questions, I also wrote a small function that applies the same
window rule to each drift separately (`per_drift_detections()`). It gives the delay of
every single drift, measured both from the drift start (like `m.mdt`) and from the
drift centre. I checked that its counts agree with `EvaluateDriftDetector`.

## 3.2.2 Results with default parameters

**Table 12.** Detection results with default parameters. "Pooled" gives the totals
over the three streams (12 true drifts). The delay is the mean number of instances from
the drift start to the first correct alarm. The best pooled values are in bold.

| Detector | Stream | Alarms | TP | FP | Missed | Precision | Recall | F1 | Mean delay |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|
| HDDMAverage | S1_AGR_Abrupt | 4 | 4 | 0 | 0 | 1.000 | 1.000 | 1.000 | 175 |
| | S2_SEA_Gradual | 4 | 3 | 1 | 2 | 0.750 | 0.500 | 0.600 | 4,260 |
| | S3_LED_Mixed | 9 | 7 | 2 | 0 | 0.778 | 1.000 | 0.875 | 738 |
| | **Pooled (12 drifts)** | 17 | 14 | 3 | 2 | 0.824 | 0.833 | 0.828 | **1,217** |
| CUSUM | S1_AGR_Abrupt | 4 | 4 | 0 | 0 | 1.000 | 1.000 | 1.000 | 454 |
| | S2_SEA_Gradual | 3 | 3 | 0 | 1 | 1.000 | 0.750 | 0.857 | 4,351 |
| | S3_LED_Mixed | 7 | 6 | 1 | 0 | 0.857 | 1.000 | 0.923 | 1,265 |
| | **Pooled (12 drifts)** | 14 | 13 | **1** | **1** | **0.929** | **0.917** | **0.923** | 1,812 |
| ADWIN | S1_AGR_Abrupt | 18 | 14 | 4 | 1 | 0.778 | 0.750 | 0.764 | 213 |
| | S2_SEA_Gradual | 11 | 5 | 6 | 2 | 0.455 | 0.500 | 0.476 | 3,892 |
| | S3_LED_Mixed | 26 | 23 | 3 | 0 | 0.885 | 1.000 | 0.939 | 1,114 |
| | **Pooled (12 drifts)** | 55 | 42 | 13 | 3 | 0.764 | 0.750 | 0.757 | 1,431 |

Figure 9 shows the alarms of every detector on a timeline, together with the
acceptance windows of the true drifts and the HT error rate that the detectors
monitor.

![Figure 9](figures/alarm_timeline.png)

**Figure 9.** Alarms of the three detectors (default settings) on the three synthetic
streams. For each stream, the upper panel shows the HT error rate over the last 1,000
instances, and the lower panel shows the alarms (| = correct alarm, × = false alarm).
Green bands are the acceptance windows [start, end + 1,000], and dashed lines are the
drift centres.

To relate the detections to the drifts themselves, Table 13 lists every drift with its
**severity**, measured as the change in the HT error rate: the error in the 2,000
instances before the drift starts vs. in the 2,000 instances after it ends.

**Table 13.** What each detector did at each drift: the delay from the drift start to the
first correct alarm, with the number of alarms inside the window in brackets.

| Stream | Drift | Acceptance window | HT error before (%) | HT error after (%) | Increase (points) | HDDMAverage | CUSUM | ADWIN |
|---|---|---|--:|--:|--:|---|---|---|
| S1 | abrupt@20k | [20,000, 21,000] | 5.7 | 37.0 | +31.3 | 87 (1) | 127 (1) | 64 (5) |
| S1 | abrupt@40k | [40,000, 41,000] | 18.1 | 29.7 | +11.6 | 306 (1) | 675 (1) | 448 (6) |
| S1 | abrupt@60k | [60,000, 61,000] | 27.0 | 33.7 | +6.7 | 286 (1) | 823 (1) | **missed** |
| S1 | abrupt@80k | [80,000, 81,000] | 22.9 | 50.8 | +27.9 | 20 (1) | 190 (1) | 128 (3) |
| S2 | gradual@20k | [17,500, 23,500] | 10.9 | 16.8 | +5.8 | **missed** | 5,882 (1) | **missed** |
| S2 | gradual@40k | [37,500, 43,500] | 12.8 | 18.9 | +6.0 | 3,759 (2) | 3,243 (1) | 3,620 (3) |
| S2 | gradual@60k | [57,500, 63,500] | 14.6 | 22.7 | +8.1 | 4,761 (1) | 3,928 (1) | 4,164 (2) |
| S2 | gradual@80k | [77,500, 83,500] | 17.2 | 14.9 | **−2.2** | **missed** | **missed** | **missed** |
| S3 | abrupt@20k | [20,000, 21,000] | 28.0 | 41.7 | +13.7 | 57 (1) | 150 (1) | 96 (3) |
| S3 | gradual@40k | [37,500, 43,500] | 25.3 | 54.0 | +28.7 | 1,703 (2) | 1,752 (2) | 1,828 (12) |
| S3 | abrupt@60k | [60,000, 61,000] | 28.9 | 63.1 | +34.2 | 22 (1) | 139 (1) | 64 (1) |
| S3 | gradual@80k | [77,500, 83,500] | 30.2 | 51.3 | +21.1 | 1,171 (3) | 3,019 (2) | 2,468 (7) |

**Table 14.** Recall and detection delay for abrupt and gradual drifts (6 of each over the
three streams). For gradual drifts, the delay from the start includes the first half of
the 5,000-instance transition, so I also give the delay from the drift centre.

| Detector | Drift type | Detected | Recall | Mean delay from start | Mean delay from centre | Range (from start) |
|---|---|--:|--:|--:|--:|---|
| HDDMAverage | abrupt | 6 / 6 | 1.00 | **130** | **130** | 20 – 306 |
| HDDMAverage | gradual | 4 / 6 | 0.67 | **2,849** | **349** | 1,171 – 4,761 |
| CUSUM | abrupt | 6 / 6 | 1.00 | 351 | 351 | 127 – 823 |
| CUSUM | gradual | 5 / 6 | **0.83** | 3,565 | 1,065 | 1,752 – 5,882 |
| ADWIN | abrupt | 5 / 6 | 0.83 | 160 | 160 | 64 – 448 |
| ADWIN | gradual | 4 / 6 | 0.67 | 3,020 | 520 | 1,828 – 4,164 |

## 3.2.3 Sensitivity analysis

For each detector, I changed its main sensitivity parameter over the values of Table 3
in the assignment, kept all other parameters at their defaults, and repeated the scoring
on the same three error signals. Note that the direction differs: a **larger**
`drift_confidence` (HDDMAverage) or `delta` (ADWIN) makes the detector more sensitive,
but for CUSUM a **smaller** `lambda_` (the alarm threshold) does.

**Table 15.** Sensitivity analysis, pooled over the three streams (12 drifts). The
default values are marked with *. The best F1 of each detector is in bold. The results
for each stream separately are in `tables/sensitivity_per_stream.md`.

| Detector | Value | Alarms | TP | FP | Missed | Precision | Recall | F1 | Mean delay |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| HDDMAverage (`drift_confidence`) | 1e-6 | 11 | 7 | 4 | 6 | 0.636 | 0.500 | 0.560 | 972 |
| | 1e-5 | 12 | 9 | 3 | 4 | 0.750 | 0.667 | 0.706 | 1,447 |
| | 1e-4 | 11 | 9 | 2 | 4 | 0.818 | 0.667 | 0.735 | 1,088 |
| | 1e-3 * | 17 | 14 | 3 | 2 | 0.824 | 0.833 | **0.828** | 1,217 |
| | 5e-3 | 38 | 15 | 23 | 2 | 0.395 | 0.833 | 0.536 | 1,105 |
| CUSUM (`lambda_`) | 10 | 287 | 59 | 228 | 0 | 0.206 | 1.000 | 0.341 | 709 |
| | 25 | 26 | 17 | 9 | 1 | 0.654 | 0.917 | 0.763 | 1,224 |
| | 50 * | 14 | 13 | 1 | 1 | 0.929 | 0.917 | **0.923** | 1,812 |
| | 75 | 13 | 10 | 3 | 3 | 0.769 | 0.750 | 0.759 | 1,751 |
| | 100 | 13 | 9 | 4 | 4 | 0.692 | 0.667 | 0.679 | 2,120 |
| | 150 | 12 | 7 | 5 | 5 | 0.583 | 0.583 | 0.583 | 2,052 |
| ADWIN (`delta`) | 1e-5 | 50 | 40 | 10 | 3 | 0.800 | 0.750 | 0.774 | 1,676 |
| | 1e-4 | 53 | 42 | 11 | 3 | 0.792 | 0.750 | 0.771 | 1,627 |
| | 1e-3 | 54 | 42 | 12 | 3 | 0.778 | 0.750 | 0.764 | 1,449 |
| | 2e-3 * | 55 | 42 | 13 | 3 | 0.764 | 0.750 | 0.757 | 1,431 |
| | 1e-2 | 58 | 49 | 9 | 1 | 0.845 | 0.917 | 0.879 | 1,648 |
| | 5e-2 | 59 | 50 | 9 | 1 | 0.847 | 0.917 | **0.881** | 1,465 |

![Figure 10](figures/sensitivity.png)

**Figure 10.** Sensitivity analysis. Top row: pooled precision, recall and F1 against the
parameter value (log scale for HDDMAverage and ADWIN). Middle row: mean detection delay.
Bottom row: F1 on each stream separately. The dotted line marks the default value.

## 3.2.4 Analysis and discussion

### Which detectors have the highest F1 and recall, and which give the most false alarms?

**CUSUM** has the best pooled F1 (0.923), recall (0.917, 11 of 12 drifts) and precision
(0.929) with default parameters. It raises only 14 alarms in total, one false alarm and
one missed drift. **HDDMAverage** is second (F1 0.828, recall 0.833), and **ADWIN** is
third (F1 0.757, recall 0.750).

**ADWIN produces the most false alarms** (13, against 3 for HDDMAverage and 1 for CUSUM),
and by far the most alarms in total (55 for 12 drifts). There are two reasons:

1. ADWIN fires **many times for one drift**: 42 correct alarms for only 9 detected
   drifts, for example 12 alarms in the window of the 40k drift of S3. After each alarm
   it drops the older part of its window, but while the error is still changing, the
   rest of the window again looks different, so it fires again. (ADWIN only checks for
   change every 32 instances, so its alarms come at multiples of 32, e.g. 20,064,
   20,096, 20,128, …) The evaluator counts every alarm inside the window as a TP, so
   these repeated alarms do not lower the precision. But they will matter in Part 3.3,
   where every alarm resets the model.
2. Most of its false alarms are **late repetitions** of a detection that just missed its
   window. On S2, ADWIN fires five times between 24,000 and 26,176, just after the window
   of the 20k drift closed (23,500). On S1 it fires four times at 61,056–61,408, only 56
   instances after the 60k window closed (61,000). Each such case counts as one missed
   drift **and** several false alarms.

**Delays for abrupt vs gradual drifts (Table 14).** The difference is very large. Abrupt
drifts are found after 130–351 instances on average (HDDMAverage is the fastest with 130;
its fastest single detection is only 20 instances after the 80k drift of S1). Gradual
drifts are found after 2,849–3,565 instances when measured from the drift start, which is
10–22 times longer. Part of this is just how the delay is measured: in the first half of
a gradual drift most instances still come from the old concept, so no detector can react
there. Measured from the drift **centre**, the gradual delays are 349–1,065 instances,
still 2.7–3.3 times longer than for abrupt drifts. Gradual drifts are also detected less
often (recall 0.67–0.83 vs 0.83–1.00). In a gradual drift the error goes up slowly (Figure
9, S2), so each detector needs more instances before the change is significant. The order
of the detectors is the same for both types: HDDMAverage is fastest, ADWIN second and
CUSUM slowest.

### Which detection strategy works best on these streams, and why?

On these streams, **sequential analysis (CUSUM) is the most effective family** overall:
it has the best F1 and the fewest false alarms, but it is also the slowest. Each family has
a clear profile:

- **Sequential analysis (CUSUM)** adds up the small differences between the error and its
  running mean, and does not let the sum go below zero. So a small change that lasts for a
  long time is collected until it passes λ, while short noise mostly cancels out. This fits
  a 0/1 error signal well: a single error says almost nothing, but a lasting shift of a few
  points is clear in the sum. This is why CUSUM is best on the noisy, slow S2 (recall 0.75
  vs 0.50 for the others; it is the only one that catches the weak 20k drift, at 5,882
  instances after the start). The cost is speed: collecting evidence takes time, so on
  abrupt drifts it is 2–3 times slower than the other two (351 vs 130–160 instances).
- **Statistical process control (HDDMAverage)** compares the mean error before and after a
  cut point using Hoeffding's bound. It is the **fastest** (130 instances on abrupt drifts)
  and very precise on clear drifts (perfect on S1). But a gradual, small change in S2
  stays inside its confidence bound for too long, so it misses two of the four S2 drifts.
- **Window-based (ADWIN)** has high recall on S3 and fast reactions on abrupt drifts, but
  with its default δ it gives many repeated and late alarms (see above), which lowers its
  F1. With δ = 0.01–0.05 its F1 goes up to 0.88 (Section 3.2.3), close to CUSUM.

So I think CUSUM wins mainly because it is the most **stable** of the three: it does not
react to noise, and these streams have 10% label noise (S2, S3). When **speed** matters more
than a few false alarms, HDDMAverage is the better choice. I should also note that I chose
the best detector of each family on these same streams (Part 2), so these results are
somewhat optimistic for all three detectors.

### How does sensitivity relate to the stream characteristics? Are some drifts missed by all, or some false alarms raised by all?

**Drift severity is the most important factor.** Table 13 shows that every drift where the
HT error increased by **11.6 points or more** (7 of the 12 drifts) was detected by all three
detectors. All missed detections are at the weakest drifts: S1@60k (+6.7,
missed by ADWIN), S2@20k (+5.8, missed by HDDMAverage and ADWIN, and caught late by CUSUM)
and S2@80k (−2.2, missed by all). The severity depends on the generator: in LED, a new concept moves some attributes to
other positions, so the tree suddenly splits on the wrong attributes (+13.7 to +34.2 points;
interestingly, the 60k drift is the most severe although its concept swaps only 1 attribute,
so the number of swapped attributes alone does not decide the severity). In SEA only the
threshold of x1 + x2 ≤ θ moves, which changes the label of only 8.5% to 20.6% of the
instances (I computed this from the thresholds θ = 8, 9, 7, 9.5 of functions 1–4 and checked
them on generated data).

**Drift type.** Gradual drifts spread the same change over 5,000 instances, so the change in
the error per instance is smaller, and the detectors need more evidence (Table 14).

**Noise and number of classes.** The base error level matters too, because a detector has to
find the change on top of the normal ups and downs of the error. In S1 (no label noise) the
HT error is only 5.7% before the first drift, so even a small increase stands out. In S2 the
10% label noise keeps the error at 11–17%, and the changes are small (6–8 points), so S2 is
the hardest stream for all detectors (F1 0.48–0.86). S3 has 10% noise and **10 classes**, so
its base error is high (about 28%), and an error signal with a mean near 0.3 varies much more
than one near 0.06. Still, S3 is the easiest stream for CUSUM and ADWIN (F1 0.92–0.94),
because its drifts are so severe (+14 to +34 points) that they are clearly above this
variation.

The per-stream F1 curves (Figure 10, bottom row) show that **each stream needs a different
sensitivity**:

- **S2** (small, gradual, noisy) needs a sensitive setting. ADWIN's F1 on S2 grows from
  0.48 (default) to 0.73 at δ = 0.05, and HDDMAverage has F1 = 0 on S2 at
  `drift_confidence = 1e-6`.
- **S3** (large drifts) works with almost any setting. CUSUM's F1 on S3 stays between 0.89
  and 0.95 for all λ from 25 to 150, and only drops at λ = 10.
- **S1** prefers a medium setting: with too little sensitivity it misses the weak 60k drift,
  and with too much it gets false alarms (HDDMAverage F1 on S1 drops from 1.0 to 0.47 at
  5e-3).

**One drift was missed by all detectors: S2 at 80k** (Figure 11, left). This drift goes back
from function 4 to function 1, so it is also a recurring concept, and it changes the labels of
13.1% of the instances, more than the 20k drift (8.5%). So the data really changes, but the
HT error does not go up: it goes **down** from 17.2% to 14.9%. The HT had been struggling with
concept 4 (θ = 9.5) since 60k, and function 1 (θ = 8) is a boundary that it had learned well at
the start of the stream. For this model the new concept is easier than the old one. A detector
that only watches the error of the model **cannot** see a drift that does not hurt the model.
For prediction this is not a big problem (the model is already good on the new concept), but
it shows that "no alarm" does not mean "no drift".

**One false alarm was raised by all detectors: S3 at about 15,500** (HDDMAverage 15,531,
CUSUM 15,522, ADWIN 15,456–15,552), far from any drift (Figure 11, right). The error signal
shows a real, short peak there: the HT error goes from about 30% to 47% in instances
15,500–16,000, and then back to 28%. To find out why, I checked the size of the tree: the HT
was a **single leaf** (a Naive Bayes model) until 15,000 instances and made its **first
splits** between 15,000 and 16,000. The new leaves start with almost no data, so for a short
time the predictions get worse, until the leaves have learned enough. So the detectors were
right that the error signal changed, but the cause was the learner itself, not the data. This
is a basic limitation of detectors that monitor the model's error: they cannot tell a change
in the data from a change in the model.

![Figure 11](figures/shared_events.png)

**Figure 11.** HT error rate (rolling over the last 500 and 2,000 instances) around the drift
missed by all detectors (left) and the false alarm raised by all detectors (right). The
triangles are the alarms, the green band is the acceptance window, and the dashed line is the
drift centre.

The other false alarms are not shared: HDDMAverage also fires at 3,754 in S3, early in the
stream, where the error is flat (0.27 before and 0.28 after). I first thought this was its
two-sided test reacting to a *decrease* in error, but a one-sided HDDMAverage gives the same
alarm, so I could not find a clear reason for it.

### Are the default parameters a good choice? What does the sensitivity analysis show about the trade-off?

- **HDDMAverage and CUSUM:** yes. For both, the default value gives the best F1 in the grid
  (0.828 and 0.923), and F1 goes down on both sides (Figure 10).
- **ADWIN:** no, at least not on these streams. Its default δ = 0.002 has almost the lowest F1
  in the grid (0.757), and the more sensitive δ = 0.01 and 0.05 give 0.879–0.881 with
  **fewer** false alarms (9 instead of 13) and higher recall (11 instead of 9 drifts). Being
  more sensitive makes ADWIN fire a little earlier, so the S1@60k drift (352 instances after
  the start) and the S2@20k drift (5,924) are now detected inside their windows instead of
  just after them. Since these values were chosen on the same
  streams, I would not use this as a general rule. But it shows that ADWIN's default is quite
  conservative for a noisy 0/1 error signal.

The analysis shows the expected trade-off between false alarms and missed or late detections,
with one surprise:

- **Too sensitive → many false alarms.** CUSUM with λ = 10 finds all 12 drifts with the
  shortest delay (709), but raises 287 alarms, 228 of them false (precision 0.21).
  HDDMAverage with 5e-3 raises 23 false alarms. Here the detector reacts to the noise of the
  error signal.
- **Not sensitive enough → missed and late detections.** CUSUM with λ = 150 misses 5 drifts,
  and its mean delay grows from 709 (λ = 10) to about 2,100 (λ = 100–150). HDDMAverage with
  1e-6 misses 6 of 12 drifts.
- **The surprise: being less sensitive does not remove false alarms.** For CUSUM, the number
  of false alarms *goes up* again from λ = 50 to λ = 150 (1 → 5), and for HDDMAverage it is 4
  at 1e-6 vs 3 at the default. When I looked at these false alarms, most of them (3 of 4, 4 of
  5, and 3 of 4) come within 3,000 instances **after** a window closed: they are late
  detections of a real drift. With a fixed acceptance window (1,000 instances after the
  drift), a detection that is too late counts as a missed drift and a false alarm at the same
  time. So with this metric, the best F1 is in the middle of the range: high enough
  sensitivity to be in time, but not so high that noise causes alarms.

The mean delay (Figure 10, middle row) only shows a clear trend for CUSUM (larger λ → later
alarms). For the other two the curve is not monotonic, because the set of detected drifts
changes with the parameter: when a weak, slow drift starts to be detected, its long delay
raises the mean.

## 3.2.5 How to reproduce

```bash
python src/part3_2_detectors.py
```

It needs the synthetic streams from Part 1 and takes about 30 seconds on my laptop. The
tables are written to `report/part3_2/tables/` (`detection_results`, `per_drift`,
`delay_by_drift_type`, `shared_events`, `sensitivity_pooled`, `sensitivity_per_stream`, and
all alarm positions in `alarms.json`) and the figures to `report/part3_2/figures/`.
