# Part 2: Methods

Mohammadshayan Shabani (22601496)
CS533 Information Retrieval Systems, Assignment No. 3

## 2.1 Goal

In this part I set up the five classifiers and the three drift detectors that are
used in all experiments of Part 3. All of them are created in one place,
`src/methods.py`, with two functions:

- `make_classifier(name, schema)` returns a new classifier.
- `make_detector(name, **params)` returns a new detector. With no parameters it
  uses the default hyperparameters. The sensitivity analysis in Part 3.2 passes
  the parameter to change.

Every run creates new objects, so no model or detector is ever reused between two
runs. The script `src/part2_methods.py` writes the settings tables, checks that
every method works, and runs the detector screening that I used to choose the
three detectors (Section 2.3).

## 2.2 Classifiers

I used CapyMOA's default hyperparameters, except for the settings that the
assignment asks for (Table 2).

**Table 2.** The five classifiers and the settings that differ from the CapyMOA defaults.

| Name | CapyMOA class | Non-default settings | How it copes with drift |
|---|---|---|---|
| HT | `HoeffdingTree` | random_seed=1 | no drift handling (baseline) |
| HAT | `HoeffdingAdaptiveTree` | random_seed=1 | ADWIN in the nodes; a subtree that gets worse is replaced by a new one |
| KNN | `KNN` | random_seed=1, k=3, window_size=1000 | implicit forgetting: only the last 1,000 instances are kept |
| LB | `LeveragingBagging` | random_seed=1, ensemble_size=10 | ADWIN per member; the worst member is reset when a change is found |
| ARF | `AdaptiveRandomForestClassifier` | random_seed=1, ensemble_size=10 | per-tree warning and drift detectors (ADWIN) with background trees |

Some notes about the settings:

- For HT and HAT the default `random_seed` in CapyMOA is 0, not 1. So I always pass
  `random_seed=1`, for all classifiers, as the assignment asks.
- k=3 and window_size=1000 are already the KNN defaults, but I write them
  explicitly so the settings are clear.
- The default ensemble size in CapyMOA is 100. As the assignment says, I use 10
  members for LB and ARF, because 100 members are 5–10 times slower without a clear
  gain in accuracy.
- The base learner of LB and ARF is the default Hoeffding tree.
- For Part 3.3, `make_classifier` also accepts extra settings, for example
  `make_classifier("ARF", schema, drift_detection_method=CUSUM(), disable_background_learner=True)`.

## 2.3 Drift detectors

The assignment groups the detectors into three families (Table 2 of the
assignment): A. statistical process control, B. sequential analysis and
C. window-based. I had to choose one from each family.

**How I chose.** I did not want to choose randomly, so I first tried all nine
detectors with their default hyperparameters. I ran a HoeffdingTree
prequentially on each synthetic stream and recorded its 0/1 error signal. Then I
fed this same signal to every detector and scored the alarms with
`EvaluateDriftDetector(max_delay=1000)`, pooled over the three streams
(12 true drifts). This is the same protocol as Part 3.2, only with all nine
detectors. In each family, I chose the detector with the highest pooled F1.

**Table 3.** Screening of all nine detectors with default settings, on the
HoeffdingTree error signal (pooled over S1–S3, 12 true drifts). Recall is the
fraction of the 12 drifts that were detected. The delay is the mean number of
instances from the drift start to the first correct alarm.

| Detector | Family | Alarms | TP | FP | Missed | Precision | Recall | F1 | Mean delay |
|---|:-:|--:|--:|--:|--:|--:|--:|--:|--:|
| DDM | A | 13 | 7 | 6 | 6 | 0.538 | 0.500 | 0.519 | 1259 |
| RDDM | A | 21 | 16 | 5 | 2 | 0.762 | 0.833 | 0.796 | 2061 |
| **HDDMAverage** | A | 17 | 14 | 3 | 2 | 0.824 | 0.833 | **0.828** | 1217 |
| HDDMWeighted | A | 62 | 20 | 42 | 2 | 0.323 | 0.833 | 0.465 | 1295 |
| **CUSUM** | B | 14 | 13 | 1 | 1 | 0.929 | 0.917 | **0.923** | 1812 |
| PageHinkley | B | 10 | 4 | 6 | 8 | 0.400 | 0.333 | 0.364 | 2165 |
| **ADWIN** | C | 55 | 42 | 13 | 3 | 0.764 | 0.750 | **0.757** | 1431 |
| SEED | C | 51 | 17 | 34 | 1 | 0.333 | 0.917 | 0.489 | 1328 |
| STEPD | C | 102 | 28 | 74 | 1 | 0.275 | 0.917 | 0.422 | 699 |

So the three detectors I use in Part 3 are **HDDMAverage** (A), **CUSUM** (B) and
**ADWIN** (C). All of them keep their default hyperparameters (Table 4).

**Table 4.** The selected detectors and their default hyperparameters.

| Detector | Family | Default hyperparameters | Main idea |
|---|---|---|---|
| HDDMAverage | A. Statistical process control | drift_confidence=0.001, warning_confidence=0.005, two-sided test | Compares the mean error before and after every possible cut point. It uses Hoeffding's bound, so it does not assume that the error is normally distributed (DDM does). |
| CUSUM | B. Sequential analysis | min_n_instances=30, delta=0.005, lambda_=50 | Adds up how much the error is above its running mean (minus δ). The sum is never allowed to go below 0. An alarm is raised when the sum is larger than λ. |
| ADWIN | C. Window-based | delta=0.002 | Keeps a window of recent errors that grows while nothing changes. When two parts of the window have clearly different means, it drops the older part and raises an alarm. |

ADWIN is also a good choice for Part 3.3, because it is the detector that HAT, LB
and the default ARF already use inside. So in Part 3.3, "HT + ADWIN" can be compared
directly with HAT, and "ARF + ADWIN without background trees" with the default ARF.
In these pairs, the only difference is how the model reacts to an alarm, not the
detector itself.

**Things I noticed in the screening:**

- **CUSUM and PageHinkley** have the same λ=50 and δ=0.005, but PageHinkley
  missed 8 of the 12 drifts. To understand why, I wrote both update rules again in
  Python, and they gave exactly the same alarms as MOA. CUSUM uses
  `sum = max(0, sum + x − mean − δ)`, but PageHinkley uses
  `sum = α·sum + (x − mean − δ)`, which is never cut at 0. While the tree is
  learning, its error goes down, so x is often below the running mean and the
  PageHinkley sum becomes very negative (between −36 and −492 just before the
  drifts of S1 and S2). After a drift, the sum first has to climb back to 0 and
  then reach 50, so the alarm comes very late. For example, the drift at 40,000 in
  S1 was only detected at 49,319, which is far outside the acceptance window. So it
  counts as a miss and a false alarm at the same time.
- **HDDMWeighted, SEED and STEPD** find most drifts (recall 0.83–0.92), but with
  default settings they raise many false alarms (34–74). STEPD is the fastest
  (mean delay 699) but also the least precise, so it is a clear example of the
  stability–plasticity trade-off.
- **DDM** detected none of the four gradual drifts in S2_SEA_Gradual. RDDM,
  which is a modified DDM, is much better (recall 0.83), but its alarms come later
  than the others' (mean delay 2061).
- **ADWIN** gives many correct alarms per drift (42 TP for 9 detected drifts). It
  often fires several times during one drift, while it is still adapting its window.
  This does not hurt precision, but in Part 3.3 every alarm causes a reset, so it
  may matter there.

**A note on fairness.** I chose the detectors on the same synthetic streams that I
use in Part 3.2, so the selected detectors may look a bit better there than they
would on new streams. I think this is acceptable here, because the goal is only to
choose a reasonable detector from each family, and Part 3.2 reports the full
results, including the sensitivity analysis over the parameter grids.

## 2.4 Checks

The script also checks that the methods really work before running the long
experiments:

1. **Smoke test.** Every classifier ran on every stream for 2,000 instances
   with `prequential_evaluation`, and so did ARF with each of the three selected
   detectors and `disable_background_learner=True` (the Part 3.3 setting).
   All runs worked (`results/part2_smoke_test.md`). These accuracies are only for
   checking, not results, because 2,000 instances is too short.
2. **Error signal.** A classifier may return `None` when it cannot predict yet.
   CapyMOA's evaluator counts this as class 0, so my error signal does the same
   (`predicted_index()` in `methods.py`). To be sure, I compared the accuracy from my
   error signal with the accuracy of `prequential_evaluation` for the HoeffdingTree
   on all three synthetic streams. They are exactly the same (75.20%, 84.88% and
   63.08%).

## 2.5 How to reproduce

```bash
python src/part2_methods.py
```

It needs the synthetic streams from Part 1. It writes `results/part2_classifiers`,
`results/part2_detectors` (all nine detectors with their defaults and the grids of
Table 3 of the assignment), `results/part2_smoke_test` and
`results/part2_detector_screening`. On my laptop it takes about 35 seconds.
