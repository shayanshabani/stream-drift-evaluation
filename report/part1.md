# Part 1: Data Streams

Mohammadshayan Shabani (22601496), m.shabani@bilkent.edu.tr
CS533 Information Retrieval Systems, Assignment No. 3

## 1.1 Goal

In this part I prepared the five data streams used in all experiments: two real
streams and three synthetic streams. Every stream is cut to its first
N = 100,000 instances, so all of them have the same length.

## 1.2 Real streams

Both real streams come from `capymoa.datasets`. They are downloaded
automatically into `./data` the first time they are used. I set the
`CAPYMOA_DATASETS_DIR` variable in `src/config.py`, so the files always go to
the same folder, no matter which folder the scripts are run from.

- **CovtypeNorm** (`CovtypeNorm()`): forest cover type, normalized version.
  It has 581,012 instances, and I use only the first 100,000.
- **Airlines** (`Airlines()`): predicting whether a flight is delayed. It has
  539,383 instances, and I use only the first 100,000.

We do not know where the drifts are in these streams, so they are not used for
the drift detector scoring in Part 3.2.

## 1.3 Synthetic streams

Each synthetic stream is a `DriftStream` with five concepts and four drifts,
centred at instances 20,000, 40,000, 60,000 and 80,000. I used exactly the
generators, parameters and seeds of Table 1 in the assignment. All other
parameters keep their default values.

- **S1_AGR_Abrupt:** `AgrawalGenerator` with classification functions
  1, 2, 4, 6, 3 and seeds 11–15. All four drifts are abrupt.
- **S2_SEA_Gradual:** `SEA` with functions 1, 2, 3, 4, 1, seeds 21–25 and 10% noise.
  All four drifts are gradual with a width of 5,000. The last concept uses the
  same function as the first one, so this is also a recurring concept.
- **S3_LED_Mixed:** concept 1 is `LEDGenerator`, and concepts 2–5 are
  `LEDGeneratorDrift` with 3, 7, 1 and 5 drifting attributes. The seeds are
  31–35 and the noise is 10%. The drifts are abrupt, gradual, abrupt, gradual.

An abrupt drift (`AbruptDrift(position=p)`) switches to the new concept at
instance p. A gradual drift (`GradualDrift(position=p, width=5000)`) mixes the
two concepts in the window [p − 2,500, p + 2,500]. In CapyMOA 0.15.1, the
probability of taking an instance from the new concept follows a sigmoid that
goes from 1% at the start of the window to 99% at the end. Outside the window,
all instances come from one concept only. I checked this with
`get_concept_counts()`: each of the five concepts gives about 20,000 instances
(for example 19,991 / 19,980 / 20,070 / 19,984 / 19,975 for S2).

**Saving and reloading.** A generator never ends, so I did not use
`save_stream_arff()`. Instead, `save_first_n_arff()` in `src/streams.py` writes
the ARFF header and then exactly the first 100,000 instances. For each stream I
also save a small JSON file with the true drifts (type, centre position, start,
end and width), for example:

```json
{"type": "gradual", "position": 40000, "start": 37500, "end": 42500, "width": 5000}
```

For an abrupt drift, start = end = position. This makes it easy to build the
acceptance windows `(start, end)` for `EvaluateDriftDetector` in Part 3.2.

All later parts get the streams through one function, `load_stream(name)`.
It always returns a **new** stream object that starts at instance 1. This avoids
the problem mentioned in the assignment: without a restart, the second
classifier would continue from instance 100,001 (real data) or find no instances
left (ARFF file). The synthetic streams are reloaded from their ARFF files with
`stream_from_file()`.

To make sure that saving and reloading does not change the data, I generated
each synthetic stream again and compared it with its ARFF file, one instance at
a time. For all three streams, all 100,000 labels were the same and the largest
difference in any attribute value was 0. The ARFF files also contain no extra
instances after 100,000. Since every generator has a fixed seed, running the
script again gives exactly the same files.

## 1.4 Stream properties

Table 1 shows the basic properties of the five streams. All values are computed
on the first 100,000 instances, as read back through `load_stream()`.

**Table 1.** Basic properties of the five streams (N = 100,000 each).

| Stream | Instances | Attributes (nominal / numeric) | Classes | Majority class (%) | Drift positions and types |
|---|---:|---|---:|---|---|
| CovtypeNorm | 100,000 | 54 (44 / 10) | 7 | class 2 (66.75%) | unknown (real data) |
| Airlines | 100,000 | 7 (4 / 3) | 2 | class 0 (64.12%) | unknown (real data) |
| S1_AGR_Abrupt | 100,000 | 9 (3 / 6) | 2 | groupB (52.54%) | 20k, 40k, 60k, 80k: all abrupt |
| S2_SEA_Gradual | 100,000 | 3 (0 / 3) | 2 | groupB (62.08%) | 20k, 40k, 60k, 80k: all gradual, width 5,000 ([17.5k–22.5k], [37.5k–42.5k], [57.5k–62.5k], [77.5k–82.5k]) |
| S3_LED_Mixed | 100,000 | 24 (24 / 0) | 10 | class 3 (10.22%) | 20k abrupt, 40k gradual [37.5k–42.5k], 60k abrupt, 80k gradual [77.5k–82.5k] |

The majority-class percentage is the accuracy of a classifier that always
predicts the most common class of the whole stream. It is a useful lower bound
when we look at accuracies in Part 3.1. For S3 it is very low (about 10%)
because LED has 10 almost balanced classes.

## 1.5 Class distribution over time

A drift does not always change the class distribution, but when it does, it
also changes the "easy" baseline accuracy. To see this, I computed the share of
every class in the 20 windows of 5,000 instances (Figure 1). The majority-class
share of each window is saved in `results/part1_majority_share_per_window.csv`.

![Figure 1](../figures/part1_class_distribution.png)

**Figure 1.** Share of each class in each window of 5,000 instances. Dashed lines
show the drift centres, and grey areas show the gradual drift windows.

What I observed:

- **CovtypeNorm** has a strong change in the class distribution. In the first
  15,000 instances all seven classes appear, and the majority-class share is only
  16–25%. After about instance 15,000, classes 1 and 2 cover almost the whole
  stream, and the majority share goes up to 63–89%. So even without known drift
  points, this stream is clearly not stationary.
- **Airlines** keeps its two classes, but the share of class 0 moves between about 48%
  and 80% from window to window. There are no clear jumps, only frequent changes.
- **S1_AGR_Abrupt:** the share of groupA is about 67% in concept 1, about 38–41%
  in concepts 2–4 and about 53% in concept 5. So the drifts at 20k and 80k also
  change the class distribution, but the drifts at 40k and 60k change only the
  decision function. Those two drifts can only be seen in the classifier's error,
  not in the labels.
- **S2_SEA_Gradual:** the share of groupA is about 36%, 42%, 30%, 46% and 36% in
  the five concepts. Every drift changes the class distribution a little. The last
  concept goes back to the first value, because it uses the same function (1).
- **S3_LED_Mixed:** the ten classes stay at about 10% each over the whole stream.
  The drifts in LED only swap some attributes, so P(y) does not change at all and
  only P(x | y) changes. A detector can only notice these drifts from the error
  of the classifier. Also, LED has 10% noise and 17 irrelevant attributes, so the
  best possible accuracy is limited even without drift.

These observations will help in Part 3. For example, a drift that changes only
the decision function (S1 at 40k/60k, all drifts in S3) is harder to notice than
a drift that also moves the class distribution.

## 1.6 How to reproduce

```bash
python src/part1_streams.py              # generate (if missing) and describe the streams
python src/part1_streams.py --overwrite  # regenerate the synthetic ARFF files
```

The ARFF files and the real datasets are not stored in the repository. The script creates them again. On my laptop (Intel i7-1065G7,
15 GB RAM) the whole part takes about 25 seconds, including the first download of
the two real datasets.
