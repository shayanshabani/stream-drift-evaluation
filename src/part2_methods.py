# CS533 Information Retrieval Systems, Fall 2026, Assignment No. 3
# Mohammadshayan Shabani (22601496), m.shabani@bilkent.edu.tr

"""Part 2: set up the classifiers and drift detectors, and check them.

Steps:
  1. Write the settings of the 5 classifiers and the 9 detectors (tables).
  2. Smoke test: run every classifier on every stream for a few thousand
     instances, and ARF with each selected detector, to be sure they all work.
  3. Check that the error signal (None counted as class 0) gives the same
     accuracy as CapyMOA's evaluator.
  4. Screen all 9 detectors with default settings on the HoeffdingTree error
     signal of the synthetic streams. This is only used to choose one
     detector per family; the full evaluation is in Part 3.2.

Run:  python src/part2_methods.py
"""

import config
from config import ALL_STREAMS, SYNTHETIC_STREAMS, part_dirs
from detection import hoeffding_error_signal, pool_scores, run_detector, score_alarms
from methods import (
    CLASSIFIER_NAMES,
    CLASSIFIERS,
    DETECTOR_FAMILIES,
    SELECTED_DETECTORS,
    SENSITIVITY_GRIDS,
    detector_defaults,
    make_classifier,
    make_detector,
)
from streams import load_stream
from utils import save_table

import pandas as pd
from capymoa.evaluation import prequential_evaluation

SMOKE_TEST_INSTANCES = 2_000
TABLES_DIR, _ = part_dirs("part2")


def settings_tables():
    """Tables with the settings of all classifiers and detectors."""
    clf_rows = []
    for name in CLASSIFIER_NAMES:
        cls, params, handling = CLASSIFIERS[name]
        settings = ", ".join(f"{k}={v}" for k, v in params.items())
        clf_rows.append({"Name": name, "CapyMOA class": cls.__name__,
                         "Non-default settings": f"random_seed=1, {settings}".rstrip(", "),
                         "Drift handling": handling})

    det_rows = []
    for name, family in DETECTOR_FAMILIES.items():
        param, grid = SENSITIVITY_GRIDS[name]
        defaults = ", ".join(f"{k}={v}" for k, v in detector_defaults(name).items())
        det_rows.append({"Detector": name, "Family": family,
                         "Default hyperparameters": defaults,
                         "Sensitivity parameter": param,
                         "Grid (Part 3.2)": ", ".join(f"{v:g}" for v in grid),
                         "Selected": "yes" if name in SELECTED_DETECTORS else ""})
    return pd.DataFrame(clf_rows), pd.DataFrame(det_rows)


def smoke_test():
    """Run every method for a few instances on every stream."""
    rows = []
    for stream_name in ALL_STREAMS:
        stream = load_stream(stream_name)
        schema = stream.get_schema()
        learners = {name: make_classifier(name, schema) for name in CLASSIFIER_NAMES}
        for det in SELECTED_DETECTORS:
            learners[f"ARF+{det}"] = make_classifier(
                "ARF", schema, drift_detection_method=make_detector(det),
                disable_background_learner=True)
        row = {"Stream": stream_name}
        for name, learner in learners.items():
            results = prequential_evaluation(stream, learner,
                                             max_instances=SMOKE_TEST_INSTANCES)
            row[name] = results["cumulative"].accuracy()
        rows.append(row)
        print(f"  {stream_name}: ok")
    return pd.DataFrame(rows)


def check_error_signal(stream_name, errors):
    """The error signal must give the same accuracy as the CapyMOA evaluator."""
    stream = load_stream(stream_name)
    results = prequential_evaluation(stream, make_classifier("HT", stream.get_schema()),
                                     max_instances=len(errors))
    from_signal = 100.0 * (1 - errors.mean())
    from_evaluator = results["cumulative"].accuracy()
    if abs(from_signal - from_evaluator) > 1e-9:
        raise RuntimeError(f"{stream_name}: error signal accuracy {from_signal} "
                           f"!= evaluator accuracy {from_evaluator}")
    return from_signal


def screen_detectors(signals):
    """All 9 detectors (defaults) on the same HT error signals, pooled over the 3 streams."""
    rows = []
    for name, family in DETECTOR_FAMILIES.items():
        scores = [score_alarms(run_detector(make_detector(name), errors), stream_name)
                  for stream_name, errors in signals.items()]
        pooled = pool_scores(scores)
        rows.append({"Detector": name, "Family": family[:2].strip(". "),
                     "Alarms": pooled["alarms"], "TP": pooled["tp"], "FP": pooled["fp"],
                     "Missed (FN)": pooled["fn"], "Precision": pooled["precision"],
                     "Recall": pooled["recall"], "F1": pooled["f1"],
                     "Mean delay": pooled["delay"]})
    return pd.DataFrame(rows)


def main():
    config.ensure_dirs()

    print("== Settings")
    clf_table, det_table = settings_tables()
    print(save_table(clf_table, TABLES_DIR / "classifiers"), "\n")
    print(save_table(det_table, TABLES_DIR / "detectors"), "\n")

    print(f"== Smoke test ({SMOKE_TEST_INSTANCES:,} instances per stream)")
    smoke = smoke_test()
    print(save_table(smoke, TABLES_DIR / "smoke_test", float_fmt="%.2f"), "\n")

    print("== HoeffdingTree error signals")
    signals = {}
    for stream_name in SYNTHETIC_STREAMS:
        signals[stream_name] = hoeffding_error_signal(stream_name)
        acc = check_error_signal(stream_name, signals[stream_name])
        print(f"  {stream_name}: HT accuracy {acc:.2f}% (same as the evaluator)")

    print("\n== Detector screening (defaults, pooled over 3 streams = 12 drifts)")
    screening = screen_detectors(signals)
    print(save_table(screening, TABLES_DIR / "detector_screening", float_fmt="%.3f"))


if __name__ == "__main__":
    main()
