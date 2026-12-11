# CS533 Information Retrieval Systems, Fall 2026, Assignment No. 3
# Mohammadshayan Shabani (22601496), m.shabani@bilkent.edu.tr

"""Prequential (test-then-train) evaluation, shared by Part 3.1 and 3.3."""

import numpy as np

import config  # noqa: F401
from config import N_INSTANCES, WINDOW_SIZE
from methods import make_classifier, predicted_index
from streams import load_stream

from capymoa.evaluation import prequential_evaluation


def run_prequential(stream_name, make_learner, optimise=True):
    """Evaluate one learner on the first N instances of a stream.

    make_learner(schema) must return a new learner. CapyMOA's
    prequential_evaluation restarts the stream, tests every instance before
    training on it, and (for MOA learners, optimise=True) runs the loop inside
    the JVM.

    Returns a dict with the cumulative metrics (in %), the 20 window
    accuracies, the runtime and the per-instance 0/1 error signal.
    """
    stream = load_stream(stream_name)
    learner = make_learner(stream.get_schema())
    results = prequential_evaluation(stream, learner, max_instances=N_INSTANCES,
                                     window_size=WINDOW_SIZE, store_predictions=True,
                                     store_y=True, optimise=optimise)
    y_true = np.asarray(results.ground_truth_y(), dtype=np.int16)
    y_pred = np.array([predicted_index(p) for p in results.predictions()], dtype=np.int16)
    if len(y_true) != N_INSTANCES:
        raise RuntimeError(f"{stream_name}: only {len(y_true)} instances evaluated")

    cumulative = results["cumulative"]
    return {
        "accuracy": cumulative.accuracy(),
        "kappa": cumulative.kappa(),
        "kappa_t": cumulative.kappa_t(),
        "windowed_accuracy": list(results["windowed"].accuracy()),
        "runtime_s": results.wallclock(),
        "cpu_s": results.cpu_time(),
        "us_per_instance": results.wallclock() / N_INSTANCES * 1e6,
        "errors": (y_pred != y_true).astype(np.int8),
        "y_true": y_true,
        "learner": learner,
    }


def warm_up_jvm(n=2_000):
    """Run a short evaluation so JVM start-up does not count in the first timing."""
    stream = load_stream("S1_AGR_Abrupt")
    prequential_evaluation(stream, make_classifier("HT", stream.get_schema()),
                           max_instances=n, window_size=WINDOW_SIZE)


def rolling_accuracy(errors, width=1_000):
    """Accuracy (%) of the last `width` instances at every time t (NaN for t < width)."""
    correct = 1 - errors.astype(float)
    csum = np.concatenate([[0.0], np.cumsum(correct)])
    acc = np.full(len(errors), np.nan)
    acc[width - 1:] = (csum[width:] - csum[:-width]) / width * 100
    return acc


def no_change_accuracy(y_true):
    """Accuracy (%) of the No-Change classifier, which predicts the previous label."""
    return 100.0 * np.mean(y_true[1:] == y_true[:-1])


def majority_accuracy(y_true):
    """Accuracy (%) of always predicting the most frequent class of the stream."""
    return 100.0 * np.bincount(y_true).max() / len(y_true)
