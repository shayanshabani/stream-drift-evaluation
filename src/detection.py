# CS533 Information Retrieval Systems, Fall 2026, Assignment No. 3
# Mohammadshayan Shabani (22601496), m.shabani@bilkent.edu.tr

"""Helpers for drift detection: error signal, alarms and scoring.

Used by the detector check in Part 2 and by the full evaluation in Part 3.2.
"""

import numpy as np

import config  # noqa: F401
from config import MAX_DETECTION_DELAY, N_INSTANCES
from methods import make_classifier, predicted_index
from streams import drift_windows, load_drifts, load_stream

from capymoa.drift.eval_detector import EvaluateDriftDetector


def hoeffding_error_signal(stream_name, n=N_INSTANCES):
    """Run a HoeffdingTree prequentially and return its 0/1 error signal.

    errors[t-1] = 1 if instance t was misclassified, else 0.
    The tree is never reset.
    """
    stream = load_stream(stream_name)
    tree = make_classifier("HT", stream.get_schema())
    errors = np.zeros(n, dtype=np.int8)
    for t in range(n):
        instance = stream.next_instance()
        prediction = predicted_index(tree.predict(instance))   # test ...
        errors[t] = prediction != instance.y_index
        tree.train(instance)                                    # ... then train
    return errors


def run_detector(detector, errors):
    """Feed an error signal to a detector and return its alarm positions (1-based)."""
    for e in errors:
        detector.add_element(float(e))
    return list(detector.detection_index)


def score_alarms(alarms, stream_name, n=N_INSTANCES):
    """Score alarms against the true drifts of a synthetic stream.

    Recall is the fraction of drifts detected (episode_recall), and F1 is
    computed from precision and this recall, as the assignment asks
    (m.recall and m.f1 are not used).
    """
    m = EvaluateDriftDetector(max_delay=MAX_DETECTION_DELAY).calc_performance(
        trues=drift_windows(stream_name), preds=alarms, tot_n_instances=n)
    return {
        "alarms": m.n_alarms,
        "tp": m.tp,
        "fp": m.fp,
        "fn": m.fn,
        "drifts": m.n_episodes,
        "precision": m.precision,
        "recall": m.episode_recall,
        "f1": f1_score(m.precision, m.episode_recall),
        "delay": m.mdt,
    }


def f1_score(precision, recall):
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def pool_scores(scores):
    """Pool the scores of several streams (e.g. 3 streams = 12 true drifts).

    Counts are summed; precision, recall and F1 are computed again from the
    sums; the delay is the mean over all detected drifts.
    """
    tp = sum(s["tp"] for s in scores)
    fp = sum(s["fp"] for s in scores)
    drifts = sum(s["drifts"] for s in scores)
    detected = [s["drifts"] - s["fn"] for s in scores]
    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = sum(detected) / drifts
    delays = [s["delay"] * d for s, d in zip(scores, detected) if d > 0]
    return {
        "alarms": sum(s["alarms"] for s in scores),
        "tp": tp,
        "fp": fp,
        "fn": sum(s["fn"] for s in scores),
        "drifts": drifts,
        "precision": precision,
        "recall": recall,
        "f1": f1_score(precision, recall),
        "delay": sum(delays) / sum(detected) if sum(detected) > 0 else float("nan"),
    }


def per_drift_detections(alarms, stream_name, max_delay=MAX_DETECTION_DELAY):
    """What happened at every true drift, with the same rule as EvaluateDriftDetector.

    An alarm is correct for a drift if it falls in [start, end + max_delay].
    The delay is measured from the drift start (as m.mdt does) and also from
    the drift centre, which is fairer for gradual drifts.
    """
    alarms = np.asarray(alarms)
    rows = []
    for d in load_drifts(stream_name):
        inside = alarms[(alarms >= d["start"]) & (alarms <= d["end"] + max_delay)]
        first = int(inside[0]) if len(inside) else None
        rows.append({
            "type": d["type"],
            "position": d["position"],
            "start": d["start"],
            "end": d["end"],
            "detected": first is not None,
            "first_alarm": first,
            "alarms_in_window": len(inside),
            "delay_from_start": first - d["start"] if first is not None else np.nan,
            "delay_from_centre": first - d["position"] if first is not None else np.nan,
        })
    return rows


def false_alarm_positions(alarms, stream_name, max_delay=MAX_DETECTION_DELAY):
    """Alarms that are outside every acceptance window."""
    windows = [(d["start"], d["end"] + max_delay) for d in load_drifts(stream_name)]
    return [a for a in alarms if not any(lo <= a <= hi for lo, hi in windows)]
