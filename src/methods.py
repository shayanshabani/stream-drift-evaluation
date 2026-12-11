# CS533 Information Retrieval Systems, Fall 2026, Assignment No. 3
# Mohammadshayan Shabani (22601496), m.shabani@bilkent.edu.tr

"""The classifiers and drift detectors used in the experiments (Part 2),
and the detector-triggered reset wrapper of Part 3.3(a).

All other scripts create their methods only through this module, so every
experiment uses exactly the same settings:
    make_classifier(name, schema)   -> a new CapyMOA classifier
    make_detector(name, **params)   -> a new CapyMOA drift detector
    DriftResetHT(schema, detector)  -> HoeffdingTree reset by a detector
"""

import inspect

import config  # noqa: F401
from config import ENSEMBLE_SIZE, RANDOM_SEED

from capymoa import drift
from capymoa.base import Classifier
from capymoa.classifier import (
    KNN,
    AdaptiveRandomForestClassifier,
    HoeffdingAdaptiveTree,
    HoeffdingTree,
    LeveragingBagging,
)

# ---------------------------------------------------------------- classifiers
# name -> (CapyMOA class, settings that differ from the CapyMOA defaults,
#          how the model copes with drift)
CLASSIFIERS = {
    "HT": (HoeffdingTree, {},
           "no drift handling (baseline)"),
    "HAT": (HoeffdingAdaptiveTree, {},
            "ADWIN in each node, replaces subtrees that get worse"),
    "KNN": (KNN, {"k": 3, "window_size": 1000},
            "implicit forgetting with a sliding window"),
    "LB": (LeveragingBagging, {"ensemble_size": ENSEMBLE_SIZE},
           "ADWIN per member, resets the worst member on change"),
    "ARF": (AdaptiveRandomForestClassifier, {"ensemble_size": ENSEMBLE_SIZE},
            "warning/drift ADWIN per tree + background trees"),
}
CLASSIFIER_NAMES = list(CLASSIFIERS)


def make_classifier(name, schema, **overrides):
    """Create a new classifier. random_seed=1 is always used.

    `overrides` is only used in Part 3.3 for the ARF variants
    (e.g. drift_detection_method=..., disable_background_learner=True).
    """
    cls, params, _ = CLASSIFIERS[name]
    return cls(schema=schema, random_seed=RANDOM_SEED, **params, **overrides)


# ---------------------------------------------------------------- detectors
# All nine detectors of Table 2, with their family.
DETECTOR_FAMILIES = {
    "DDM": "A. Statistical process control",
    "RDDM": "A. Statistical process control",
    "HDDMAverage": "A. Statistical process control",
    "HDDMWeighted": "A. Statistical process control",
    "CUSUM": "B. Sequential analysis",
    "PageHinkley": "B. Sequential analysis",
    "ADWIN": "C. Window-based",
    "SEED": "C. Window-based",
    "STEPD": "C. Window-based",
}

# The three detectors used in Part 3: in each family, the one with the best
# pooled F1 in the default-settings screening of part2_methods.py
# (see report/part2.md).
SELECTED_DETECTORS = ["HDDMAverage", "CUSUM", "ADWIN"]

# Table 3: main sensitivity parameter and the values to try.
SENSITIVITY_GRIDS = {
    "DDM": ("out_control_level", [2.0, 2.5, 3.0, 3.5, 4.0, 5.0]),
    "RDDM": ("drift_level", [1.8, 2.0, 2.258, 2.5, 3.0, 3.5]),
    "HDDMAverage": ("drift_confidence", [1e-6, 1e-5, 1e-4, 1e-3, 5e-3]),
    "HDDMWeighted": ("drift_confidence", [1e-6, 1e-5, 1e-4, 1e-3, 5e-3]),
    "CUSUM": ("lambda_", [10, 25, 50, 75, 100, 150]),
    "PageHinkley": ("lambda_", [10, 25, 50, 75, 100, 150]),
    "ADWIN": ("delta", [1e-5, 1e-4, 1e-3, 2e-3, 1e-2, 5e-2]),
    "SEED": ("delta", [1e-3, 1e-2, 5e-2, 0.1, 0.2]),
    "STEPD": ("alpha_drift", [1e-5, 1e-4, 1e-3, 3e-3, 1e-2]),
}


def make_detector(name, **params):
    """Create a new detector object (default hyperparameters unless given)."""
    return getattr(drift.detectors, name)(**params)


def detector_defaults(name):
    """Default hyperparameters of a detector, read from its constructor."""
    sig = inspect.signature(getattr(drift.detectors, name).__init__)
    return {p.name: p.default for p in sig.parameters.values()
            if p.name not in ("self", "CLI")}


def predicted_index(prediction):
    """CapyMOA evaluators count a missing prediction (None) as class 0.

    The error signals use the same rule, so they agree with the accuracy
    reported by the evaluators.
    """
    return 0 if prediction is None else prediction


# ---------------------------------------------------------------- Part 3.3
class DriftResetHT(Classifier):
    """HoeffdingTree that is replaced by a new, empty tree when the detector fires.

    In every training step it
      (1) computes the 0/1 error of the current tree on the instance
          (a None prediction counts as class 0) and feeds it to the detector,
      (2) if the detector signals a drift, replaces the tree with a new, empty
          HoeffdingTree with the same hyperparameters, and
      (3) trains the (possibly new) tree on the instance.
    """

    def __init__(self, schema, detector, random_seed=RANDOM_SEED):
        super().__init__(schema=schema, random_seed=random_seed)
        self.detector = detector          # a new detector object per run
        self.model = make_classifier("HT", schema)
        self.resets = []                  # positions (1-based) of the resets
        self.n_trained = 0

    def __str__(self):
        return f"DriftResetHT({self.detector})"

    def predict(self, instance):
        return self.model.predict(instance)

    def predict_proba(self, instance):
        return self.model.predict_proba(instance)

    def train(self, instance):
        self.n_trained += 1
        error = predicted_index(self.model.predict(instance)) != instance.y_index   # (1)
        self.detector.add_element(float(error))
        if self.detector.detected_change():                                         # (2)
            self.model = make_classifier("HT", self.schema)
            self.resets.append(self.n_trained)
        self.model.train(instance)                                                  # (3)


def arf_drift_count(arf):
    """Total number of drifts detected by the trees of a (trained) ARF.

    MOA keeps this counter in a protected field of each ensemble member, so it
    is read with Java reflection. With the background learner disabled, every
    detected drift resets one tree.
    """
    moa = arf.moa_learner
    ensemble_field = moa.getClass().getDeclaredField("ensemble")
    ensemble_field.setAccessible(True)
    total = 0
    for member in ensemble_field.get(moa):
        counter = member.getClass().getDeclaredField("numberOfDriftsDetected")
        counter.setAccessible(True)
        total += int(counter.get(member))
    return total
