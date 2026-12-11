# CS533 Information Retrieval Systems, Fall 2026, Assignment No. 3
# Mohammadshayan Shabani (22601496), m.shabani@bilkent.edu.tr

"""Creating, saving and loading the five data streams (Part 1).

Later parts only need two functions from here:
    load_stream(name)   -> a fresh CapyMOA stream positioned at instance 1
    load_drifts(name)   -> the ground-truth drifts of a synthetic stream
"""

import json

import config  # noqa: F401  (sets CAPYMOA_DATASETS_DIR before capymoa is used)
from config import (
    DRIFT_POSITIONS,
    GRADUAL_WIDTH,
    N_INSTANCES,
    REAL_STREAMS,
    SYNTHETIC_DIR,
    SYNTHETIC_STREAMS,
)

from capymoa.datasets import Airlines, CovtypeNorm
from capymoa.stream import stream_from_file
from capymoa.stream.drift import AbruptDrift, DriftStream, GradualDrift
from capymoa.stream.generator import (
    SEA,
    AgrawalGenerator,
    LEDGenerator,
    LEDGeneratorDrift,
)


# ------------------------------------------------------------------ Table 1
def _make_drift(kind):
    """Return a function that builds a drift of the given kind at a position."""
    if kind == "abrupt":
        return lambda p: AbruptDrift(position=p)
    if kind == "gradual":
        return lambda p: GradualDrift(position=p, width=GRADUAL_WIDTH)
    raise ValueError(f"unknown drift kind: {kind}")


def _agrawal_concepts():
    funcs, seeds = [1, 2, 4, 6, 3], [11, 12, 13, 14, 15]
    return [AgrawalGenerator(instance_random_seed=s, classification_function=f)
            for f, s in zip(funcs, seeds)]


def _sea_concepts():
    funcs, seeds = [1, 2, 3, 4, 1], [21, 22, 23, 24, 25]
    return [SEA(instance_random_seed=s, function=f, noise_percentage=10)
            for f, s in zip(funcs, seeds)]


def _led_concepts():
    # Concept 1 is the plain LEDGenerator, concepts 2-5 swap some attributes.
    seeds = [31, 32, 33, 34, 35]
    n_drift_attrs = [3, 7, 1, 5]
    concepts = [LEDGenerator(instance_random_seed=seeds[0], noise_percentage=10)]
    concepts += [LEDGeneratorDrift(instance_random_seed=s, noise_percentage=10,
                                   number_of_attributes_with_drift=d)
                 for s, d in zip(seeds[1:], n_drift_attrs)]
    return concepts


# name -> (function that builds the 5 concepts, the 4 drift kinds)
SYNTHETIC_SPECS = {
    "S1_AGR_Abrupt": (_agrawal_concepts, ["abrupt"] * 4),
    "S2_SEA_Gradual": (_sea_concepts, ["gradual"] * 4),
    "S3_LED_Mixed": (_led_concepts, ["abrupt", "gradual", "abrupt", "gradual"]),
}


def build_synthetic_stream(name):
    """Compose the DriftStream of Table 1 (5 concepts, 4 drifts)."""
    make_concepts, kinds = SYNTHETIC_SPECS[name]
    concepts = make_concepts()
    parts = [concepts[0]]
    for concept, kind, pos in zip(concepts[1:], kinds, DRIFT_POSITIONS):
        parts += [_make_drift(kind)(pos), concept]
    return DriftStream(stream=parts)


# ------------------------------------------------------------------ saving
def _paths(name):
    return SYNTHETIC_DIR / f"{name}.arff", SYNTHETIC_DIR / f"{name}_drifts.json"


def save_first_n_arff(stream, n, path):
    """Write the header and the first n instances of a stream to an ARFF file.

    save_stream_arff() cannot be used here because it reads until the stream
    ends, which never happens for a generator.
    """
    with open(path, "w") as f:
        f.write(str(stream.get_schema().get_moa_header()))
        for _ in range(n):
            f.write(str(stream.next_instance().java_instance.toString()) + "\n")


def drift_to_dict(drift):
    """Turn a CapyMOA drift object into a plain dict for the JSON file."""
    if isinstance(drift, GradualDrift):
        return {"type": "gradual", "position": drift.position,
                "start": drift.start, "end": drift.end, "width": drift.width}
    return {"type": "abrupt", "position": drift.position,
            "start": drift.position, "end": drift.position, "width": 0}


def generate_synthetic_streams(overwrite=False):
    """Generate the three synthetic streams and save them with their drifts."""
    SYNTHETIC_DIR.mkdir(parents=True, exist_ok=True)
    for name in SYNTHETIC_STREAMS:
        arff_path, json_path = _paths(name)
        if arff_path.exists() and json_path.exists() and not overwrite:
            print(f"[skip] {name}: already exists ({arff_path.name})")
            continue
        stream = build_synthetic_stream(name)
        save_first_n_arff(stream, N_INSTANCES, arff_path)
        drifts = [drift_to_dict(d) for d in stream.get_drifts()]
        with open(json_path, "w") as f:
            json.dump({"name": name, "n_instances": N_INSTANCES,
                       "drifts": drifts}, f, indent=2)
        print(f"[saved] {name}: {arff_path.name}, {json_path.name}")


# ------------------------------------------------------------------ loading
def load_stream(name):
    """Return a fresh stream (starting at instance 1) for one of the 5 streams.

    Real streams are longer than N_INSTANCES; the caller must stop after
    N_INSTANCES instances (e.g. max_instances=N_INSTANCES).
    """
    if name == "CovtypeNorm":
        return CovtypeNorm()
    if name == "Airlines":
        return Airlines()
    if name in SYNTHETIC_STREAMS:
        arff_path, _ = _paths(name)
        if not arff_path.exists():
            raise FileNotFoundError(
                f"{arff_path} not found. Run `python src/part1_streams.py` first.")
        return stream_from_file(arff_path, dataset_name=name)
    raise ValueError(f"unknown stream: {name}")


def load_drifts(name):
    """Return the ground-truth drifts of a stream as a list of dicts.

    Each dict has: type, position, start, end, width. Real streams have no
    known drifts, so an empty list is returned for them.
    """
    if name in REAL_STREAMS:
        return []
    _, json_path = _paths(name)
    with open(json_path) as f:
        return json.load(f)["drifts"]


def drift_windows(name):
    """(start, end) pairs as expected by EvaluateDriftDetector.calc_performance."""
    return [(d["start"], d["end"]) for d in load_drifts(name)]
