# CS533 Information Retrieval Systems, Fall 2026, Assignment No. 3
# Mohammadshayan Shabani (22601496), m.shabani@bilkent.edu.tr

"""Part 1: prepare the five data streams and describe them.

Steps:
  1. Generate the three synthetic streams of Table 1 and save them to disk
     (ARFF with exactly N instances + a JSON file with the true drifts).
  2. Reload every stream the same way later parts will (load_stream) and
     read its first N instances.
  3. Write the properties table (instances, attributes, classes, majority
     class %, drifts) and a plot of the class distribution over time.

Run:  python src/part1_streams.py [--overwrite]
"""

import argparse
from collections import Counter

import config
from config import ALL_STREAMS, N_INSTANCES, WINDOW_SIZE, part_dirs
from streams import generate_synthetic_streams, load_drifts, load_stream
from utils import save_table

import matplotlib

TABLES_DIR, FIGURES_DIR = part_dirs("part1")

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def read_labels(stream, n):
    """Read the first n instances and return their class indices."""
    labels = []
    while len(labels) < n and stream.has_more_instances():
        labels.append(stream.next_instance().y_index)
    return np.array(labels)


def describe_drifts(drifts):
    if not drifts:
        return "unknown (real data)"
    parts = []
    for d in drifts:
        if d["type"] == "abrupt":
            parts.append(f"abrupt@{d['position'] // 1000}k")
        else:
            parts.append(f"gradual@{d['position'] // 1000}k "
                         f"[{d['start'] / 1000:g}k-{d['end'] / 1000:g}k]")
    return ", ".join(parts)


def stream_properties(name, labels, schema):
    counts = Counter(labels.tolist())
    majority_idx, majority_count = counts.most_common(1)[0]
    return {
        "Stream": name,
        "Instances": len(labels),
        "Attributes": schema.get_num_attributes(),
        "Nominal": schema.get_num_nominal_attributes(),
        "Numeric": schema.get_num_numeric_attributes(),
        "Classes": schema.get_num_classes(),
        "Majority class": schema.get_value_for_index(majority_idx),
        "Majority %": 100.0 * majority_count / len(labels),
        "Drifts (position, type)": describe_drifts(load_drifts(name)),
    }


def window_class_shares(labels, n_classes):
    """Share of each class in each non-overlapping window (rows = windows)."""
    n_win = len(labels) // WINDOW_SIZE
    shares = np.zeros((n_win, n_classes))
    for w in range(n_win):
        chunk = labels[w * WINDOW_SIZE:(w + 1) * WINDOW_SIZE]
        shares[w] = np.bincount(chunk, minlength=n_classes) / len(chunk)
    return shares


def plot_class_distribution(all_shares):
    """One subplot per stream: stacked class shares per window + true drifts."""
    fig, axes = plt.subplots(len(all_shares), 1, figsize=(9, 2.1 * len(all_shares)),
                             sharex=True)
    for ax, (name, (shares, class_names)) in zip(axes, all_shares.items()):
        # Each window is drawn as a flat step from its start to its end.
        edges = np.arange(len(shares) + 1) * WINDOW_SIZE
        x = np.repeat(edges, 2)[1:-1]
        ax.stackplot(x, np.repeat(shares, 2, axis=0).T, labels=class_names, alpha=0.85,
                     colors=plt.cm.tab10.colors[:len(class_names)])
        for d in load_drifts(name):
            if d["type"] == "gradual":
                ax.axvspan(d["start"], d["end"], color="grey", alpha=0.3, lw=0)
            ax.axvline(d["position"], color="black", ls="--", lw=1)
        ax.set_ylim(0, 1)
        ax.set_xlim(0, N_INSTANCES)
        ax.set_ylabel("class share")
        ax.set_title(name, fontsize=10, loc="left")
        ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=7,
                  title="class", title_fontsize=7)
    axes[-1].set_xlabel(f"instance (windows of {WINDOW_SIZE:,})")
    fig.suptitle("Class distribution over time (dashed = drift centre, "
                 "grey = gradual drift window)", fontsize=10)
    fig.tight_layout()
    path = FIGURES_DIR / "class_distribution.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--overwrite", action="store_true",
                        help="regenerate the synthetic ARFF files even if they exist")
    args = parser.parse_args()
    config.ensure_dirs()

    print("== Generating synthetic streams")
    generate_synthetic_streams(overwrite=args.overwrite)

    print("== Reading streams")
    rows, all_shares = [], {}
    for name in ALL_STREAMS:
        stream = load_stream(name)
        schema = stream.get_schema()
        labels = read_labels(stream, N_INSTANCES)
        if len(labels) != N_INSTANCES:
            raise RuntimeError(f"{name}: expected {N_INSTANCES} instances, got {len(labels)}")
        rows.append(stream_properties(name, labels, schema))
        all_shares[name] = (window_class_shares(labels, schema.get_num_classes()),
                            list(schema.get_label_values()))
        print(f"  {name}: {len(labels):,} instances read")

    table = pd.DataFrame(rows)
    md = save_table(table, TABLES_DIR / "stream_properties", float_fmt="%.2f")
    print("\n" + md + "\n")

    # Majority-class share per window: useful later to explain kappa_t and
    # accuracy changes that come from a change in the class prior.
    win = pd.DataFrame({name: shares.max(axis=1) * 100
                        for name, (shares, _) in all_shares.items()})
    win.insert(0, "Window", [f"{w * WINDOW_SIZE // 1000}k-{(w + 1) * WINDOW_SIZE // 1000}k"
                             for w in range(len(win))])
    save_table(win, TABLES_DIR / "majority_share_per_window", float_fmt="%.1f")

    fig_path = plot_class_distribution(all_shares)
    print(f"Saved tables to {TABLES_DIR} and figure to {fig_path}")


if __name__ == "__main__":
    main()
