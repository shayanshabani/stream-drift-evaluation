# CS533 Information Retrieval Systems, Fall 2026, Assignment No. 3
# Mohammadshayan Shabani (22601496), m.shabani@bilkent.edu.tr

"""Common plot style: one fixed colour and marker per method, and drift marks."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from streams import load_drifts  # noqa: E402

# Fixed colours (never cycled), so a method has the same colour in every figure.
# Markers are a second encoding for colour-blind readers and grey-scale prints.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac",
           "#008a17", "#6a4ce2", "#ec4647"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]

CLASSIFIER_STYLE = {
    name: {"color": PALETTE[i], "marker": MARKERS[i]}
    for i, name in enumerate(["HT", "HAT", "KNN", "LB", "ARF"])
}

# Detectors use the next palette slots, so they never share a colour with a classifier.
DETECTOR_STYLE = {
    name: {"color": PALETTE[5 + i], "marker": MARKERS[5 + i]}
    for i, name in enumerate(["HDDMAverage", "CUSUM", "ADWIN"])
}

plt.rcParams.update({
    "figure.dpi": 100,
    "savefig.dpi": 150,
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#e5e5e5",
    "grid.linewidth": 0.6,
    "legend.frameon": False,
    "lines.linewidth": 1.6,
    "lines.markersize": 4,
})


def mark_drifts(ax, stream_name, label=True):
    """Dashed line at every true drift centre; grey band over gradual drifts."""
    labelled = set()

    def legend_label(text):          # each label only once in the legend
        if not label or text in labelled:
            return None
        labelled.add(text)
        return text

    for d in load_drifts(stream_name):
        if d["type"] == "gradual":
            ax.axvspan(d["start"], d["end"], color="#9c9c9c", alpha=0.18, lw=0,
                       label=legend_label("gradual drift window"))
        ax.axvline(d["position"], color="#555555", ls="--", lw=0.9,
                   label=legend_label("true drift"))


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path
