# CS533 Information Retrieval Systems, Fall 2026, Assignment No. 3
# Mohammadshayan Shabani (22601496), m.shabani@bilkent.edu.tr

"""Part 3.3: effect of the drift detectors inside stream classifiers.

(a) Single model: DriftResetHT (HoeffdingTree reset by a detector) with each of
    the three detectors, compared with the plain HT and HAT. As a reference,
    an "oracle" HT is reset exactly at the true drift centres (synthetic streams).
(b) Ensemble: ARF without drift detection, ARF + each detector (background
    learner disabled, so a drift signal simply resets the tree) and the
    default ARF.
(c) Stress test (synthetic streams): HT+D and ARF+D with the most and the least
    sensitive parameter value of Table 3, to measure what costs more
    accuracy: extra false alarms or missed drifts.

All runs use the same prequential protocol as Part 3.1 (N = 100,000, windows
of 5,000). The (a) runs use the Python loop of prequential_evaluation (the
wrapper is a Python classifier), so HT and HAT are also run with that loop to
keep the runtimes comparable. All (b) runs are MOA learners and use the JVM loop.

Run:  python src/part3_3_adaptation.py             # run + analyse
      python src/part3_3_adaptation.py --skip-run  # analyse saved results only
"""

import argparse
import json

import numpy as np
import pandas as pd

import config
from config import (
    ALL_STREAMS,
    DATA_DIR,
    N_INSTANCES,
    SYNTHETIC_STREAMS,
    WINDOW_SIZE,
    part_dirs,
)
from detection import pool_scores, score_alarms
from evaluation import rolling_accuracy, run_prequential, warm_up_jvm
from methods import (
    SELECTED_DETECTORS,
    SENSITIVITY_GRIDS,
    DriftResetHT,
    arf_drift_count,
    detector_defaults,
    make_classifier,
    make_detector,
)
from plotting import CLASSIFIER_STYLE, DETECTOR_STYLE, PALETTE, mark_drifts, plt, save
from streams import load_drifts
from utils import hardware_info, save_table

TABLES_DIR, FIGURES_DIR = part_dirs("part3_3")
CACHE_DIR = DATA_DIR / "cache"
RUNS_FILE = CACHE_DIR / "part3_3_runs.json"
SIGNALS_FILE = CACHE_DIR / "part3_3_errors.npz"
PART3_2_RESULTS = config.REPORT_DIR / "part3_2" / "tables" / "detection_results.csv"

SINGLE = ["HT", "HAT"] + [f"HT+{d}" for d in SELECTED_DETECTORS] + ["HT+Oracle"]
ENSEMBLE = ["ARF (no detection)"] + [f"ARF+{d}" for d in SELECTED_DETECTORS] + ["ARF (default)"]


class OracleDetector:
    """A 'perfect' detector: fires exactly at the given positions.

    It has the same interface as the CapyMOA detectors, so DriftResetHT can use it.
    """

    def __init__(self, positions):
        self.positions = set(positions)
        self.idx = 0
        self.in_change = False
        self.detection_index = []

    def __str__(self):
        return "Oracle"

    def add_element(self, element):
        self.idx += 1
        self.in_change = self.idx in self.positions
        if self.in_change:
            self.detection_index.append(self.idx)

    def detected_change(self):
        return self.in_change


# ====================================================================== learners
def single_learner(config_name, stream_name, detector_params=None):
    """Factory for the (a) configurations: schema -> new learner."""
    if config_name in ("HT", "HAT"):
        return lambda schema: make_classifier(config_name, schema)
    if config_name == "HT+Oracle":
        centres = [d["position"] for d in load_drifts(stream_name)]
        return lambda schema: DriftResetHT(schema, OracleDetector(centres))
    det = config_name.split("+")[1]
    return lambda schema: DriftResetHT(schema, make_detector(det, **(detector_params or {})))


def ensemble_learner(config_name, detector_params=None):
    """Factory for the (b) configurations (Table 4 of the assignment)."""
    if config_name == "ARF (no detection)":
        return lambda schema: make_classifier("ARF", schema, disable_drift_detection=True)
    if config_name == "ARF (default)":
        return lambda schema: make_classifier("ARF", schema)
    det = config_name.split("+")[1]
    return lambda schema: make_classifier(
        "ARF", schema, drift_detection_method=make_detector(det, **(detector_params or {})),
        disable_background_learner=True)


def stress_settings():
    """Most and least sensitive value of each detector's grid (Table 3)."""
    settings = {}
    for det in SELECTED_DETECTORS:
        param, values = SENSITIVITY_GRIDS[det]
        low, high = min(values), max(values)
        # a larger confidence/delta is more sensitive, a larger CUSUM lambda is less
        most, least = (low, high) if det == "CUSUM" else (high, low)
        settings[det] = (param, {"most sensitive": most, "least sensitive": least})
    return settings


# ====================================================================== running
def record(r, **info):
    """Keep the metrics of one run (the error signal is stored separately)."""
    learner = r["learner"]
    if isinstance(learner, DriftResetHT):
        resets = learner.resets
    else:
        resets = None
    n_resets = (len(resets) if resets is not None
                else arf_drift_count(learner) if info["group"].endswith("ensemble") else None)
    return info | {k: r[k] for k in ("accuracy", "kappa", "kappa_t", "windowed_accuracy",
                                     "runtime_s", "us_per_instance")} \
        | {"resets": resets, "n_resets": n_resets}


def run_all():
    print(f"Hardware: {hardware_info()}")
    warm_up_jvm()
    runs, errors = [], {}

    print("== (a) single model with detector-triggered reset")
    for s in ALL_STREAMS:
        for c in SINGLE:
            if c == "HT+Oracle" and s not in SYNTHETIC_STREAMS:
                continue
            r = run_prequential(s, single_learner(c, s), optimise=False)
            runs.append(record(r, group="single", stream=s, config=c))
            errors[f"{s}__{c}"] = r["errors"]
            print(f"  {s:15s} {c:15s} acc={r['accuracy']:6.2f}  resets={runs[-1]['n_resets']}"
                  f"  time={r['runtime_s']:5.1f}s")

    print("== (b) ARF configurations")
    for s in ALL_STREAMS:
        for c in ENSEMBLE:
            r = run_prequential(s, ensemble_learner(c), optimise=True)
            runs.append(record(r, group="ensemble", stream=s, config=c))
            print(f"  {s:15s} {c:20s} acc={r['accuracy']:6.2f}  tree resets={runs[-1]['n_resets']}"
                  f"  time={r['runtime_s']:5.1f}s")

    print("== (c) stress test: extreme detector settings")
    for det, (param, values) in stress_settings().items():
        for setting, v in values.items():
            for s in SYNTHETIC_STREAMS:
                info = {"stream": s, "detector": det, "setting": setting, "value": v}
                r = run_prequential(s, single_learner(f"HT+{det}", s, {param: v}), optimise=False)
                runs.append(record(r, group="stress-single", config=f"HT+{det}", **info))
                r = run_prequential(s, ensemble_learner(f"ARF+{det}", {param: v}), optimise=True)
                runs.append(record(r, group="stress-ensemble", config=f"ARF+{det}", **info))
                print(f"  {s:15s} {det:12s} {param}={v:<7g} HT+D acc={runs[-2]['accuracy']:6.2f} "
                      f"(resets {runs[-2]['n_resets']})  ARF+D acc={runs[-1]['accuracy']:6.2f} "
                      f"(tree resets {runs[-1]['n_resets']})")

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_FILE.write_text(json.dumps({"hardware": hardware_info(), "runs": runs}, indent=1))
    np.savez_compressed(SIGNALS_FILE, **errors)


def load_results():
    saved = json.loads(RUNS_FILE.read_text())
    return pd.DataFrame(saved["runs"]), dict(np.load(SIGNALS_FILE))


# ====================================================================== tables
def wide(df, group, value, configs):
    t = df[df.group == group].pivot(index="stream", columns="config", values=value)
    return t.reindex(index=ALL_STREAMS, columns=configs)


def with_rank(table, rank_columns):
    """Add an average-rank row (1 = best) over the streams, for the given columns."""
    t = table.copy()
    t.loc["Average rank"] = t[rank_columns].rank(axis=1, ascending=False).mean()
    return t.reset_index().rename(columns={"stream": "Stream"})


def main_tables(df):
    """Accuracy, kappa, worst window, runtime and resets of (a) and (b)."""
    out = {}
    df = df.assign(worst_window=df.windowed_accuracy.map(min))   # deepest drop over time
    real_configs_a = [c for c in SINGLE if c != "HT+Oracle"]
    for value, name in [("accuracy", "accuracy"), ("kappa", "kappa"),
                        ("worst_window", "worst_window")]:
        out[f"single_{name}"] = with_rank(wide(df, "single", value, SINGLE), real_configs_a)
        out[f"ensemble_{name}"] = with_rank(wide(df, "ensemble", value, ENSEMBLE), ENSEMBLE)
    resetting = {"single": [c for c in SINGLE if c.startswith("HT+")], "ensemble": ENSEMBLE}
    for group, configs in [("single", SINGLE), ("ensemble", ENSEMBLE)]:
        t = wide(df, group, "runtime_s", configs)
        t.loc["Mean"] = t.mean()
        out[f"{group}_runtime"] = t.reset_index().rename(columns={"stream": "Stream"})
        out[f"{group}_resets"] = wide(df, group, "n_resets", resetting[group]) \
            .reset_index().rename(columns={"stream": "Stream"})
    return out


def in_loop_detection(df):
    """Score the resets of HT+D (and the oracle) against the true drifts.

    In Part 3.2 the detector watched a HT that was never reset. Here it
    watches the tree that it resets itself, so the alarms can be different.
    """
    rows = []
    single = df[df.group == "single"]
    for c in [f"HT+{d}" for d in SELECTED_DETECTORS] + ["HT+Oracle"]:
        scores = []
        for s in SYNTHETIC_STREAMS:
            resets = single[(single.stream == s) & (single.config == c)].resets.iloc[0]
            scores.append(score_alarms(resets, s))
            rows.append({"Config": c, "Stream": s} | score_row(scores[-1]))
        rows.append({"Config": c, "Stream": "Pooled (12 drifts)"} | score_row(pool_scores(scores)))
    return pd.DataFrame(rows)


def score_row(sc):
    return {"Resets": sc["alarms"], "TP": sc["tp"], "FP": sc["fp"], "Missed": sc["fn"],
            "Precision": sc["precision"], "Recall": sc["recall"], "F1": sc["f1"],
            "Mean delay": sc["delay"]}


def relation_table(df):
    """Detection quality (Part 3.2) next to the accuracy gain it gives (Part 3.3)."""
    p32 = pd.read_csv(PART3_2_RESULTS)
    acc_a = wide(df, "single", "accuracy", SINGLE)
    acc_b = wide(df, "ensemble", "accuracy", ENSEMBLE)
    rows = []
    for det in SELECTED_DETECTORS:
        pooled = p32[(p32.Detector == det) & (p32.Stream == "Pooled (12 drifts)")].iloc[0]
        gain_a = acc_a[f"HT+{det}"] - acc_a["HT"]
        gain_b = acc_b[f"ARF+{det}"] - acc_b["ARF (no detection)"]
        rows.append({
            "Detector": det, "F1 (3.2)": pooled.F1, "Recall (3.2)": pooled.Recall,
            "False alarms (3.2)": pooled.FP, "Mean delay (3.2)": pooled["Mean delay"],
            "HT+D gain, synthetic": gain_a[SYNTHETIC_STREAMS].mean(),
            "HT+D gain, real": gain_a[["CovtypeNorm", "Airlines"]].mean(),
            "ARF+D gain, synthetic": gain_b[SYNTHETIC_STREAMS].mean(),
            "ARF+D gain, real": gain_b[["CovtypeNorm", "Airlines"]].mean(),
        })
    return pd.DataFrame(rows)


def per_stream_points(df):
    """One point per detector and synthetic stream: F1 (3.2) and accuracy gains."""
    p32 = pd.read_csv(PART3_2_RESULTS)
    acc_a = wide(df, "single", "accuracy", SINGLE)
    acc_b = wide(df, "ensemble", "accuracy", ENSEMBLE)
    rows = []
    for det in SELECTED_DETECTORS:
        for s in SYNTHETIC_STREAMS:
            m = p32[(p32.Detector == det) & (p32.Stream == s)].iloc[0]
            rows.append({"Detector": det, "Stream": s, "F1 (3.2)": m.F1, "FP (3.2)": m.FP,
                         "Missed (3.2)": m["Missed (FN)"],
                         "HT+D gain": acc_a.loc[s, f"HT+{det}"] - acc_a.loc[s, "HT"],
                         "ARF+D gain": acc_b.loc[s, f"ARF+{det}"] - acc_b.loc[s, "ARF (no detection)"]})
    return pd.DataFrame(rows)


def stress_table(df):
    """Mean accuracy over the synthetic streams for the extreme settings vs the default."""
    rows = []
    for det, (param, values) in stress_settings().items():
        default = detector_defaults(det)[param]
        settings = [("default", default)] + list(values.items())
        for setting, v in settings:
            if setting == "default":
                ht = df[(df.group == "single") & (df.config == f"HT+{det}")]
                arf = df[(df.group == "ensemble") & (df.config == f"ARF+{det}")]
            else:
                ht = df[(df.group == "stress-single") & (df.detector == det) & (df.setting == setting)]
                arf = df[(df.group == "stress-ensemble") & (df.detector == det) & (df.setting == setting)]
            ht = ht[ht.stream.isin(SYNTHETIC_STREAMS)]
            arf = arf[arf.stream.isin(SYNTHETIC_STREAMS)]
            loop = pool_scores([score_alarms(r.resets, r.stream) for r in ht.itertuples()])
            rows.append({"Detector": det, "Setting": f"{setting} ({param}={v:g})",
                         "HT+D resets": int(ht.n_resets.sum()), "HT+D false resets": loop["fp"],
                         "HT+D missed drifts": loop["fn"], "HT+D accuracy": ht.accuracy.mean(),
                         "ARF+D tree resets": int(arf.n_resets.sum()),
                         "ARF+D accuracy": arf.accuracy.mean()})
    t = pd.DataFrame(rows)
    for col in ("HT+D accuracy", "ARF+D accuracy"):
        base = t.groupby("Detector")[col].transform("first")      # the default row
        t[col.replace("accuracy", "change")] = t[col] - base
    return t


def windowed_table(df):
    sub = df[df.group.isin(["single", "ensemble"])]
    return pd.DataFrame(
        [[r.stream, r.config] + list(r.windowed_accuracy) for r in sub.itertuples()],
        columns=["Stream", "Config"] +
        [f"{(w + 1) * WINDOW_SIZE // 1000}k" for w in range(N_INSTANCES // WINDOW_SIZE)])


# ====================================================================== plots
SINGLE_STYLE = {
    "HT": {"color": CLASSIFIER_STYLE["HT"]["color"], "marker": "o", "ls": "-"},
    "HAT": {"color": CLASSIFIER_STYLE["HAT"]["color"], "marker": "s", "ls": "-"},
    "HT+Oracle": {"color": "#222222", "marker": "", "ls": "--"},
} | {f"HT+{d}": {"color": st["color"], "marker": st["marker"], "ls": "-"}
     for d, st in DETECTOR_STYLE.items()}

ENSEMBLE_STYLE = {
    "ARF (no detection)": {"color": "#9c9c9c", "marker": "o", "ls": "-"},
    "ARF (default)": {"color": CLASSIFIER_STYLE["ARF"]["color"], "marker": "v", "ls": "-"},
} | {f"ARF+{d}": {"color": st["color"], "marker": st["marker"], "ls": "-"}
     for d, st in DETECTOR_STYLE.items()}


def plot_windowed(df, group, configs, styles, title, filename):
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5))
    x = (np.arange(N_INSTANCES // WINDOW_SIZE) + 1) * WINDOW_SIZE
    for ax, s in zip(axes.flat, ALL_STREAMS):
        sub = df[(df.group == group) & (df.stream == s)]
        for c in configs:
            row = sub[sub.config == c]
            if row.empty:
                continue
            st = styles[c]
            ax.plot(x, row.windowed_accuracy.iloc[0], color=st["color"], marker=st["marker"],
                    ls=st["ls"], lw=1.4, markersize=3.5, label=c)
        mark_drifts(ax, s, label=False)
        ax.set_title(s, loc="left")
        ax.set_xlim(0, N_INSTANCES)
        ax.set_xlabel("instance (end of window)")
    for ax in axes[:, 0]:
        ax.set_ylabel("prequential accuracy (%)")
    legend_ax = axes.flat[-1]
    legend_ax.axis("off")
    handles, labels = axes.flat[2].get_legend_handles_labels()
    legend_ax.legend(handles + [plt.Line2D([], [], color="#555555", ls="--", lw=0.9)],
                     labels + ["true drift (synthetic)"], loc="center left")
    fig.suptitle(title, x=0.01, ha="left")
    fig.tight_layout()
    return save(fig, FIGURES_DIR / filename)


def plot_reset_overlay(df, errors):
    """Rolling accuracy of HT and HT+D, with the reset positions of every detector."""
    single = df[df.group == "single"]
    fig, axes = plt.subplots(2 * len(SYNTHETIC_STREAMS), 1, figsize=(10, 10), sharex=True,
                             gridspec_kw={"height_ratios": [1.8, 1.0] * len(SYNTHETIC_STREAMS)})
    t = np.arange(1, N_INSTANCES + 1)[::50]
    lanes = [f"HT+{d}" for d in SELECTED_DETECTORS] + ["HT+Oracle"]
    for k, s in enumerate(SYNTHETIC_STREAMS):
        ax_acc, ax_rs = axes[2 * k], axes[2 * k + 1]
        for c in ["HT"] + lanes:
            st = SINGLE_STYLE[c]
            acc = rolling_accuracy(errors[f"{s}__{c}"], 1_000)
            ax_acc.plot(t, acc[::50], color=st["color"], ls=st["ls"], lw=1.0, label=c)
        for d in load_drifts(s):
            for ax in (ax_acc, ax_rs):
                ax.axvspan(d["start"], d["end"] + 1_000, color=PALETTE[2], alpha=0.15, lw=0)
                ax.axvline(d["position"], color="#555555", ls="--", lw=0.8)
        for lane, c in enumerate(lanes):
            resets = single[(single.stream == s) & (single.config == c)].resets.iloc[0]
            y = len(lanes) - 1 - lane
            ax_rs.scatter(resets, [y] * len(resets), marker="|", s=120,
                          color=SINGLE_STYLE[c]["color"], linewidths=1.6)
        ax_rs.set_yticks(range(len(lanes)))
        ax_rs.set_yticklabels([c.replace("HT+", "") for c in lanes[::-1]], fontsize=8)
        ax_rs.set_ylim(-0.7, len(lanes) - 0.3)
        ax_rs.grid(False)
        ax_acc.set_ylabel("accuracy (%)")
        ax_acc.set_title(f"{s}: rolling accuracy (last 1,000) and tree resets", loc="left")
    axes[0].legend(loc="lower left", ncol=5, fontsize=8)
    axes[-1].set_xlim(0, N_INSTANCES)
    axes[-1].set_xlabel("instance (green = acceptance window of a true drift)")
    fig.tight_layout()
    return save(fig, FIGURES_DIR / "reset_overlay.png")


def plot_f1_vs_gain(points):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharex=True)
    for ax, col, title in [(axes[0], "HT+D gain", "(a) HT+D vs. plain HT"),
                           (axes[1], "ARF+D gain", "(b) ARF+D vs. ARF without detection")]:
        for det in SELECTED_DETECTORS:
            for k, s in enumerate(SYNTHETIC_STREAMS):
                p = points[(points.Detector == det) & (points.Stream == s)].iloc[0]
                ax.scatter(p["F1 (3.2)"], p[col], color=DETECTOR_STYLE[det]["color"],
                           marker="os^"[k], s=60, edgecolor="white", linewidth=1,
                           label=f"{det}" if k == 0 else None)
                ax.annotate(s.split("_")[0], (p["F1 (3.2)"], p[col]), xytext=(5, 2),
                            textcoords="offset points", fontsize=7.5)
        ax.axhline(0, color="#555555", lw=0.8)
        ax.set_title(title, loc="left")
        ax.set_xlabel("detection F1 in Part 3.2 (per stream)")
    axes[0].set_ylabel("accuracy gain (points)")
    axes[1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.suptitle("Detection F1 vs. accuracy gain on the synthetic streams "
                 "(marker: o = S1, square = S2, triangle = S3)", x=0.01, ha="left")
    fig.tight_layout()
    return save(fig, FIGURES_DIR / "f1_vs_gain.png")


# ====================================================================== main
def analyse():
    df, errors = load_results()
    for name, table in main_tables(df).items():
        fmt = "%.0f" if name.endswith("resets") else "%.2f"
        print(save_table(table, TABLES_DIR / name, float_fmt=fmt), "\n")
    print(save_table(in_loop_detection(df), TABLES_DIR / "in_loop_detection", float_fmt="%.3f"), "\n")
    print(save_table(relation_table(df), TABLES_DIR / "detection_vs_gain", float_fmt="%.3f"), "\n")
    points = per_stream_points(df)
    print(save_table(points, TABLES_DIR / "detection_vs_gain_per_stream", float_fmt="%.3f"), "\n")
    print(save_table(stress_table(df), TABLES_DIR / "stress_test", float_fmt="%.2f"), "\n")
    save_table(windowed_table(df), TABLES_DIR / "windowed_accuracy", float_fmt="%.1f")

    figs = [
        plot_windowed(df, "single", SINGLE, SINGLE_STYLE,
                      "(a) Single model: prequential accuracy per window of 5,000 instances",
                      "single_windowed.png"),
        plot_windowed(df, "ensemble", ENSEMBLE, ENSEMBLE_STYLE,
                      "(b) ARF configurations: prequential accuracy per window of 5,000 instances",
                      "ensemble_windowed.png"),
        plot_reset_overlay(df, errors),
        plot_f1_vs_gain(points),
    ]
    print("Figures:", *[f.name for f in figs], sep="\n  ")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--skip-run", action="store_true",
                        help="only make tables and plots from the saved results")
    args = parser.parse_args()
    config.ensure_dirs()
    if not args.skip_run:
        run_all()
    analyse()


if __name__ == "__main__":
    main()
