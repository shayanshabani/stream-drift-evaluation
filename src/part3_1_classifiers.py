# CS533 Information Retrieval Systems, Fall 2026, Assignment No. 3
# Mohammadshayan Shabani (22601496), m.shabani@bilkent.edu.tr

"""Part 3.1: evaluate the five classifiers on the five streams.

For every classifier-stream pair (prequential, N = 100,000):
  - accuracy, kappa, kappa_t (tables + average ranks)
  - accuracy in 20 windows of 5,000 instances (one plot per stream)
  - drop and recovery after every true drift (synthetic streams)
  - runtime (total and per instance) and the accuracy-runtime trade-off

The runs are done one at a time with the same loop (prequential_evaluation),
so the runtimes are comparable. Raw results are saved to data/cache, so the
tables and plots can be made again without running everything:

Run:  python src/part3_1_classifiers.py             # run + analyse
      python src/part3_1_classifiers.py --skip-run  # analyse saved results only
"""

import argparse
import json

import numpy as np
from matplotlib.ticker import NullFormatter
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
from evaluation import (
    majority_accuracy,
    no_change_accuracy,
    rolling_accuracy,
    run_prequential,
    warm_up_jvm,
)
from methods import CLASSIFIER_NAMES, make_classifier
from plotting import CLASSIFIER_STYLE, mark_drifts, plt, save
from streams import load_drifts
from utils import hardware_info, save_table

TABLES_DIR, FIGURES_DIR = part_dirs("part3_1")
CACHE_DIR = DATA_DIR / "cache"
METRICS_FILE = CACHE_DIR / "part3_1_metrics.json"
SIGNALS_FILE = CACHE_DIR / "part3_1_signals.npz"

ROLLING_WIDTH = 1_000     # window of the fine-grained accuracy used for drops
DROP_SEARCH = 10_000      # look for the lowest accuracy in this many instances after a drift
RECOVERY_TOLERANCE = 2.0  # recovered = back within 2 points of the normal level


# running
def run_all():
    """Run every classifier on every stream, one at a time, and save raw results."""
    print(f"Hardware: {hardware_info()}")
    warm_up_jvm()
    metrics, signals = [], {}
    for stream_name in ALL_STREAMS:
        for clf in CLASSIFIER_NAMES:
            r = run_prequential(stream_name, lambda schema: make_classifier(clf, schema))
            print(f"  {stream_name:15s} {clf:4s} acc={r['accuracy']:6.2f}  "
                  f"kappa={r['kappa']:6.2f}  kappa_t={r['kappa_t']:7.2f}  "
                  f"time={r['runtime_s']:6.1f}s")
            metrics.append({k: r[k] for k in ("accuracy", "kappa", "kappa_t",
                                              "windowed_accuracy", "runtime_s",
                                              "cpu_s", "us_per_instance")}
                           | {"stream": stream_name, "classifier": clf})
            signals[f"errors__{stream_name}__{clf}"] = r["errors"]
        signals[f"y__{stream_name}"] = r["y_true"]

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_FILE.write_text(json.dumps({"hardware": hardware_info(),
                                        "runs": metrics}, indent=1))
    np.savez_compressed(SIGNALS_FILE, **signals)


def load_results():
    saved = json.loads(METRICS_FILE.read_text())
    return pd.DataFrame(saved["runs"]), dict(np.load(SIGNALS_FILE)), saved["hardware"]


# tables
def wide(df, value):
    """Rows = streams, columns = classifiers."""
    return df.pivot(index="stream", columns="classifier", values=value) \
             .loc[ALL_STREAMS, CLASSIFIER_NAMES]


def ranks(table):
    """Rank of each classifier on each stream (1 = best, ties share the mean rank)."""
    return table.rank(axis=1, ascending=False)


def effectiveness_tables(df):
    """One table per metric (streams x classifiers) with an average-rank row."""
    out = {}
    for metric, title in [("accuracy", "Accuracy (%)"), ("kappa", "Kappa (%)"),
                          ("kappa_t", "Kappa_t (%)")]:
        t = wide(df, metric)
        t.loc["Average rank"] = ranks(t).mean()
        out[metric] = t.reset_index().rename(columns={"stream": title})
    return out


def rank_summary(df):
    rows = {metric: ranks(wide(df, metric)).mean()
            for metric in ("accuracy", "kappa", "kappa_t")}
    summary = pd.DataFrame(rows).rename(columns={
        "accuracy": "Avg. rank (accuracy)", "kappa": "Avg. rank (kappa)",
        "kappa_t": "Avg. rank (kappa_t)"})
    summary["Mean accuracy (%)"] = wide(df, "accuracy").mean()
    return summary.sort_values("Avg. rank (accuracy)").reset_index() \
                  .rename(columns={"classifier": "Classifier"})


def baseline_table(df, signals):
    """No-Change and majority-class accuracy of every stream + cases with kappa_t < 0."""
    rows = []
    for s in ALL_STREAMS:
        y = signals[f"y__{s}"]
        kt = wide(df, "kappa_t").loc[s]
        rows.append({"Stream": s,
                     "No-Change acc. (%)": no_change_accuracy(y),
                     "Majority-class acc. (%)": majority_accuracy(y),
                     "Best classifier acc. (%)": wide(df, "accuracy").loc[s].max(),
                     "Classifiers with kappa_t < 0": ", ".join(kt[kt < 0].index) or "-"})
    return pd.DataFrame(rows)


def runtime_table(df):
    total, per_inst = wide(df, "runtime_s"), wide(df, "us_per_instance")
    t = pd.DataFrame(index=total.index)
    for clf in CLASSIFIER_NAMES:
        t[f"{clf} total (s)"] = total[clf]
        t[f"{clf} (us/inst.)"] = per_inst[clf]
    t.loc["Mean"] = t.mean()
    return t.reset_index().rename(columns={"stream": "Stream"})


def pareto_front(points):
    """Names of the points that no other point beats in both accuracy and speed."""
    front = []
    for name, (acc, us) in points.items():
        dominated = any(a >= acc and u <= us and (a > acc or u < us)
                        for other, (a, u) in points.items() if other != name)
        if not dominated:
            front.append(name)
    return front


def tradeoff_table(df):
    rows = []
    for s in ALL_STREAMS:
        acc, us = wide(df, "accuracy").loc[s], wide(df, "us_per_instance").loc[s]
        fastest, best = us.idxmin(), acc.idxmax()
        front = pareto_front({c: (acc[c], us[c]) for c in CLASSIFIER_NAMES})
        rows.append({"Stream": s,
                     "Fastest": f"{fastest} ({acc[fastest]:.2f}%, {us[fastest]:.1f} us)",
                     "Most accurate": f"{best} ({acc[best]:.2f}%, {us[best]:.1f} us)",
                     "Accuracy gain (points)": acc[best] - acc[fastest],
                     "Slow-down (x)": us[best] / us[fastest],
                     "Pareto-optimal": ", ".join(sorted(front, key=lambda c: us[c]))})
    return pd.DataFrame(rows)


# drifts
def drift_response(errors, drift, next_start):
    """Drop depth and recovery time of one classifier after one drift.

    pre      = accuracy on the 5,000 instances before the drift starts
    lowest   = lowest 1,000-instance rolling accuracy in the 10,000 instances
               after the drift start
    drop     = pre - lowest
    recovery = instances from the drift start until the rolling accuracy is
               back to the normal level, i.e. within 2 points of
               min(pre, accuracy on the last 5,000 instances of the new concept).
               NaN if this does not happen before the next drift.
    """
    start = drift["start"]
    roll = rolling_accuracy(errors, ROLLING_WIDTH)
    pre = 100 * (1 - errors[start - WINDOW_SIZE:start].mean())
    steady = 100 * (1 - errors[next_start - WINDOW_SIZE:next_start].mean())

    search_end = min(start + DROP_SEARCH, next_start)
    t_low = start + int(np.argmin(roll[start:search_end]))
    target = min(pre, steady) - RECOVERY_TOLERANCE
    back = np.nonzero(roll[t_low:next_start] >= target)[0]
    recovery = t_low + back[0] - start if len(back) else np.nan
    return {"pre": pre, "lowest": roll[t_low], "drop": pre - roll[t_low],
            "recovery": recovery}


def drift_tables(signals):
    rows = []
    for s in SYNTHETIC_STREAMS:
        drifts = load_drifts(s)
        next_starts = [d["start"] for d in drifts[1:]] + [N_INSTANCES]
        for i, (d, nxt) in enumerate(zip(drifts, next_starts), start=1):
            for clf in CLASSIFIER_NAMES:
                r = drift_response(signals[f"errors__{s}__{clf}"], d, nxt)
                rows.append({"Stream": s, "Drift": f"{i} ({d['type']}@{d['position'] // 1000}k)",
                             "Classifier": clf, "Acc. before (%)": r["pre"],
                             "Lowest acc. (%)": r["lowest"], "Drop (points)": r["drop"],
                             "Recovery (instances)": r["recovery"]})
    detail = pd.DataFrame(rows)

    summary = detail.groupby(["Stream", "Classifier"], sort=False).agg(
        mean_drop=("Drop (points)", "mean"),
        max_drop=("Drop (points)", "max"),
        mean_recovery=("Recovery (instances)", "mean"),
        not_recovered=("Recovery (instances)", lambda x: int(x.isna().sum())),
    ).reset_index().rename(columns={
        "mean_drop": "Mean drop (points)", "max_drop": "Max drop (points)",
        "mean_recovery": "Mean recovery (instances)",
        "not_recovered": "Drifts not recovered"})
    return detail, summary


# plots
def plot_windowed(df, stream_name, ax):
    x = (np.arange(N_INSTANCES // WINDOW_SIZE) + 1) * WINDOW_SIZE   # window ends
    for clf in CLASSIFIER_NAMES:
        acc = df[(df.stream == stream_name) & (df.classifier == clf)] \
            .windowed_accuracy.iloc[0]
        ax.plot(x, acc, label=clf, **CLASSIFIER_STYLE[clf])
    mark_drifts(ax, stream_name)
    ax.set_xlim(0, N_INSTANCES)
    ax.set_xlabel("instance (end of each 5,000-instance window)")
    ax.set_ylabel("prequential accuracy (%)")


def plot_all_windowed(df):
    paths = []
    for i, s in enumerate(ALL_STREAMS, start=1):
        fig, ax = plt.subplots(figsize=(7, 3.4))
        plot_windowed(df, s, ax)
        ax.set_title(f"Prequential accuracy per window of {WINDOW_SIZE:,} instances: {s}",
                     loc="left")
        ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
        paths.append(save(fig, FIGURES_DIR / f"prequential_{i}_{s}.png"))
    return paths


def plot_rolling(signals):
    """Fine-grained (1,000-instance rolling) accuracy around the drifts."""
    fig, axes = plt.subplots(len(SYNTHETIC_STREAMS), 1, figsize=(8, 7.5), sharex=True)
    for ax, s in zip(axes, SYNTHETIC_STREAMS):
        for clf in CLASSIFIER_NAMES:
            roll = rolling_accuracy(signals[f"errors__{s}__{clf}"], ROLLING_WIDTH)
            ax.plot(np.arange(1, N_INSTANCES + 1)[::50], roll[::50], label=clf,
                    color=CLASSIFIER_STYLE[clf]["color"], lw=1.0)
        mark_drifts(ax, s, label=(s == SYNTHETIC_STREAMS[0]))
        ax.set_title(s, loc="left")
        ax.set_ylabel("accuracy (%)")
    axes[-1].set_xlim(0, N_INSTANCES)
    axes[-1].set_xlabel("instance")
    axes[0].legend(loc="center left", bbox_to_anchor=(1.0, 0.0))
    fig.suptitle(f"Rolling accuracy over the last {ROLLING_WIDTH:,} instances "
                 "(synthetic streams)", x=0.01, ha="left")
    fig.tight_layout()
    return save(fig, FIGURES_DIR / "rolling_accuracy_synthetic.png")


def plot_tradeoff(df):
    fig, axes = plt.subplots(1, len(ALL_STREAMS), figsize=(14, 3.3))
    for ax, s in zip(axes, ALL_STREAMS):
        acc, us = wide(df, "accuracy").loc[s], wide(df, "us_per_instance").loc[s]
        front = sorted(pareto_front({c: (acc[c], us[c]) for c in CLASSIFIER_NAMES}),
                       key=lambda c: us[c])
        ax.plot(us[front], acc[front], color="#9c9c9c", lw=1, ls=":", zorder=1,
                label="Pareto front")
        for clf in CLASSIFIER_NAMES:
            st = CLASSIFIER_STYLE[clf]
            ax.scatter(us[clf], acc[clf], s=50, color=st["color"], marker=st["marker"],
                       edgecolor="white", linewidth=1, zorder=2, label=clf)
            offset = (4, -10) if clf in ("ARF", "KNN") else (4, 4)  # avoid label overlaps
            ax.annotate(clf, (us[clf], acc[clf]), xytext=offset,
                        textcoords="offset points", fontsize=7.5)
        ax.set_xscale("log")
        ax.set_xlim(3, 1_000)                 # same range in every panel
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_title(s, loc="left")
        ax.set_xlabel("runtime per instance (us, log scale)")
        ax.margins(y=0.15)
    axes[0].set_ylabel("accuracy (%)")
    axes[-1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.suptitle("Accuracy vs. runtime per instance", x=0.01, ha="left")
    fig.tight_layout()
    return save(fig, FIGURES_DIR / "tradeoff.png")


# main
def analyse():
    df, signals, hardware = load_results()
    out = TABLES_DIR

    for metric, table in effectiveness_tables(df).items():
        print(save_table(table, out / metric, float_fmt="%.2f"), "\n")
    print(save_table(rank_summary(df), out / "rank_summary", float_fmt="%.2f"), "\n")
    print(save_table(baseline_table(df, signals), out / "kappa_t_baselines",
                     float_fmt="%.2f"), "\n")
    print(save_table(runtime_table(df), out / "runtime", float_fmt="%.2f"), "\n")
    print(save_table(tradeoff_table(df), out / "tradeoff", float_fmt="%.2f"), "\n")

    detail, summary = drift_tables(signals)
    save_table(detail, out / "drift_response_detail", float_fmt="%.1f")
    print(save_table(summary, out / "drift_response", float_fmt="%.1f"), "\n")

    win = pd.DataFrame([[r.stream, r.classifier] + r.windowed_accuracy
                        for r in df.itertuples()],
                       columns=["Stream", "Classifier"] +
                       [f"{(w + 1) * WINDOW_SIZE // 1000}k" for w in range(N_INSTANCES // WINDOW_SIZE)])
    save_table(win, out / "windowed_accuracy", float_fmt="%.1f")
    (out / "hardware.txt").write_text(hardware + "\n")

    figs = plot_all_windowed(df) + [plot_rolling(signals), plot_tradeoff(df)]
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
