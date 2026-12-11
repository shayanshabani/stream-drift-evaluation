# CS533 Information Retrieval Systems, Fall 2026, Assignment No. 3
# Mohammadshayan Shabani (22601496), m.shabani@bilkent.edu.tr

"""Part 3.2: evaluate the three drift detectors on the synthetic streams.

Protocol: a HoeffdingTree (defaults, never reset) runs prequentially on each
synthetic stream; its 0/1 error signal (None = class 0) is fed to every
detector, so all detectors see exactly the same input. Alarms are scored with
EvaluateDriftDetector(max_delay=1000).

Outputs (report/part3_2/):
  - main table: alarms, TP, FP, FN, precision, recall, F1, delay per
    detector and stream, plus the totals pooled over the 3 streams (12 drifts)
  - per-drift table (with drift severity) and delays for abrupt vs gradual drifts
  - drifts missed by all detectors / false alarms raised by all detectors
  - timeline plot of the alarms and the acceptance windows
  - sensitivity analysis over the parameter grids of Table 3

Run:  python src/part3_2_detectors.py
"""

import json

import numpy as np
import pandas as pd
from matplotlib.ticker import NullFormatter

import config
from config import MAX_DETECTION_DELAY, N_INSTANCES, SYNTHETIC_STREAMS, part_dirs
from detection import (
    false_alarm_positions,
    hoeffding_error_signal,
    per_drift_detections,
    pool_scores,
    run_detector,
    score_alarms,
)
from evaluation import rolling_accuracy
from methods import (
    DETECTOR_FAMILIES,
    SELECTED_DETECTORS,
    SENSITIVITY_GRIDS,
    detector_defaults,
    make_detector,
)
from plotting import DETECTOR_STYLE, PALETTE, plt, save
from streams import load_drifts
from utils import save_table

TABLES_DIR, FIGURES_DIR = part_dirs("part3_2")
ERROR_WINDOW = 1_000      # rolling window for plotting the HT error rate
SEVERITY_WINDOW = 2_000   # HT error before the drift start vs after the drift end
SHARED_TOLERANCE = 1_000  # false alarms of different detectors this close count as "the same"


def short(stream_name):
    return stream_name.split("_")[0]          # "S1_AGR_Abrupt" -> "S1"


def metric_row(scores):
    return {"Alarms": scores["alarms"], "TP": scores["tp"], "FP": scores["fp"],
            "Missed (FN)": scores["fn"], "Precision": scores["precision"],
            "Recall": scores["recall"], "F1": scores["f1"],
            "Mean delay": scores["delay"]}


# ====================================================================== default settings
def evaluate_defaults(signals):
    """Alarms of every detector (default settings) on every stream."""
    return {det: {s: run_detector(make_detector(det), signals[s]) for s in SYNTHETIC_STREAMS}
            for det in SELECTED_DETECTORS}


def main_table(alarms):
    rows = []
    for det in SELECTED_DETECTORS:
        scores = [score_alarms(alarms[det][s], s) for s in SYNTHETIC_STREAMS]
        for s, sc in zip(SYNTHETIC_STREAMS, scores):
            rows.append({"Detector": det, "Stream": s} | metric_row(sc))
        rows.append({"Detector": det, "Stream": "Pooled (12 drifts)"}
                    | metric_row(pool_scores(scores)))
    return pd.DataFrame(rows)


def drift_severity(errors, drift):
    """HT error rate (%) just before the drift starts and just after it ends."""
    before = 100 * errors[drift["start"] - SEVERITY_WINDOW:drift["start"]].mean()
    after = 100 * errors[drift["end"]:drift["end"] + SEVERITY_WINDOW].mean()
    return before, after


def per_drift_table(signals, alarms):
    """One row per true drift: its severity and what each detector did."""
    rows = []
    for s in SYNTHETIC_STREAMS:
        detections = {det: per_drift_detections(alarms[det][s], s) for det in SELECTED_DETECTORS}
        for i, d in enumerate(load_drifts(s)):
            before, after = drift_severity(signals[s], d)
            row = {"Stream": short(s), "Drift": f"{d['type']}@{d['position'] // 1000}k",
                   "Acceptance window": f"[{d['start']:,}, {d['end'] + MAX_DETECTION_DELAY:,}]",
                   "HT error before (%)": before, "HT error after (%)": after,
                   "Increase (points)": after - before}
            for det in SELECTED_DETECTORS:
                r = detections[det][i]
                row[f"{det} delay"] = (f"{r['delay_from_start']:.0f} ({r['alarms_in_window']} al.)"
                                       if r["detected"] else "missed")
            rows.append(row)
    return pd.DataFrame(rows)


def delay_by_type_table(alarms):
    """Recall and delays of each detector, separately for abrupt and gradual drifts."""
    rows = []
    for det in SELECTED_DETECTORS:
        found = [r for s in SYNTHETIC_STREAMS for r in per_drift_detections(alarms[det][s], s)]
        for kind in ("abrupt", "gradual"):
            group = [r for r in found if r["type"] == kind]
            hits = [r for r in group if r["detected"]]
            rows.append({
                "Detector": det, "Drift type": kind, "Drifts": len(group),
                "Detected": len(hits), "Recall": len(hits) / len(group),
                "Mean delay from start": np.mean([r["delay_from_start"] for r in hits]),
                "Mean delay from centre": np.mean([r["delay_from_centre"] for r in hits]),
                "Min delay from start": min(r["delay_from_start"] for r in hits),
                "Max delay from start": max(r["delay_from_start"] for r in hits),
            })
    return pd.DataFrame(rows)


def shared_events(alarms):
    """Drifts missed by every detector and false alarms raised by every detector."""
    missed, shared_fp = [], []
    for s in SYNTHETIC_STREAMS:
        detections = {det: per_drift_detections(alarms[det][s], s) for det in SELECTED_DETECTORS}
        for i, d in enumerate(load_drifts(s)):
            if not any(detections[det][i]["detected"] for det in SELECTED_DETECTORS):
                missed.append({"stream": s, "position": d["position"], "kind": "missed drift"})

        fps = {det: false_alarm_positions(alarms[det][s], s) for det in SELECTED_DETECTORS}
        first, others = SELECTED_DETECTORS[0], SELECTED_DETECTORS[1:]
        for a in fps[first]:
            close = {det: [b for b in fps[det] if abs(b - a) <= SHARED_TOLERANCE] for det in others}
            if all(close.values()):
                positions = [a] + [b for det in others for b in close[det]]
                shared_fp.append({"stream": s, "position": int(np.median(positions)),
                                  "kind": "false alarm of all detectors"})
    return missed + shared_fp


# ====================================================================== sensitivity
def sensitivity_analysis(signals):
    """Repeat the scoring for every value of the main parameter (Table 3)."""
    pooled, detail = [], []
    for det in SELECTED_DETECTORS:
        param, values = SENSITIVITY_GRIDS[det]
        default = detector_defaults(det)[param]
        for v in values:
            scores = []
            for s in SYNTHETIC_STREAMS:
                sc = score_alarms(run_detector(make_detector(det, **{param: v}), signals[s]), s)
                scores.append(sc)
                detail.append({"Detector": det, "Parameter": param, "Value": v,
                               "Stream": s} | metric_row(sc))
            pooled.append({"Detector": det, "Parameter": param, "Value": v,
                           "Default": "yes" if np.isclose(v, default) else ""}
                          | metric_row(pool_scores(scores)))
    return pd.DataFrame(pooled), pd.DataFrame(detail)


def values_as_text(df):
    """Write parameter values like 1e-06 instead of 0.000 in the saved tables."""
    out = df.copy()
    out["Value"] = out["Value"].map(lambda v: f"{v:g}")
    return out


# ====================================================================== plots
def plot_timeline(signals, alarms):
    """Per stream: HT error rate on top, alarms of each detector below."""
    fig, axes = plt.subplots(2 * len(SYNTHETIC_STREAMS), 1, figsize=(10, 10), sharex=True,
                             gridspec_kw={"height_ratios": [1.6, 1.0] * len(SYNTHETIC_STREAMS)})
    for k, s in enumerate(SYNTHETIC_STREAMS):
        ax_err, ax_al = axes[2 * k], axes[2 * k + 1]
        error = 100 - rolling_accuracy(signals[s], ERROR_WINDOW)
        ax_err.plot(np.arange(1, N_INSTANCES + 1), error, color="#555555", lw=0.8,
                    label=f"HT error rate (last {ERROR_WINDOW:,})")
        ax_err.set_ylabel("error (%)")
        ax_err.set_title(s, loc="left")

        for d in load_drifts(s):
            for ax in (ax_err, ax_al):
                ax.axvspan(d["start"], d["end"] + MAX_DETECTION_DELAY, color=PALETTE[2],
                           alpha=0.15, lw=0)
                ax.axvline(d["position"], color="#555555", ls="--", lw=0.8)

        for lane, det in enumerate(SELECTED_DETECTORS):
            st = DETECTOR_STYLE[det]
            fps = set(false_alarm_positions(alarms[det][s], s))
            correct = [a for a in alarms[det][s] if a not in fps]
            y = len(SELECTED_DETECTORS) - 1 - lane
            ax_al.scatter(correct, [y] * len(correct), marker="|", s=140, color=st["color"],
                          linewidths=1.6)
            ax_al.scatter(sorted(fps), [y] * len(fps), marker="x", s=36, color=st["color"],
                          linewidths=1.4)
        ax_al.set_yticks(range(len(SELECTED_DETECTORS)))
        ax_al.set_yticklabels(SELECTED_DETECTORS[::-1])
        ax_al.set_ylim(-0.7, len(SELECTED_DETECTORS) - 0.3)
        ax_al.grid(False)

    # one legend for the whole figure
    handles = [
        plt.Line2D([], [], color="#555555", lw=0.8, label=f"HT error rate (last {ERROR_WINDOW:,} inst.)"),
        plt.Rectangle((0, 0), 1, 1, color=PALETTE[2], alpha=0.25,
                      label=f"acceptance window [start, end + {MAX_DETECTION_DELAY:,}]"),
        plt.Line2D([], [], color="#555555", ls="--", lw=0.8, label="drift centre"),
        plt.Line2D([], [], color="#333333", marker="|", ls="", markersize=10, label="correct alarm"),
        plt.Line2D([], [], color="#333333", marker="x", ls="", label="false alarm"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.01),
               fontsize=8)
    axes[-1].set_xlim(0, N_INSTANCES)
    axes[-1].set_xlabel("instance")
    fig.suptitle("Alarms of the three detectors (default settings) on the HT error signal",
                 x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return save(fig, FIGURES_DIR / "alarm_timeline.png")


def plot_shared_events(signals, alarms, events):
    """Error signal around the drifts missed by all and the false alarms raised by all."""
    if not events:
        return None
    fig, axes = plt.subplots(1, len(events), figsize=(4.2 * len(events), 3.2), squeeze=False)
    for ax, ev in zip(axes[0], events):
        s, p = ev["stream"], ev["position"]
        lo, hi = max(0, p - 6_000), min(N_INSTANCES, p + 6_000)
        x = np.arange(lo + 1, hi + 1)
        for width, color, lw in [(500, "#9c9c9c", 0.8), (2_000, "#333333", 1.4)]:
            err = 100 - rolling_accuracy(signals[s], width)
            ax.plot(x, err[lo:hi], color=color, lw=lw, label=f"HT error (last {width:,})")
        for d in load_drifts(s):
            ax.axvspan(d["start"], d["end"] + MAX_DETECTION_DELAY, color=PALETTE[2],
                       alpha=0.15, lw=0)
        for d in load_drifts(s):
            ax.axvline(d["position"], color="#555555", ls="--", lw=0.9)
        ax.set_xlim(lo, hi)
        y_low, y_high = ax.get_ylim()
        step = (y_high - y_low) * 0.07                    # one height per detector
        for lane, det in enumerate(SELECTED_DETECTORS):
            near = [a for a in alarms[det][s] if lo <= a <= hi]
            ax.scatter(near, [y_high + lane * step] * len(near), marker="v", s=40,
                       color=DETECTOR_STYLE[det]["color"], label=det, clip_on=False, zorder=3)
        ax.set_ylim(y_low, y_high + len(SELECTED_DETECTORS) * step)
        ax.set_title(f"{short(s)}: {ev['kind']} at ~{p:,}", loc="left")
        ax.set_xlabel("instance")
    axes[0][0].set_ylabel("HT error rate (%)")
    axes[0][-1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8)
    fig.tight_layout()
    return save(fig, FIGURES_DIR / "shared_events.png")


def plot_sensitivity(pooled, detail):
    """Row 1: pooled precision / recall / F1; row 2: mean delay; row 3: F1 per stream."""
    fig, axes = plt.subplots(3, len(SELECTED_DETECTORS), figsize=(12, 8.5), sharey="row")
    metric_style = {"Precision": (PALETTE[0], "o"), "Recall": (PALETTE[1], "s"),
                    "F1": ("#222222", "D")}
    for col, det in enumerate(SELECTED_DETECTORS):
        param, _ = SENSITIVITY_GRIDS[det]
        default = detector_defaults(det)[param]
        p = pooled[pooled.Detector == det]
        top, mid, bottom = axes[0][col], axes[1][col], axes[2][col]

        for m, (color, marker) in metric_style.items():
            top.plot(p.Value, p[m], color=color, marker=marker, label=m,
                     lw=2.2 if m == "F1" else 1.4)
        mid.plot(p.Value, p["Mean delay"], color=DETECTOR_STYLE[det]["color"], marker="o")
        for k, s in enumerate(SYNTHETIC_STREAMS):
            d = detail[(detail.Detector == det) & (detail.Stream == s)]
            bottom.plot(d.Value, d.F1, color=PALETTE[k], marker="os^"[k], label=short(s) + s[2:])

        more_sensitive = "smaller" if det == "CUSUM" else "larger"
        for ax in (top, mid, bottom):
            ax.axvline(default, color="#9c9c9c", ls=":", lw=1.2)
            if det != "CUSUM":
                ax.set_xscale("log")
                ax.xaxis.set_minor_formatter(NullFormatter())
        top.set_title(f"{det} ({DETECTOR_FAMILIES[det][0]})\n"
                      f"{more_sensitive} {param} = more sensitive", loc="left", fontsize=9)
        bottom.set_xlabel(param + ("" if det == "CUSUM" else " (log scale)"))
        top.set_ylim(-0.03, 1.05)
        bottom.set_ylim(-0.03, 1.05)

    axes[0][0].set_ylabel("pooled score (12 drifts)")
    axes[1][0].set_ylabel("mean delay (instances)")
    axes[2][0].set_ylabel("F1 per stream")
    axes[0][-1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    axes[2][-1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.suptitle("Sensitivity analysis (Table 3 grids, other parameters at default; "
                 "dotted line = default value)", x=0.01, ha="left")
    fig.tight_layout()
    return save(fig, FIGURES_DIR / "sensitivity.png")


# ====================================================================== main
def main():
    config.ensure_dirs()
    print("== HoeffdingTree error signals")
    signals = {}
    for s in SYNTHETIC_STREAMS:
        signals[s] = hoeffding_error_signal(s)
        print(f"  {s}: HT accuracy {100 * (1 - signals[s].mean()):.2f}%")

    print("\n== Detectors with default settings")
    alarms = evaluate_defaults(signals)
    (TABLES_DIR / "alarms.json").write_text(json.dumps(alarms, indent=1))
    print(save_table(main_table(alarms), TABLES_DIR / "detection_results", float_fmt="%.3f"), "\n")
    print(save_table(per_drift_table(signals, alarms), TABLES_DIR / "per_drift", float_fmt="%.1f"), "\n")
    print(save_table(delay_by_type_table(alarms), TABLES_DIR / "delay_by_drift_type",
                     float_fmt="%.2f"), "\n")

    events = shared_events(alarms)
    events_table = pd.DataFrame([{"Stream": e["stream"], "Position": e["position"],
                                  "Event": e["kind"]} for e in events])
    print(save_table(events_table, TABLES_DIR / "shared_events"), "\n")

    print("== Sensitivity analysis")
    pooled, detail = sensitivity_analysis(signals)
    print(save_table(values_as_text(pooled), TABLES_DIR / "sensitivity_pooled",
                     float_fmt="%.3f"), "\n")
    save_table(values_as_text(detail), TABLES_DIR / "sensitivity_per_stream", float_fmt="%.3f")

    figs = [plot_timeline(signals, alarms), plot_shared_events(signals, alarms, events),
            plot_sensitivity(pooled, detail)]
    print("Figures:", *[f.name for f in figs if f], sep="\n  ")


if __name__ == "__main__":
    main()
