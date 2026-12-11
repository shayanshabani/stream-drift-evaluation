# stream-drift-evaluation

Quantitative analysis of stability-plasticity trade-offs, detection delay, and detector-driven adaptation in non-stationary data streams.

- **Course:** CS533 Information Retrieval Systems, Fall 2026
- **Assignment:** No. 3 – Concept Drift Detection and Adaptation in Evolving Data Streams
- **Student:** Mohammadshayan Shabani (22601496)
- **Email:** m.shabani@bilkent.edu.tr

The full report is `report/report.pdf` (LaTeX source: `report/report.tex`).

## Repository structure

```
src/
  main.py                 runs all parts in order with one command
  config.py               shared settings (paths, N, drift positions, seeds, window size)
  streams.py              builds, saves and loads the 5 streams
  methods.py              the 5 classifiers, the 9 detectors and the reset wrapper (DriftResetHT)
  detection.py            error signal, running a detector, scoring alarms
  evaluation.py           prequential evaluation of one learner (metrics, runtime, errors)
  plotting.py             common plot style (one colour per method, drift marks)
  utils.py                small helpers (saving tables, hardware info)
  part1_streams.py        Part 1: generate the synthetic streams, stream properties
  part2_methods.py        Part 2: settings tables, smoke test, detector screening
  part3_1_classifiers.py  Part 3.1: 5 classifiers on 5 streams (accuracy, kappa, runtime)
  part3_2_detectors.py    Part 3.2: drift detectors on the synthetic streams, sensitivity
  part3_3_adaptation.py   Part 3.3: detectors inside HT (reset wrapper) and ARF
env/
  requirements.txt        pinned Python packages
report/
  report.tex, report.pdf  the final report
  part1/ ... part3_3/     notes (README.md), tables/ and figures/ of each part
data/                     datasets, generated ARFF files and cached raw results
                          (not in git, created again by the code)
```

Each part script writes its tables (`.csv` and `.md`) to `report/<part>/tables/`
and its figures (`.png`) to `report/<part>/figures/`.

## Setup

1. Install Java JDK 17 (CapyMOA runs MOA inside a Java virtual machine):
   ```bash
   sudo apt install openjdk-17-jdk-headless   # Ubuntu
   java -version                              # should report 17
   ```
   If `java` is not found, set `JAVA_HOME`.
2. Create a Python 3.12 environment and install the pinned packages:
   ```bash
   python3.12 -m venv .venv
   source .venv/bin/activate
   pip install -r env/requirements.txt
   ```

## How to run

Run everything with one command (virtual environment active, from the repository root):

```bash
python src/main.py                    # all parts in order: 1, 2, 3.1, 3.2, 3.3
python src/main.py --parts 3.2 3.3    # only some parts
python src/main.py --skip-run         # 3.1 and 3.3: only remake tables and figures from data/cache; note that it only works after a full run
```

`src/main.py` runs each part script as a separate process and stops if one of them fails.
The parts can also be run one by one. The order matters: Part 1 creates the
streams, and Part 3.3 uses the detection results of Part 3.2.

```bash
python src/part1_streams.py              # Part 1
python src/part1_streams.py --overwrite  # generate the synthetic ARFF files again
python src/part2_methods.py              # Part 2
python src/part3_1_classifiers.py        # Part 3.1 (--skip-run: only tables and plots)
python src/part3_2_detectors.py          # Part 3.2
python src/part3_3_adaptation.py         # Part 3.3 (--skip-run: only tables and plots)
```

The scripts also work when started from another folder, because all paths are
set relative to the repository.

The real datasets (CovtypeNorm and Airlines, about 20 MB) are downloaded into
`./data` the first time they are used. The synthetic streams are saved to
`./data/synthetic/` as ARFF files with exactly 100,000 instances, and their true
drift positions are saved next to them in a JSON file. All later parts load the
streams from these files.

## Outputs

| Part | Tables (`report/<part>/tables/`) | Figures (`report/<part>/figures/`) |
|------|----------------------------------|------------------------------------|
| 1 | `stream_properties`, `majority_share_per_window` | `class_distribution.png` |
| 2 | `classifiers`, `detectors`, `smoke_test`, `detector_screening` | – |
| 3.1 | `accuracy`, `kappa`, `kappa_t`, `rank_summary`, `kappa_t_baselines`, `windowed_accuracy`, `drift_response(_detail)`, `runtime`, `tradeoff`, `hardware.txt` | `prequential_*.png`, `rolling_accuracy_synthetic.png`, `tradeoff.png` |
| 3.2 | `detection_results`, `per_drift`, `delay_by_drift_type`, `shared_events`, `sensitivity_pooled`, `sensitivity_per_stream`, `alarms.json` | `alarm_timeline.png`, `sensitivity.png`, `shared_events.png` |
| 3.3 | `single_*` and `ensemble_*` (`accuracy`, `kappa`, `worst_window`, `runtime`, `resets`), `windowed_accuracy`, `in_loop_detection`, `detection_vs_gain(_per_stream)`, `stress_test` | `single_windowed.png`, `ensemble_windowed.png`, `reset_overlay.png`, `f1_vs_gain.png` |

## Hardware and running time

- Intel Core i7-1065G7 @ 1.30 GHz (4 cores / 8 threads), 15 GB RAM
- Ubuntu 26.04 (Linux 7.0), Python 3.12.15, OpenJDK 17.0.21, CapyMOA 0.15.1

| Script | Running time on this machine |
|--------|------------------------------|
| `part1_streams.py` | about 25 s (including the first download of the real datasets) |
| `part2_methods.py` | about 35 s |
| `part3_1_classifiers.py` | about 5 min (25 timed runs, one at a time) |
| `part3_2_detectors.py` | about 30 s |
| `part3_3_adaptation.py` | about 18 min (89 runs; the HT runs use the slower Python loop) |
| `main.py` (all parts) | about 25 min |

Accuracy, κ and the detection results are the same in every run (fixed seeds).
Only the measured runtimes change a little between runs (about 5–15%).
