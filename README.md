# stream-drift-evaluation

Quantitative analysis of stability-plasticity trade-offs, detection delay, and detector-driven adaptation in non-stationary data streams.

- **Course:** CS533 Information Retrieval Systems, Fall 2026
- **Assignment:** No. 3 – Concept Drift Detection and Adaptation in Evolving Data Streams
- **Student:** Mohammadshayan Shabani (22601496)
## Repository structure

```
src/
  config.py           shared settings (paths, N, drift positions, seeds, window size)
  streams.py          builds / saves / loads the 5 streams (used by all parts)
  utils.py            small helpers (saving tables, hardware info)
  methods.py          the 5 classifiers and 9 detectors (one place for all settings)
  detection.py        error signal, running a detector, scoring alarms
  evaluation.py       prequential evaluation of one learner (metrics, runtime, errors)
  plotting.py         common plot style (fixed colour per method, drift marks)
  part1_streams.py    Part 1: generate synthetic streams + stream properties table
  part2_methods.py    Part 2: settings tables, smoke test, detector screening
  part3_1_classifiers.py  Part 3.1: 5 classifiers x 5 streams (accuracy, kappa, runtime)
  part3_2_detectors.py    Part 3.2: drift detectors on the synthetic streams + sensitivity
env/
  requirements.txt    pinned Python packages
report/               one folder per part
  part1/              README.md (write-up), tables/, figures/
  part2/              README.md, tables/
  part3_1/            README.md, tables/, figures/
  part3_2/            README.md, tables/, figures/
data/                 datasets, generated ARFF files and cached raw results
                      (not in git, re-created by the code)
```

Every script writes its tables (`.csv` and `.md`) and figures (`.png`) into
`report/<part>/tables/` and `report/<part>/figures/`, next to the write-up of that part.

## Setup

1. Install **Java JDK 17** (CapyMOA runs MOA inside a Java virtual machine):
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

Run the scripts from the repository root, with the virtual environment active:

```bash
python src/part1_streams.py              # Part 1
python src/part1_streams.py --overwrite  # regenerate the synthetic ARFF files
python src/part2_methods.py              # Part 2 (needs the Part 1 streams)
python src/part3_1_classifiers.py        # Part 3.1 (add --skip-run to only redo tables/plots)
python src/part3_2_detectors.py          # Part 3.2
```

The real datasets (CovtypeNorm and Airlines, about 20 MB) are downloaded into
`./data` the first time they are used. The synthetic streams are written to
`./data/synthetic/` as ARFF files (exactly 100,000 instances each). Their true
drift positions are saved next to them in a JSON file. All later parts load the
streams from these files.

## Outputs

| Part | Tables (`report/<part>/tables/`) | Figures (`report/<part>/figures/`) |
|------|----------------------------------|------------------------------------|
| 1 | `stream_properties`, `majority_share_per_window` | `class_distribution.png` |
| 2 | `classifiers`, `detectors`, `smoke_test`, `detector_screening` | – |
| 3.1 | `accuracy`, `kappa`, `kappa_t`, `rank_summary`, `kappa_t_baselines`, `windowed_accuracy`, `drift_response(_detail)`, `runtime`, `tradeoff`, `hardware.txt` | `prequential_*.png`, `rolling_accuracy_synthetic.png`, `tradeoff.png` |
| 3.2 | `detection_results`, `per_drift`, `delay_by_drift_type`, `shared_events`, `sensitivity_pooled`, `sensitivity_per_stream`, `alarms.json` | `alarm_timeline.png`, `sensitivity.png`, `shared_events.png` |

## Hardware and running time

- Intel Core i7-1065G7 @ 1.30 GHz (4 cores / 8 threads), 15 GB RAM
- Ubuntu 26.04 (Linux 7.0), Python 3.12.15, OpenJDK 17.0.21, CapyMOA 0.15.1

| Script | Running time on this machine |
|--------|------------------------------|
| `part1_streams.py` | about 25 s (including the first download of the real datasets) |
| `part2_methods.py` | about 35 s |
| `part3_1_classifiers.py` | about 5 min (25 timed runs, one at a time) |
| `part3_2_detectors.py` | about 30 s |
