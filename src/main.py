# CS533 Information Retrieval Systems, Fall 2026, Assignment No. 3
# Mohammadshayan Shabani (22601496), m.shabani@bilkent.edu.tr

"""Reproduce all parts of CS533 Assignment 3 with one command.

    python src/main.py                    # run every part, in order
    python src/main.py --parts 3.2 3.3    # run only some parts
    python src/main.py --skip-run         # Parts 3.1 and 3.3: only remake tables
                                          # and figures from the cached raw results

Each part runs as a separate Python process (with this same interpreter), so
every part starts its own Java virtual machine and the timings of one part are
not affected by the parts before it. The outputs go to report/<part>/.
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent   # this file is in src/, next to the part scripts

# part -> (script, short description, supports --skip-run)
PARTS = {
    "1": ("part1_streams.py", "data streams: generate, save and describe", False),
    "2": ("part2_methods.py", "classifiers and detectors: settings, checks, screening", False),
    "3.1": ("part3_1_classifiers.py", "5 classifiers x 5 streams: accuracy, kappa, runtime", True),
    "3.2": ("part3_2_detectors.py", "drift detectors on the synthetic streams + sensitivity", False),
    "3.3": ("part3_3_adaptation.py", "detectors inside HT (reset) and ARF", True),
}


def main():
    parser = argparse.ArgumentParser(description="Reproduce all parts of the assignment.")
    parser.add_argument("--parts", nargs="+", choices=list(PARTS), default=list(PARTS),
                        help="which parts to run (default: all, in order)")
    parser.add_argument("--skip-run", action="store_true",
                        help="Parts 3.1 and 3.3: reuse the cached raw results in data/cache")
    args = parser.parse_args()

    total_start = time.perf_counter()
    for part in args.parts:
        script, description, can_skip = PARTS[part]
        command = [sys.executable, str(SRC / script)]
        if args.skip_run and can_skip:
            command.append("--skip-run")
        print(f"\n{'=' * 70}\nPart {part}: {description}\n  $ {' '.join(command[1:])}\n{'=' * 70}",
              flush=True)
        start = time.perf_counter()
        result = subprocess.run(command)
        if result.returncode != 0:
            print(f"\nPart {part} failed (exit code {result.returncode}). Stopping.")
            sys.exit(result.returncode)
        print(f"\nPart {part} finished in {time.perf_counter() - start:.0f} s", flush=True)

    print(f"\nAll done in {(time.perf_counter() - total_start) / 60:.1f} min. "
          "Results are in report/<part>/.")


if __name__ == "__main__":
    main()
