# CS533 Information Retrieval Systems, Fall 2026, Assignment No. 3
# Mohammadshayan Shabani (22601496), m.shabani@bilkent.edu.tr

"""Small helpers shared by all parts: saving tables and describing the machine."""

import platform
import subprocess

import pandas as pd


def save_table(df: pd.DataFrame, path_stem, float_fmt="%.4f"):
    """Save a table as CSV (for later use) and as Markdown (easy to read)."""
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path_stem.with_suffix(".csv"), index=False)
    md = df.to_markdown(index=False, floatfmt=float_fmt.strip("%"))
    path_stem.with_suffix(".md").write_text(md + "\n")
    return md


def hardware_info():
    """A short description of the machine, for the README / report."""
    cpu = platform.processor() or "unknown CPU"
    try:
        out = subprocess.run(["lscpu"], capture_output=True, text=True).stdout
        for line in out.splitlines():
            if line.startswith("Model name"):
                cpu = line.split(":", 1)[1].strip()
    except FileNotFoundError:
        pass
    try:
        with open("/proc/meminfo") as f:
            kb = int(f.readline().split()[1])
        ram = f"{kb / 1024**2:.0f} GB RAM"
    except OSError:
        ram = "unknown RAM"
    return f"{cpu}, {ram}, {platform.system()} {platform.release()}, Python {platform.python_version()}"
