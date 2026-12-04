"""Run the calibration, simulation, statistical analysis, and figure pipeline.

Usage:
    python scripts/run_all.py             # full run including IK and OpenSim AnalyzeTool
    python scripts/run_all.py --keep-sto  # reuse existing kinematics and .sto files
"""

import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))

STEPS = [
    ("01_inverse_kinematics.py", []),
    ("02_build_models.py", []),
    ("03_run_simulations.py", ["analyze", "excel"]),
    ("04_verify_workbooks.py", []),
    ("05_peaks_and_table4.py", []),
    ("06_statistics.py", []),
    ("07_blankevoort_comparison.py", []),
    ("08_sensitivity_analysis.py", []),
    ("09_lengths_and_durations.py", []),
    ("10_parameter_table.py", []),
    ("11_figures.py", []),
]


def main():
    keep_sto = "--keep-sto" in sys.argv
    for script, args in STEPS:
        if keep_sto and script == "01_inverse_kinematics.py":
            continue
        if keep_sto and script == "03_run_simulations.py":
            args = ["excel"]
        t0 = time.time()
        print(f"Running {script} {' '.join(args)}".strip(), flush=True)
        rc = subprocess.run([sys.executable, "-u", os.path.join(HERE, script)] + args, cwd=HERE).returncode
        print(f"Finished {script} (rc={rc}, {time.time() - t0:.1f}s)", flush=True)
        if rc != 0:
            sys.exit(rc)


if __name__ == "__main__":
    main()
