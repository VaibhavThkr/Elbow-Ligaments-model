"""Batch OpenSim AnalyzeTool execution (ForceReporter and MuscleAnalysis)."""

import glob
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

_SCRIPTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from common import MODELS, MOT_ROOT, SIM, SUBJECTS

OPENSIM_CMD = os.environ.get("OPENSIM_CMD") or shutil.which("opensim-cmd") or "opensim-cmd"
PLUGIN_DLL = os.environ.get("NLSR_PLUGIN") or "NLSR_Plugin.dll"
MAX_WORKERS = 6
_print_lock = threading.Lock()


def get_mot_time_range(mot_path):
    with open(mot_path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()
    header_end = 0
    for i, line in enumerate(lines):
        if line.strip() == "endheader":
            header_end = i + 1
            break
    data_idx = header_end
    while data_idx < len(lines):
        parts = lines[data_idx].split()
        if parts:
            try:
                float(parts[0])
                break
            except ValueError:
                pass
        data_idx += 1
    last_row = lines[-1].split()
    return float(lines[data_idx].split()[0]), float(last_row[0])


def generate_analyze_xml(model_file, mot_file, out_dir, trial_name):
    start_t, end_t = get_mot_time_range(mot_file)
    xml_content = f"""<?xml version="1.0" encoding="UTF-8" ?>
<OpenSimDocument Version="40000">
	<AnalyzeTool name="{trial_name}">
		<model_file>{model_file}</model_file>
		<replace_force_set>false</replace_force_set>
		<force_set_files />
		<results_directory>{out_dir}</results_directory>
		<output_precision>8</output_precision>
		<initial_time>{start_t}</initial_time>
		<final_time>{end_t}</final_time>
		<AnalysisSet name="Analyses">
			<objects>
				<ForceReporter name="ForceReporter">
					<on>true</on>
					<start_time>{start_t}</start_time>
					<end_time>{end_t}</end_time>
					<step_interval>1</step_interval>
					<in_degrees>true</in_degrees>
					<include_forces>true</include_forces>
				</ForceReporter>
				<MuscleAnalysis name="MuscleAnalysis">
					<on>true</on>
					<start_time>{start_t}</start_time>
					<end_time>{end_t}</end_time>
					<step_interval>1</step_interval>
					<in_degrees>true</in_degrees>
					<muscle_list>all</muscle_list>
					<moment_arm_coordinate_list>none</moment_arm_coordinate_list>
					<compute_moments>false</compute_moments>
				</MuscleAnalysis>
			</objects>
		</AnalysisSet>
		<coordinates_file>{mot_file}</coordinates_file>
		<lowpass_cutoff_frequency_for_coordinates>6</lowpass_cutoff_frequency_for_coordinates>
	</AnalyzeTool>
</OpenSimDocument>"""
    setup_path = os.path.join(out_dir, "setup_analyze.xml")
    with open(setup_path, "w", encoding="utf-8") as f:
        f.write(xml_content)
    return setup_path


def _remove_with_retry(path, attempts=20, wait=0.5):
    for i in range(attempts):
        try:
            os.remove(path)
            return
        except PermissionError:
            if i == attempts - 1:
                raise
            time.sleep(wait * (i + 1))


def run_single_simulation(task_info, model_dir=MODELS, sim_dir=SIM, force_rerun=True, keep_sto=None):
    sid, name, folder_name, mot_file, idx, total = task_info
    model_file = os.path.join(model_dir, f"Elbow_model-{sid}.osim")
    trial_name = os.path.splitext(os.path.basename(mot_file))[0]
    out_dir = os.path.join(sim_dir, folder_name, "Analysis Results", trial_name)
    os.makedirs(out_dir, exist_ok=True)

    force_sto = os.path.join(out_dir, f"{trial_name}_ForceReporter_forces.sto")
    length_sto = os.path.join(out_dir, f"{trial_name}_MuscleAnalysis_Length.sto")

    if not force_rerun and os.path.exists(force_sto) and os.path.exists(length_sto):
        if os.path.getsize(force_sto) > 50000 and os.path.getsize(length_sto) > 50000:
            with _print_lock:
                print(f"  [{idx:02d}/{total}] {sid} ({name}) -> {trial_name}: cached")
            return {
                "Subject_ID": sid,
                "Participant": name,
                "Trial": trial_name,
                "Duration_s": 0.0,
                "Status": "PASSED (CACHED)",
                "Force_STO_Exists": True,
                "Length_STO_Exists": True,
            }

    with _print_lock:
        print(f"  [{idx:02d}/{total}] {sid} ({name}) -> {trial_name}: running")

    setup_xml = generate_analyze_xml(model_file, mot_file, out_dir, trial_name)
    cmd = [OPENSIM_CMD, "-L", PLUGIN_DLL, "run-tool", setup_xml]

    t_start = time.time()
    res = subprocess.run(cmd, capture_output=True, text=True)
    duration = time.time() - t_start

    if keep_sto:
        for sto in glob.glob(os.path.join(out_dir, "*.sto")):
            if not sto.endswith(tuple(keep_sto)):
                _remove_with_retry(sto)

    passed = res.returncode == 0 and os.path.exists(force_sto) and os.path.exists(length_sto)
    with _print_lock:
        if passed:
            print(f"  [{idx:02d}/{total}] {sid} ({name}) -> {trial_name}: done ({duration:.1f}s)")
        else:
            print(f"  [{idx:02d}/{total}] {sid} ({name}) -> {trial_name}: failed ({duration:.1f}s)")
            if res.stderr:
                print(f"    {res.stderr.strip()[:200]}")

    return {
        "Subject_ID": sid,
        "Participant": name,
        "Trial": trial_name,
        "Duration_s": round(duration, 2),
        "Status": "PASSED" if passed else "FAILED",
        "Force_STO_Exists": os.path.exists(force_sto),
        "Length_STO_Exists": os.path.exists(length_sto),
    }


def run_batch(model_dir=MODELS, sim_dir=SIM, mot_root=MOT_ROOT, keep_sto=None, force_rerun=True):
    tasks = []
    for sid, name, folder_name, _ in SUBJECTS:
        mot_dir = os.path.join(mot_root, folder_name, "Motion files")
        for mf in sorted(glob.glob(os.path.join(mot_dir, "*.mot"))):
            tasks.append((sid, name, folder_name, mf, len(tasks) + 1, 0))
    total = len(tasks)
    tasks = [(sid, name, folder, mf, idx, total) for sid, name, folder, mf, idx, _ in tasks]

    print(f"Running OpenSim AnalyzeTool for {total} trials across {MAX_WORKERS} workers...")
    t0 = time.time()
    results = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [
            executor.submit(run_single_simulation, t, model_dir, sim_dir, force_rerun, keep_sto)
            for t in tasks
        ]
        for f in as_completed(futures):
            results.append(f.result())

    ok = sum(1 for r in results if "PASSED" in r["Status"])
    print(f"Completed {ok}/{total} simulations in {time.time() - t0:.1f}s")
    return results


def main():
    run_batch()


if __name__ == "__main__":
    main()
