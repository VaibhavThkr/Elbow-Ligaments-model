"""Inverse kinematics with widened elbow flexion range (-10 to 180 deg).

Reads participant TRC marker files and IK setups, expands elbow_flex_r/l
limits to -10..180 deg, and runs OpenSim 4.0 InverseKinematicsTool.
"""
import glob
import math
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from common import IK_MODELS, IK_RANGE_DEG, KIN, KINEMATICS, MOT_ROOT, REPO, SUBJECTS, TABLES, read_sto

OPENSIM_CMD = os.environ.get("OPENSIM_CMD") or shutil.which("opensim-cmd") or "opensim-cmd"
PLUGIN_DLL = os.environ.get("NLSR_PLUGIN") or "NLSR_Plugin.dll"
MAX_WORKERS = 6


def write_model(name, out_dir):
    src = os.path.join(IK_MODELS, f"Elbow_model-{name}.osim.backup")
    with open(src, encoding="utf-8") as fh:
        text = fh.read()
    lo, hi = (math.radians(v) for v in IK_RANGE_DEG)
    total = 0
    for side in ("r", "l"):
        pat = re.compile(r'(<Coordinate name="elbow_flex_' + side + r'">.*?<range>)[^<]*(</range>)', re.DOTALL)
        text, n = pat.subn(lambda m: f"{m.group(1)}{lo:.10f} {hi:.10f}{m.group(2)}", text, count=1)
        total += n
    if total != 2:
        raise RuntimeError(f"{name}: expected 2 elbow_flex ranges, replaced {total}")
    dst = os.path.join(out_dir, f"Elbow_model-{name}_IK_widened.osim")
    with open(dst, "w", encoding="utf-8") as fh:
        fh.write(text)
    return dst


def write_setup(folder, trial, model, ik_dir, mot_dir):
    with open(os.path.join(REPO, folder, f"setup_ik_{trial}.xml"), encoding="utf-8") as fh:
        xml = fh.read()
    trc = glob.glob(os.path.join(REPO, folder, "TRC file*", f"{trial}.trc"))
    if not trc:
        raise FileNotFoundError(f"No TRC file for {folder} {trial}")
    sub = [
        (r'<InverseKinematicsTool name="[^"]*">', f'<InverseKinematicsTool name="{trial}">'),
        (r"<model_file>[^<]*</model_file>", f"<model_file>{model}</model_file>"),
        (r"<marker_file>[^<]*</marker_file>", f"<marker_file>{trc[0]}</marker_file>"),
        (r"<output_motion_file>[^<]*</output_motion_file>",
         f"<output_motion_file>{os.path.join(mot_dir, trial + '.mot')}</output_motion_file>"),
    ]
    for pat, rep in sub:
        xml, n = re.subn(pat, lambda _m, r=rep: r, xml, count=1)
        if n != 1:
            raise RuntimeError(f"{trial}: {pat} not found in IK setup")
    xml = xml.replace("<report_errors>false</report_errors>", "<report_errors>true</report_errors>")
    if "<results_directory>" in xml:
        xml = re.sub(r"<results_directory>[^<]*</results_directory>",
                     lambda _m: f"<results_directory>{ik_dir}</results_directory>", xml)
    else:
        xml = xml.replace("<IKTaskSet>", f"<results_directory>{ik_dir}</results_directory>\n\t\t<IKTaskSet>", 1)
    dst = os.path.join(ik_dir, f"setup_ik_{trial}.xml")
    with open(dst, "w", encoding="utf-8") as fh:
        fh.write(xml)
    return dst


def summarise():
    rows = []
    for sid, _name, folder, _prefix in SUBJECTS:
        for mot in sorted(glob.glob(os.path.join(MOT_ROOT, folder, "Motion files", "*.mot"))):
            trial = os.path.basename(mot)[:-4]
            q = read_sto(mot)["elbow_flex_r"].values
            err = os.path.join(KIN, folder, "IK", f"{trial}_ik_marker_errors.sto")
            rms = read_sto(err)["marker_error_RMS"].values * 1000 if os.path.exists(err) else np.full(len(q), np.nan)
            rows.append(dict(
                Participant=sid,
                Trial=trial,
                Peak_flexion_deg=q.max(),
                Min_flexion_deg=q.min(),
                Pct_frames_above_150deg=(q > 150.0).mean() * 100,
                Mean_RMS_marker_error_mm=np.nanmean(rms),
                RMS_marker_error_above_150deg_mm=np.nanmean(rms[q > 150.0]) if (q > 150.0).any() else np.nan,
            ))
    df = pd.DataFrame(rows)
    df.to_excel(os.path.join(TABLES, "Kinematics_Summary.xlsx"), index=False)
    print(df.round(2).to_string(index=False))


def main():
    if KINEMATICS != "widened":
        print("ELBOW_KINEMATICS_MODE=original: skipping IK step.")
        return
    jobs = []
    for _sid, name, folder, _ in SUBJECTS:
        ik_dir = os.path.join(KIN, folder, "IK")
        mot_dir = os.path.join(KIN, folder, "Motion files")
        os.makedirs(ik_dir, exist_ok=True)
        os.makedirs(mot_dir, exist_ok=True)
        model = write_model(name, ik_dir)
        for sp in sorted(glob.glob(os.path.join(REPO, folder, "setup_ik_*.xml"))):
            trial = os.path.basename(sp)[len("setup_ik_"):-4]
            jobs.append((trial, write_setup(folder, trial, model, ik_dir, mot_dir), ik_dir))

    def go(job):
        trial, setup, ik_dir = job
        with open(os.path.join(ik_dir, f"{trial}_ik.log"), "w", encoding="utf-8") as log:
            rc = subprocess.run([OPENSIM_CMD, "-L", PLUGIN_DLL, "run-tool", setup],
                                stdout=log, stderr=subprocess.STDOUT, cwd=ik_dir).returncode
        print(f"{trial}: {'ok' if rc == 0 else f'FAILED rc={rc}'}", flush=True)
        return rc

    with ThreadPoolExecutor(MAX_WORKERS) as ex:
        rcs = list(ex.map(go, jobs))
    print(f"{rcs.count(0)}/{len(rcs)} IK trials succeeded")
    if rcs.count(0) != len(rcs) or len(rcs) != 35:
        sys.exit(1)
    summarise()


if __name__ == "__main__":
    main()
