"""Run OpenSim AnalyzeTool, calibrate L0 and eta*, and export cycle-normalized workbooks."""

import os
import re
import sys

import numpy as np
import pandas as pd

import eta_calibration
from common import (
    CROSS,
    L0_RULE_SOURCE,
    L0_RULES,
    MODELS,
    MOT_ROOT,
    SIM,
    SRC_MODELS,
    SUBJECTS,
    TABLES,
    load_trial,
    model_l0,
    props_of_record,
    rep_average,
    rule_l0,
    strain_signals,
    trials,
)
from helpers.generate_excels import run_excel_export
from helpers.run_batch_simulations import run_batch

KEEP_STO = ("_ForceReporter_forces.sto", "_MuscleAnalysis_Length.sto")


def run_analyze():
    run_batch(model_dir=MODELS, sim_dir=SIM, mot_root=MOT_ROOT, keep_sto=KEEP_STO)


def calibrate_l0():
    """Calibrate resting length L0 per participant and structure from simulated lengths."""
    rows = []
    for sid, _name, folder, _prefix in SUBJECTS:
        reps = {lig: [] for lig in L0_RULES}
        for condition in trials(folder):
            tr = load_trial(folder, condition)
            for lig in L0_RULES:
                L, _, _ = strain_signals(tr, lig, 1.0)
                reps[lig].append(rep_average(L, tr, condition)[0])
        path = os.path.join(MODELS, f"Elbow_model-{sid}.osim")
        with open(path, encoding="utf-8", newline="") as fh:
            text = fh.read()
        src = model_l0(sid, SRC_MODELS)
        for lig, curves in reps.items():
            L_start = float(np.mean([c[0] for c in curves]))
            L_max = float(np.max([c.max() for c in curves]))
            l0, term = rule_l0(lig, L_start, L_max)
            pat = re.compile(r'(<NonLinearLigament name="' + lig + r'">.*?<resting_length>)[^<]*(</resting_length>)', re.S)
            text, n = pat.subn(lambda m: m.group(1) + repr(l0) + m.group(2), text, count=1)
            if n != 1:
                raise RuntimeError(f"{sid} {lig}: resting_length not found")
            e0, ep = L0_RULES[lig]
            rows.append(dict(
                Participant=sid,
                Structure=lig,
                L_start_mm=L_start * 1000,
                L_max_mm=L_max * 1000,
                eps0=e0,
                eps_peak=ep,
                Binding_term=term,
                L0_mm=l0 * 1000,
                Source_model_L0_mm=src[lig] * 1000,
                Change_mm=(l0 - src[lig]) * 1000,
                Strain_at_start_pct=(L_start / l0 - 1) * 100,
                Strain_at_L_max_pct=(L_max / l0 - 1) * 100,
                Rule_source=L0_RULE_SOURCE[lig],
            ))
        with open(path, "w", encoding="utf-8", newline="") as fh:
            fh.write(text)
        print(f"{sid}: L0 calibrated for {len(reps)} structures")
    pd.DataFrame(rows).to_excel(os.path.join(TABLES, "L0_Calibration.xlsx"), index=False)


def calibrate_eta():
    """Calibrate eta* from simulated Fast lengths and calibrated L0."""
    out = os.path.join(TABLES, "Eta_Calibration.xlsx")
    if os.path.exists(out):
        os.remove(out)
    props = {st: {k: v for k, v in p.items() if k != "eta"} for st, p in props_of_record().items()}
    l0 = {sid: model_l0(sid) for sid, *_ in SUBJECTS}
    cal, details = eta_calibration.eta_star(l0, props)
    missing = set(eta_calibration.CALIBRATED) - set(cal)
    if missing:
        raise RuntimeError(f"eta_star returned no value for {sorted(missing)}")
    used = {st: float(cal[st]) for st in eta_calibration.CALIBRATED}
    used.update({st: used[parent] for st, parent in eta_calibration.INHERIT.items()})
    for sid, *_ in SUBJECTS:
        path = os.path.join(MODELS, f"Elbow_model-{sid}.osim")
        with open(path, encoding="utf-8", newline="") as fh:
            text = fh.read()
        for st, e in used.items():
            pat = re.compile(r'(<NonLinearLigament name="' + st + r'">.*?<eta_a>)[^<]*(</eta_a>)', re.S)
            text, n = pat.subn(lambda m: m.group(1) + f"{e:.4f}" + m.group(2), text, count=1)
            if n != 1:
                raise RuntimeError(f"{sid} {st}: eta_a not found")
        with open(path, "w", encoding="utf-8", newline="") as fh:
            fh.write(text)
    eta_used = pd.DataFrame([
        dict(Structure=st, eta_MPa_s=e, Source="calibrated" if st in cal else f"inherited from {eta_calibration.INHERIT[st]}")
        for st, e in used.items()
    ])
    check = pd.DataFrame([
        dict(
            Structure=st,
            eta_this_run=used[st],
            eta_reference=ref,
            Difference=used[st] - ref,
            Difference_pct=(used[st] / ref - 1) * 100,
        )
        for st, ref in eta_calibration.REFERENCE.items()
    ])
    with pd.ExcelWriter(out) as w:
        eta_used.to_excel(w, sheet_name="Eta_used", index=False)
        details.to_excel(w, sheet_name="Calibration", index=False)
        check.to_excel(w, sheet_name="Check_vs_reference", index=False)


def run_excel():
    calibrate_l0()
    calibrate_eta()
    run_excel_export(
        model_dir=MODELS,
        sim_dir=SIM,
        cross_dir=CROSS,
        mot_root=MOT_ROOT,
        ligament_props=props_of_record(),
    )


def main():
    steps = sys.argv[1:] or ["analyze", "excel"]
    if "analyze" in steps:
        run_analyze()
    if "excel" in steps:
        run_excel()


if __name__ == "__main__":
    main()
