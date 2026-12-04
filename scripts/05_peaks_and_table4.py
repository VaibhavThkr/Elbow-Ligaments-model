"""Compute participant peaks across all 18 structures and export Table 4 and Table S4."""
import os
import sys

import numpy as np
import pandas as pd

from common import (CONDITION_MAP, INPUTS, LIGAMENTS, SIM, SUBJECTS, TABLES, load_trial, model_l0,
                    nlsr_components, props_of_record, rep_average, short_condition, strain_signals, trials)

ANATOMICAL_GROUP = {
    "pRCL": "Lateral Collateral (Posterior Functional Bundle)",
    "cRCL": "Lateral Collateral (Central Isometric Axis Bundle)",
    "aRCL": "Lateral Collateral (Anterior Bundle)",
    "LUCL": "Lateral Ulnar Collateral",
    "aAL": "Anterior Annular",
    "pAL": "Posterior Annular",
    "ALCL": "Lateral Accessory",
    "aaUCL": "Medial Collateral (Anterior-Anterior)",
    "caUCL": "Medial Collateral (Central-Anterior)",
    "paUCL": "Medial Collateral (Posterior-Anterior)",
    "pUCL": "Medial Collateral (Posterior Bundle)",
    "tUCL": "Medial Collateral (Transverse)",
    "amCAP": "Anterior Capsule (Medial)",
    "alCAP": "Anterior Capsule (Lateral)",
    "pmCAP": "Posterior Capsule (Medial)",
    "plCAP": "Posterior Capsule (Lateral)",
    "QL": "Quadrate Ligament",
    "OC": "Oblique Cord",
}
LIG_ORDER = ["pRCL", "LUCL", "aaUCL", "caUCL", "paUCL", "pUCL", "pmCAP", "plCAP", "ALCL", "aRCL", "cRCL", "tUCL"]
COND_ORDER = ["nor_fast", "nor_med", "nor_slow", "rest_fast", "rest_med", "rest_slow"]
METRICS = [
    "Peak_Total_Force_N", "Peak_Elastic_Force_N", "Peak_Viscous_Force_N",
    "Viscous_Share_At_Peak_Pct", "Peak_Strain_Pct", "Peak_Strain_Rate_per_s",
]


def cohort(df):
    s = df.groupby(["Ligament", "Condition", "Condition_Type", "Tempo"], sort=False).agg(
        {m: ["mean", "std"] for m in METRICS}
    ).reset_index()
    s.columns = ["_".join(c).strip("_") for c in s.columns.values]
    return s


def main():
    props = props_of_record()
    ligs = list(LIGAMENTS)
    rows, checks = [], []
    for sid, name, folder, prefix in SUBJECTS:
        l0 = model_l0(sid)
        wb = {
            v: pd.ExcelFile(os.path.join(SIM, folder, "Analysis Results", f"{name} Bicep_{v}.xlsx"))
            for v in ("Forces", "Strains", "StrainRates")
        }
        wbs = {v: {l: pd.read_excel(x, l) for l in ligs} for v, x in wb.items()}
        for condition in trials(folder):
            tr = load_trial(folder, condition)
            cond = short_condition(condition, prefix)
            ctype, tempo, label = CONDITION_MAP[cond]
            for lig in ligs:
                L, eps, rate = strain_signals(tr, lig, l0[lig])
                f_tot = nlsr_components(eps, rate, props[lig])[0]
                avg = {k: rep_average(v, tr, condition)[0] for k, v in dict(f=f_tot, s=eps, r=rate).items()}
                _, avg["fe"], avg["fv"] = nlsr_components(avg["s"], avg["r"], props[lig])
                for key, var in (("f", "Forces"), ("s", "Strains"), ("r", "StrainRates")):
                    checks.append(dict(
                        Participant=sid, Condition=cond, Ligament=lig, Variable=var,
                        Max_abs_diff=float(np.max(np.abs(avg[key] - wbs[var][lig][cond].values))),
                    ))
                pk_idx = int(np.argmax(avg["f"] >= avg["f"].max() - 1e-9))
                pk_f = float(avg["f"][pk_idx])
                p = props[lig]
                rows.append({
                    "Participant": sid, "Condition": cond, "Condition_Type": ctype, "Tempo": tempo,
                    "Condition_Label": label, "Ligament": lig, "Anatomical_Group": ANATOMICAL_GROUP.get(lig, "Other"),
                    "Resting_Length_mm": l0[lig] * 1000, "PCSA_Area_mm2": p["area"],
                    "Linear_Stiffness_N": p["K"] * p["area"], "Viscosity_Param_eta": p["eta"],
                    "Peak_Total_Force_N": pk_f, "Mean_Total_Force_N": float(np.mean(avg["f"])),
                    "Peak_Elastic_Force_N": float(np.max(avg["fe"])),
                    "Peak_Viscous_Force_N": float(np.max(avg["fv"])),
                    "Viscous_Force_At_Peak_N": float(avg["fv"][pk_idx]),
                    "Viscous_Share_At_Peak_Pct": float(avg["fv"][pk_idx] / pk_f * 100) if pk_f > 0.01 else 0.0,
                    "Timing_Of_Peak_Force_Pct": float(np.linspace(0, 100, 101)[pk_idx]),
                    "Peak_Strain_Pct": float(np.max(avg["s"]) * 100),
                    "Mean_Strain_Pct": float(np.mean(avg["s"]) * 100),
                    "Peak_Strain_Rate_per_s": float(np.max(avg["r"])),
                })
        print(f"{sid}: done")

    peaks = pd.DataFrame(rows)
    peaks["_l"] = peaks.Ligament.map(lambda l: LIG_ORDER.index(l) if l in LIG_ORDER else 99)
    peaks["_c"] = peaks.Condition.map(COND_ORDER.index)
    peaks = peaks.sort_values(["_l", "Ligament", "Participant", "_c"]).drop(columns=["_l", "_c"]).reset_index(drop=True)
    ROUND = {
        "Resting_Length_mm": 2, "PCSA_Area_mm2": 2, "Linear_Stiffness_N": 1, "Peak_Total_Force_N": 2,
        "Mean_Total_Force_N": 2, "Peak_Elastic_Force_N": 2, "Peak_Viscous_Force_N": 2,
        "Viscous_Force_At_Peak_N": 2, "Viscous_Share_At_Peak_Pct": 1, "Peak_Strain_Pct": 2,
        "Mean_Strain_Pct": 2, "Peak_Strain_Rate_per_s": 3,
    }
    peaks_rounded = peaks.round(ROUND)
    chk = pd.DataFrame(checks)
    chk_sum = chk.groupby("Variable").Max_abs_diff.max()
    print("max |rep-average - workbook|:", chk_sum.to_dict())

    ci = pd.read_excel(INPUTS, sheet_name="Checks").dropna(subset=["Band"])
    ci = ci.merge(
        peaks_rounded[["Participant", "Condition", "Ligament", "Peak_Strain_Pct", "Peak_Elastic_Force_N"]],
        left_on=["Participant", "Condition", "Band"], right_on=["Participant", "Condition", "Ligament"], how="left",
    )
    ci["Strain_diff_pct_pts"] = ci["Peak_Strain_Pct"] - ci["Expected peak strain (%)"]
    ci["Elastic_force_diff_N"] = ci["Peak_Elastic_Force_N"] - ci["Expected peak elastic force (N)"]

    base = peaks[peaks.Ligament.isin(LIG_ORDER)].copy()
    base["_l"] = base.Ligament.map(LIG_ORDER.index)
    base["_c"] = base.Condition.map(COND_ORDER.index)
    base = base.sort_values(["_l", "_c"])
    cs = cohort(base)
    fmt = pd.DataFrame({
        "Ligament": cs.Ligament, "Condition_Type": cs.Condition_Type, "Tempo": cs.Tempo, "Condition": cs.Condition,
        "Peak_Total_Force_N": [f"{a:.2f} ± {b:.2f}" for a, b in zip(cs.Peak_Total_Force_N_mean, cs.Peak_Total_Force_N_std)],
        "Peak_Elastic_Force_N": [f"{a:.2f} ± {b:.2f}" for a, b in zip(cs.Peak_Elastic_Force_N_mean, cs.Peak_Elastic_Force_N_std)],
        "Peak_Viscous_Force_N": [f"{a:.2f} ± {b:.2f}" for a, b in zip(cs.Peak_Viscous_Force_N_mean, cs.Peak_Viscous_Force_N_std)],
        "Viscous_Share_Pct": [f"{a:.1f} ± {b:.1f}%" for a, b in zip(cs.Viscous_Share_At_Peak_Pct_mean, cs.Viscous_Share_At_Peak_Pct_std)],
        "Peak_Strain_Pct": [f"{a:.2f} ± {b:.2f}%" for a, b in zip(cs.Peak_Strain_Pct_mean, cs.Peak_Strain_Pct_std)],
        "Peak_Strain_Rate_s-1": [f"{a:.3f} ± {b:.3f}" for a, b in zip(cs.Peak_Strain_Rate_per_s_mean, cs.Peak_Strain_Rate_per_s_std)],
    })
    with pd.ExcelWriter(os.path.join(TABLES, "Table4_Participant_and_Cohort_Peaks.xlsx")) as w:
        fmt.to_excel(w, sheet_name="Table4_Cohort_Mean_SD", index=False)
        cs.to_excel(w, sheet_name="Cohort_Raw_Numeric", index=False)
        cohort(peaks).to_excel(w, sheet_name="Cohort_All_Ligaments_Numeric", index=False)
        peaks_rounded.to_excel(w, sheet_name="All_Participant_Peaks", index=False)
        peaks.to_excel(w, sheet_name="All_Participant_Peaks_Unrounded", index=False)
        chk.to_excel(w, sheet_name="Check_vs_Workbooks", index=False)
        ci.to_excel(w, sheet_name="Check_vs_Inputs", index=False)
    peaks_rounded[peaks_rounded.Ligament.isin(["aRCL", "cRCL", "pRCL"])].to_excel(
        os.path.join(TABLES, "Supplementary_Table_S4_Sub_Bundles.xlsx"), index=False
    )
    print(f"{len(peaks)} participant rows, {peaks.Ligament.nunique()} structures")
    if chk_sum.max() > 1e-9:
        print("FAILED: rep-averaged signals differ from the workbooks")
        sys.exit(1)


if __name__ == "__main__":
    main()
