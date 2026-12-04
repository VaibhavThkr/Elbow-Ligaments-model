"""Export repetition-averaged lengths and cycle durations for selected collateral structures."""

import os
import sys

import numpy as np
import pandas as pd

_SCRIPTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from common import (
    MODELS,
    MOT_ROOT,
    SIM,
    SUBJECTS,
    TABLES,
    find_rep_boundaries,
    model_l0,
    nlsr_components,
    props_of_record,
    read_opensim_storage,
)

CONDITIONS = [
    ("nor_fast", "Continuous", "Fast", "Normal Fast"),
    ("nor_med", "Continuous", "Medium", "Normal Medium"),
    ("nor_slow", "Continuous", "Slow", "Normal Slow"),
    ("rest_fast", "Isometric Pause", "Fast", "Restricted Fast"),
    ("rest_med", "Isometric Pause", "Medium", "Restricted Medium"),
    ("rest_slow", "Isometric Pause", "Slow", "Restricted Slow"),
]

TARGET_LIGAMENTS = ["aRCL", "cRCL", "pRCL", "LUCL", "caUCL"]


def compute_nlsr_metrics(length_arr_m, l0_m, props, cycle_duration_s):
    """Return peak force, strain, strain rate, and full time series from a normalized length curve."""
    dt = cycle_duration_s / 100.0
    strains = (length_arr_m - l0_m) / l0_m
    rates = np.gradient(strains, dt)
    f_tot, _, _ = nlsr_components(strains, rates, props)
    return float(np.max(f_tot)), float(np.max(strains) * 100.0), float(np.max(rates)), f_tot, strains, rates


def export_lengths_and_durations(model_dir=MODELS, sim_dir=SIM, tables_dir=TABLES, mot_root=MOT_ROOT, props=None):
    os.makedirs(tables_dir, exist_ok=True)
    props = props or props_of_record()

    tidy_rows = []
    durations_summary = []
    verification_rows = []

    table4_file = os.path.join(tables_dir, "Table4_Participant_and_Cohort_Peaks.xlsx")
    df_table4 = pd.read_excel(table4_file, sheet_name="All_Participant_Peaks")

    participant_sheets = {sid: [] for sid, _, _, _ in SUBJECTS}
    cycle_pct = np.linspace(0, 100, 101)

    for sid, sname, folder, prefix in SUBJECTS:
        l0_map = {k: v for k, v in model_l0(sid, model_dir).items() if k in TARGET_LIGAMENTS}
        print(f"Processing {sid} ({sname})...")

        lengths_excel = os.path.join(sim_dir, folder, "Analysis Results", f"{sname} Bicep_Lengths.xlsx")
        xls_len = pd.ExcelFile(lengths_excel)
        mot_dir = os.path.join(mot_root, folder, "Motion files")

        for cond_code, cond_type, tempo, cond_label in CONDITIONS:
            mot_path = os.path.join(mot_dir, f"{prefix}_{cond_code}_right.mot")
            if not os.path.exists(mot_path):
                print(f"  Missing motion file: {mot_path}")
                continue

            mot_df = read_opensim_storage(mot_path)
            flex_col = [c for c in mot_df.columns if "elbow_flex" in c.lower()][0]
            time_arr = mot_df["time"].values

            boundaries = find_rep_boundaries(mot_df[flex_col])
            n_reps = len(boundaries) - 1
            if n_reps < 1:
                print(f"  Skipping {cond_code}: not enough reps")
                continue

            durations = [time_arr[boundaries[i + 1]] - time_arr[boundaries[i]] for i in range(n_reps)]
            mean_dur = float(np.mean(durations))
            std_dur = float(np.std(durations, ddof=1)) if len(durations) > 1 else 0.0
            time_vector_s = (cycle_pct / 100.0) * mean_dur

            lig_lengths_mm = {}
            lig_lengths_m = {}
            for lig in TARGET_LIGAMENTS:
                df_sheet = pd.read_excel(xls_len, lig)
                if cond_code in df_sheet.columns:
                    len_m = df_sheet[cond_code].values
                    lig_lengths_m[lig] = len_m
                    lig_lengths_mm[lig] = len_m * 1000.0
                else:
                    print(f"  Missing column {cond_code} in {lig}")

            if len(lig_lengths_mm) < len(TARGET_LIGAMENTS):
                continue

            dur_row = {
                "Participant": sid,
                "Participant_Name": sname,
                "Condition": cond_code,
                "Condition_Type": cond_type,
                "Tempo": tempo,
                "Condition_Label": cond_label,
                "N_Repetitions": n_reps,
                "Cycle_Duration_Mean_s": round(mean_dur, 3),
                "Cycle_Duration_SD_s": round(std_dur, 3),
            }
            for lig in TARGET_LIGAMENTS:
                dur_row[f"{lig}_L0_mm"] = round(l0_map[lig] * 1000, 2)
            for lig in TARGET_LIGAMENTS:
                vals = lig_lengths_mm[lig]
                dur_row[f"{lig}_Min_mm"] = round(np.min(vals), 2)
                dur_row[f"{lig}_Max_mm"] = round(np.max(vals), 2)
                dur_row[f"{lig}_Delta_mm"] = round(np.max(vals) - np.min(vals), 2)
            durations_summary.append(dur_row)

            for check_lig in ("caUCL", "pRCL"):
                l0 = l0_map[check_lig]
                calc_f, calc_s, calc_r, _, _, _ = compute_nlsr_metrics(
                    lig_lengths_m[check_lig], l0, props[check_lig], mean_dur
                )
                t4_row = df_table4[
                    (df_table4["Participant"] == sid)
                    & (df_table4["Condition"] == cond_code)
                    & (df_table4["Ligament"] == check_lig)
                ]
                if not t4_row.empty:
                    t4_f = t4_row["Peak_Total_Force_N"].values[0]
                    t4_s = t4_row["Peak_Strain_Pct"].values[0]
                    t4_r = t4_row["Peak_Strain_Rate_per_s"].values[0]
                    verification_rows.append({
                        "Participant": sid,
                        "Condition": cond_code,
                        "Ligament": check_lig,
                        "Calibrated_L0_mm": round(l0 * 1000, 2),
                        "Cycle_Duration_s": round(mean_dur, 3),
                        "Table4_Peak_Force_N": t4_f,
                        "Calculated_Peak_Force_N": round(calc_f, 2),
                        "Force_Difference_N": round(abs(t4_f - calc_f), 2),
                        "Table4_Peak_Strain_Pct": t4_s,
                        "Calculated_Peak_Strain_Pct": round(calc_s, 2),
                        "Table4_Peak_Strain_Rate_s-1": t4_r,
                        "Calculated_Peak_Strain_Rate_s-1": round(calc_r, 3),
                        "Status": "CONCORDANT" if abs(t4_f - calc_f) <= 0.20 else "SLIGHT_VARIATION",
                    })

            for pt in range(101):
                p_row = {
                    "Participant": sid,
                    "Participant_Name": sname,
                    "Condition": cond_code,
                    "Condition_Type": cond_type,
                    "Tempo": tempo,
                    "Cycle_Pct": cycle_pct[pt],
                    "Cycle_Duration_s": round(mean_dur, 4),
                    "Time_s": round(time_vector_s[pt], 4),
                    "aRCL_Length_mm": round(lig_lengths_mm["aRCL"][pt], 4),
                    "cRCL_Length_mm": round(lig_lengths_mm["cRCL"][pt], 4),
                    "pRCL_Length_mm": round(lig_lengths_mm["pRCL"][pt], 4),
                    "LUCL_Length_mm": round(lig_lengths_mm["LUCL"][pt], 4),
                    "caUCL_Length_mm": round(lig_lengths_mm["caUCL"][pt], 4),
                    "aRCL_Length_m": round(lig_lengths_m["aRCL"][pt], 6),
                    "cRCL_Length_m": round(lig_lengths_m["cRCL"][pt], 6),
                    "pRCL_Length_m": round(lig_lengths_m["pRCL"][pt], 6),
                    "LUCL_Length_m": round(lig_lengths_m["LUCL"][pt], 6),
                    "caUCL_Length_m": round(lig_lengths_m["caUCL"][pt], 6),
                }
                tidy_rows.append(p_row)
                participant_sheets[sid].append(p_row)

    df_tidy = pd.DataFrame(tidy_rows)
    df_durations = pd.DataFrame(durations_summary)
    df_verif = pd.DataFrame(verification_rows)

    out_xlsx = os.path.join(tables_dir, "Repetition_Averaged_Lengths_and_Durations.xlsx")
    with pd.ExcelWriter(out_xlsx) as writer:
        df_durations.to_excel(writer, sheet_name="Durations_and_L0_Summary", index=False)
        df_verif.to_excel(writer, sheet_name="Table4_Verification", index=False)
        df_tidy.to_excel(writer, sheet_name="Tidy_All_Waveforms", index=False)
        for sid, rows in participant_sheets.items():
            pd.DataFrame(rows).to_excel(writer, sheet_name=f"{sid}_Waveforms", index=False)

    out_csv = os.path.join(tables_dir, "Repetition_Averaged_Lengths_and_Durations.csv")
    df_tidy.to_csv(out_csv, index=False)
    print(f"Saved: {out_xlsx}")
    print(f"Saved: {out_csv}")
    print(f"caUCL/pRCL max diff vs Table 4: {df_verif['Force_Difference_N'].max():.2f} N")


def main():
    export_lengths_and_durations()


if __name__ == "__main__":
    main()
