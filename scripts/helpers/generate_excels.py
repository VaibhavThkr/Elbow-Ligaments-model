"""Extract repetition-averaged, cycle-normalized waveforms into Excel workbooks."""

import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.signal import butter, filtfilt

_SCRIPTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from common import (
    CROSS,
    FILTER_CUTOFF,
    FILTER_ORDER,
    LIGAMENTS,
    MODELS,
    MOT_ROOT,
    SIM,
    SUBJECTS,
    find_rep_boundaries,
    get_ligament_column,
    get_sampling_frequency,
    model_l0,
    nlsr_components,
    props_of_record,
    read_opensim_storage,
)


def compute_nlsr_force(eps, epsdot, props):
    """Return tension-only rectified NLSR total force (N)."""
    return nlsr_components(eps, epsdot, props)[0]


def get_calibrated_l0_from_osim(model_path):
    sid = os.path.splitext(os.path.basename(model_path))[0].split("-")[-1]
    return model_l0(sid, os.path.dirname(model_path))


def process_subject(sid, name, bicep_folder, prefix, model_dir=MODELS, sim_dir=SIM, mot_root=MOT_ROOT, ligament_props=None):
    print(f"Processing {sid} ({name})...")
    ligament_props = ligament_props or props_of_record()

    analysis_dir = os.path.join(sim_dir, bicep_folder, "Analysis Results")
    motion_dir = os.path.join(mot_root, bicep_folder, "Motion files")
    if not os.path.exists(analysis_dir) or not os.path.exists(motion_dir):
        print(f"  Missing analysis or motion directory for {sid}")
        return

    l0_map = model_l0(sid, model_dir)
    mot_files = sorted(glob.glob(os.path.join(motion_dir, "*.mot")))
    conditions = [os.path.splitext(os.path.basename(f))[0] for f in mot_files]

    grand_means = {var: {lig: {} for lig in LIGAMENTS} for var in ("Force", "Length", "Strain", "StrainRate")}

    for condition in conditions:
        mot_path = os.path.join(motion_dir, f"{condition}.mot")
        trial_dir = os.path.join(analysis_dir, condition)
        length_files = glob.glob(os.path.join(trial_dir, "*_MuscleAnalysis_Length.sto"))
        if not os.path.exists(mot_path) or not length_files:
            print(f"  Skipping {condition}: missing .mot or Length .sto")
            continue

        mot_df = read_opensim_storage(mot_path)
        length_df = read_opensim_storage(length_files[0])

        flex_col = None
        for col in mot_df.columns:
            c_low = col.lower()
            if "elbow_flex_r" in c_low and "right" in condition.lower():
                flex_col = col
                break
            if "elbow_flex_l" in c_low and "left" in condition.lower():
                flex_col = col
                break
            if "flexion" in c_low:
                flex_col = col
                break
        if flex_col is None:
            for col in mot_df.columns:
                if "elbow_flex" in col.lower():
                    flex_col = col
                    break
        if flex_col is None:
            print(f"  Skipping {condition}: flexion column not found")
            continue

        minima_indices = find_rep_boundaries(mot_df[flex_col])
        if len(minima_indices) < 2:
            print(f"  Skipping {condition}: fewer than 2 repetition boundaries")
            continue

        time_array = length_df["time"].values
        fs = get_sampling_frequency(time_array)
        b, a = butter(FILTER_ORDER, FILTER_CUTOFF, fs=fs, btype="lowpass")
        dt = 1.0 / fs

        computed_signals = {}
        for lig in LIGAMENTS:
            len_col = get_ligament_column(length_df, lig)
            if not len_col:
                continue
            raw_len = np.nan_to_num(length_df[len_col].values, nan=0.0)
            filt_len = filtfilt(b, a, raw_len)
            l0 = l0_map[lig]
            filt_strain = (filt_len - l0) / l0
            s_rate = np.gradient(filt_strain, dt)
            filt_force = compute_nlsr_force(filt_strain, s_rate, ligament_props[lig])
            computed_signals[lig] = {
                "length": filt_len,
                "strain": filt_strain,
                "strain_rate": s_rate,
                "force": filt_force,
            }

        for lig, sigs in computed_signals.items():
            reps_force, reps_length, reps_strain, reps_srate = [], [], [], []
            for i in range(len(minima_indices) - 1):
                s_idx = minima_indices[i]
                e_idx = min(minima_indices[i + 1], len(sigs["length"]))
                if s_idx >= len(sigs["length"]):
                    break
                rep_t = time_array[s_idx:e_idx]
                if len(rep_t) < 2:
                    continue

                if "rest" in condition.lower():
                    rep_flex = mot_df[flex_col].values[s_idx:e_idx]
                    threshold = np.max(rep_flex) - 5.0
                    above_thresh = np.where(rep_flex > threshold)[0]
                    if len(above_thresh) >= 2 and above_thresh[0] > 0 and above_thresh[-1] < len(rep_flex) - 1:
                        s_hold, e_hold = above_thresh[0], above_thresh[-1]
                        t_conc = np.linspace(0, 0.33, s_hold + 1)
                        t_hold = np.linspace(0.33, 0.67, e_hold - s_hold + 1)
                        t_ecc = np.linspace(0.67, 1.0, len(rep_flex) - e_hold)
                        rep_t_norm = np.concatenate([t_conc[:-1], t_hold[:-1], t_ecc])
                    else:
                        rep_t_norm = (rep_t - rep_t[0]) / (rep_t[-1] - rep_t[0])
                else:
                    rep_t_norm = (rep_t - rep_t[0]) / (rep_t[-1] - rep_t[0])

                t_target = np.linspace(0, 1, 101)
                reps_force.append(interp1d(rep_t_norm, sigs["force"][s_idx:e_idx], kind="linear", fill_value="extrapolate")(t_target))
                reps_length.append(interp1d(rep_t_norm, sigs["length"][s_idx:e_idx], kind="linear", fill_value="extrapolate")(t_target))
                reps_strain.append(interp1d(rep_t_norm, sigs["strain"][s_idx:e_idx], kind="linear", fill_value="extrapolate")(t_target))
                reps_srate.append(interp1d(rep_t_norm, sigs["strain_rate"][s_idx:e_idx], kind="linear", fill_value="extrapolate")(t_target))

            if reps_force:
                grand_means["Force"][lig][condition] = np.mean(reps_force, axis=0)
                grand_means["Length"][lig][condition] = np.mean(reps_length, axis=0)
                grand_means["Strain"][lig][condition] = np.mean(reps_strain, axis=0)
                grand_means["StrainRate"][lig][condition] = np.mean(reps_srate, axis=0)

        print(f"  {condition}: {len(minima_indices) - 1} reps")

    export_subject_excels(analysis_dir, name, grand_means, conditions, prefix)


def export_subject_excels(analysis_dir, name, grand_means, conditions, prefix):
    file_map = {
        "Force": f"{name} Bicep_Forces.xlsx",
        "Length": f"{name} Bicep_Lengths.xlsx",
        "Strain": f"{name} Bicep_Strains.xlsx",
        "StrainRate": f"{name} Bicep_StrainRates.xlsx",
    }
    cycle_pct = np.linspace(0, 100, 101)
    for var, filename in file_map.items():
        if not any(grand_means[var][l] for l in LIGAMENTS if l in grand_means[var]):
            continue
        out_path = os.path.join(analysis_dir, filename)
        with pd.ExcelWriter(out_path) as writer:
            for lig in LIGAMENTS:
                if not grand_means[var].get(lig):
                    continue
                df_data = {"Cycle %": cycle_pct}
                for condition in conditions:
                    if condition in grand_means[var][lig]:
                        col_name = condition.replace(prefix + "_", "").replace("_right", "")
                        df_data[col_name] = grand_means[var][lig][condition]
                pd.DataFrame(df_data).to_excel(writer, sheet_name=lig, index=False)


def export_cross_subject_excels(sim_dir=SIM, cross_dir=CROSS):
    os.makedirs(cross_dir, exist_ok=True)
    cycle_pct = np.linspace(0, 100, 101)

    for var in ("Forces", "Lengths", "Strains", "StrainRates"):
        subject_dfs = {}
        for sid, name, bicep_folder, _ in SUBJECTS:
            fpath = os.path.join(sim_dir, bicep_folder, "Analysis Results", f"{name} Bicep_{var}.xlsx")
            if os.path.exists(fpath):
                subject_dfs[sid] = pd.ExcelFile(fpath)
        if not subject_dfs:
            continue

        out_excel = os.path.join(cross_dir, f"Bicep_CrossSubject_{var}.xlsx")
        with pd.ExcelWriter(out_excel) as writer:
            for lig in LIGAMENTS:
                lig_cols = {"Cycle %": cycle_pct}
                for cond in ("nor", "rest"):
                    for spd in ("fast", "med", "slow"):
                        col_key = f"{cond}_{spd}"
                        stacked = []
                        for xls in subject_dfs.values():
                            if lig in xls.sheet_names:
                                s_df = pd.read_excel(xls, sheet_name=lig)
                                if col_key in s_df.columns and len(s_df[col_key].values) == 101:
                                    stacked.append(s_df[col_key].values)
                        if stacked:
                            arr = np.array(stacked)
                            lig_cols[f"{cond}_{spd}_Mean"] = np.nanmean(arr, axis=0)
                            lig_cols[f"{cond}_{spd}_SD"] = np.nanstd(arr, axis=0, ddof=1)
                if len(lig_cols) > 1:
                    pd.DataFrame(lig_cols).to_excel(writer, sheet_name=lig, index=False)
        print(f"Saved {os.path.basename(out_excel)}")


def run_excel_export(model_dir=MODELS, sim_dir=SIM, cross_dir=CROSS, mot_root=MOT_ROOT, ligament_props=None):
    ligament_props = ligament_props or props_of_record()
    for sid, name, bicep_folder, prefix in SUBJECTS:
        process_subject(
            sid, name, bicep_folder, prefix,
            model_dir=model_dir, sim_dir=sim_dir, mot_root=mot_root, ligament_props=ligament_props,
        )
    export_cross_subject_excels(sim_dir=sim_dir, cross_dir=cross_dir)


def main():
    run_excel_export()


if __name__ == "__main__":
    main()
