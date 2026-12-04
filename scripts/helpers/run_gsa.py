"""Global variance-based Sobol sensitivity analysis across NLSR parameters."""

import os
import sys

import numpy as np
import pandas as pd
from SALib.analyze import sobol as sobol_analyze
from SALib.sample import sobol as sobol_sample
from scipy import special

_SCRIPTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from common import BENCH, CROSS, TABLES, TEMPO_DURATIONS, cohort_l0, props_of_record

SOBOL_RANDOM_SEED = 42
N_SAMPLES = 1024


def evaluate_devita_nlsr_vectorized(L_arr, dt, L0_vec, K_vec, alpha_vec, beta_vec, eta_vec, area_vec, F_uts):
    """Vectorized peak force calculation across Saltelli parameter samples."""
    strains = (L_arr[None, :] - L0_vec[:, None]) / L0_vec[:, None]
    rates = np.gradient(strains, dt, axis=1)

    pos = strains > 0
    u = np.zeros_like(strains)
    u[pos] = (
        strains[pos] / beta_vec[:, None].repeat(strains.shape[1], axis=1)[pos]
    ) ** alpha_vec[:, None].repeat(strains.shape[1], axis=1)[pos]

    cdf = np.zeros_like(strains)
    cdf[pos] = 1.0 - np.exp(-u[pos])

    shape_p = 1.0 + 1.0 / alpha_vec
    first_m = np.zeros_like(strains)
    for i in range(len(alpha_vec)):
        sp = shape_p[i]
        b = beta_vec[i]
        p_row = pos[i, :]
        if np.any(p_row):
            first_m[i, p_row] = b * special.gamma(sp) * special.gammainc(sp, u[i, p_row])

    s_elast = np.zeros_like(strains)
    s_elast[pos] = np.maximum(
        0.0, K_vec[:, None].repeat(strains.shape[1], axis=1)[pos] * (strains[pos] * cdf[pos] - first_m[pos])
    )

    s_visc = np.zeros_like(strains)
    s_visc[pos] = eta_vec[:, None].repeat(strains.shape[1], axis=1)[pos] * rates[pos] * cdf[pos]

    s_tot = np.maximum(0.0, s_elast + s_visc)
    f_tot = np.minimum(F_uts, s_tot * area_vec[:, None])
    return np.max(f_tot, axis=1)


def run_gsa(cross_dir=CROSS, tables_dir=TABLES, ligament_props=None, structures=BENCH):
    os.makedirs(tables_dir, exist_ok=True)
    len_file = os.path.join(cross_dir, "Bicep_CrossSubject_Lengths.xlsx")
    if not os.path.exists(len_file):
        raise FileNotFoundError(f"Cross-subject length file not found: {len_file}")

    ligament_props = ligament_props or props_of_record()
    l0_map = cohort_l0(structures)
    xls_len = pd.ExcelFile(len_file)

    problem = {
        "num_vars": 6,
        "names": ["L0", "K", "alpha", "beta", "eta", "PCSA"],
        "bounds": [
            [0.90, 1.10],
            [0.75, 1.25],
            [0.75, 1.25],
            [0.75, 1.25],
            [0.00, 2.00],
            [0.75, 1.25],
        ],
    }

    param_matrix = sobol_sample.sample(problem, N_SAMPLES, calc_second_order=True, seed=SOBOL_RANDOM_SEED)
    print(f"Running Sobol sensitivity analysis ({param_matrix.shape[0]} samples per structure)...")
    dt = TEMPO_DURATIONS["fast"] / 100.0

    sobol_summary_records = []
    sobol_detail_records = []
    params_used_records = []

    for lig in structures:
        if lig not in xls_len.sheet_names:
            continue
        df_l = pd.read_excel(xls_len, lig)
        if "nor_fast_Mean" not in df_l.columns:
            continue

        L_arr = df_l["nor_fast_Mean"].values
        p = ligament_props[lig]
        l0_val = float(l0_map[lig])
        params_used_records.append({
            "Structure": lig,
            "alpha": p["alpha"],
            "beta": p["beta"],
            "K": p["K"],
            "eta": p["eta"],
            "area": p["area"],
            "F_uts": p["F_uts"],
            "L0": l0_val,
        })

        L0_vec = param_matrix[:, 0] * l0_val
        K_vec = param_matrix[:, 1] * p["K"]
        alpha_vec = param_matrix[:, 2] * p["alpha"]
        beta_vec = param_matrix[:, 3] * p["beta"]
        eta_vec = param_matrix[:, 4] * p["eta"]
        area_vec = param_matrix[:, 5] * p["area"]

        y_forces = evaluate_devita_nlsr_vectorized(
            L_arr, dt, L0_vec, K_vec, alpha_vec, beta_vec, eta_vec, area_vec, p["F_uts"]
        )
        si = sobol_analyze.analyze(problem, y_forces, calc_second_order=True, seed=SOBOL_RANDOM_SEED)

        s1_l0, st_l0 = float(si["S1"][0]), float(si["ST"][0])
        s1_k, st_k = float(si["S1"][1]), float(si["ST"][1])
        s1_a, st_a = float(si["S1"][2]), float(si["ST"][2])
        s1_b, st_b = float(si["S1"][3]), float(si["ST"][3])
        s1_e, st_e = float(si["S1"][4]), float(si["ST"][4])
        s1_p, st_p = float(si["S1"][5]), float(si["ST"][5])

        sobol_summary_records.append({
            "Ligament": lig,
            "Baseline_Force_N": round(float(np.mean(y_forces)), 2),
            "S1_L0": round(s1_l0, 4),
            "ST_L0": round(st_l0, 4),
            "S1_K": round(s1_k, 4),
            "ST_K": round(st_k, 4),
            "S1_alpha": round(s1_a, 4),
            "ST_alpha": round(st_a, 4),
            "S1_beta": round(s1_b, 4),
            "ST_beta": round(st_b, 4),
            "S1_eta": round(s1_e, 4),
            "ST_eta": round(st_e, 4),
            "S1_PCSA": round(s1_p, 4),
            "ST_PCSA": round(st_p, 4),
            "L0_Total_Variance_Pct": f"{st_l0 * 100.0:.1f}%",
            "Interaction_Index_L0": round(max(0.0, st_l0 - s1_l0), 4),
        })

        for p_idx, p_name in enumerate(problem["names"]):
            sobol_detail_records.append({
                "Ligament": lig,
                "Parameter": p_name,
                "S1": float(si["S1"][p_idx]),
                "S1_conf": float(si["S1_conf"][p_idx]),
                "ST": float(si["ST"][p_idx]),
                "ST_conf": float(si["ST_conf"][p_idx]),
            })

    out_file = os.path.join(tables_dir, "Global_Sensitivity_Analysis_Sobol.xlsx")
    with pd.ExcelWriter(out_file) as writer:
        pd.DataFrame(sobol_summary_records).to_excel(writer, sheet_name="Table5_Sobol_Summary", index=False)
        pd.DataFrame(sobol_detail_records).to_excel(writer, sheet_name="Full_Sobol_Indices", index=False)
        pd.DataFrame(params_used_records).to_excel(writer, sheet_name="Parameters_Used", index=False)

    print(f"Saved: {out_file}")


if __name__ == "__main__":
    run_gsa()
