import os
import re

import numpy as np
import pandas as pd
from scipy import special
from scipy.interpolate import interp1d
from scipy.signal import butter, filtfilt, find_peaks

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(SCRIPTS_DIR)

INPUTS = os.path.join(REPO, "inputs", "calibration_inputs.xlsx")
MODELS = os.environ.get("ELBOW_MODELS_DIR") or os.path.join(REPO, "models", "calibrated_devita_nlsr")
SRC_MODELS = os.environ.get("ELBOW_SRC_MODELS_DIR") or MODELS
IK_MODELS = os.path.join(REPO, "Opensim Elbow model")

KINEMATICS = os.environ.get("ELBOW_KINEMATICS_MODE", "widened")
if KINEMATICS not in ("widened", "original"):
    raise ValueError(f"ELBOW_KINEMATICS_MODE must be 'widened' or 'original', got {KINEMATICS!r}")

OUT = os.environ.get("ELBOW_OUTPUT_DIR") or REPO
SIM = os.path.join(OUT, "simulations")
RESULTS = os.path.join(OUT, "results")
CROSS = os.path.join(RESULTS, "Cross_Subject_Average")
TABLES = os.path.join(RESULTS, "tables")
FIGS = os.path.join(RESULTS, "figures")
KIN = os.environ.get("ELBOW_KINEMATICS_DIR") or os.path.join(OUT, "kinematics")
MOT_ROOT = KIN if KINEMATICS == "widened" else REPO
IK_RANGE_DEG = (-10.0, 180.0)

FILTER_CUTOFF = 15.0
FILTER_ORDER = 4

LIGAMENTS = [
    "aRCL", "cRCL", "pRCL", "LUCL",
    "aaUCL", "caUCL", "paUCL", "pUCL", "tUCL",
    "pmCAP", "plCAP", "amCAP", "alCAP",
    "aAL", "pAL", "ALCL", "QL", "OC",
]

# L0 = max(L_start / (1 + eps0), L_max / (1 + eps_peak))
L0_RULES = {
    "aRCL": (0.005, 0.05), "cRCL": (0.005, 0.05), "pRCL": (0.005, 0.05), "LUCL": (0.0, 0.05),
    "ALCL": (None, 0.045), "tUCL": (0.0, None),
    "aaUCL": (0.008, 0.055), "caUCL": (None, 0.055), "paUCL": (None, 0.05), "pUCL": (None, 0.05),
    "pmCAP": (None, 0.05), "plCAP": (None, 0.05), "amCAP": (None, 0.045), "alCAP": (None, 0.045),
    "aAL": (0.015, None), "pAL": (0.015, None), "QL": (None, 0.05), "OC": (None, 0.05),
}
L0_RULE_SOURCE = {
    k: ("inputs workbook" if k in ("aRCL", "cRCL", "pRCL", "LUCL", "ALCL", "tUCL") else "model L0 calibration rule")
    for k in L0_RULES
}

SUBJECTS = [
    ("S1", "Gokul", "1_S1 Bicep", "1B"),
    ("S2", "Sanyam", "2_S2 Bicep", "2B"),
    ("S3", "Sunil", "3_S3 Bicep", "3B"),
    ("S4", "Piyush", "4_S4 Bicep", "4B"),
    ("S5", "Nitin", "5_S5 Bicep", "5B"),
    ("S6", "Rahul", "6_S6 Bicep", "6B"),
]
LATERAL = ["aRCL", "cRCL", "pRCL", "LUCL"]
BENCH = ["pRCL", "LUCL", "aaUCL", "caUCL", "paUCL", "pUCL", "pmCAP", "plCAP"]
TEMPO_DURATIONS = {"fast": 1.51, "med": 1.94, "slow": 3.46}
CONDITION_MAP = {
    "nor_fast": ("Normal", "Fast", "Normal Fast"),
    "nor_med": ("Normal", "Medium", "Normal Medium"),
    "nor_slow": ("Normal", "Slow", "Normal Slow"),
    "rest_fast": ("Restricted", "Fast", "Restricted Fast"),
    "rest_med": ("Restricted", "Medium", "Restricted Medium"),
    "rest_slow": ("Restricted", "Slow", "Restricted Slow"),
}

_BASE_PROPS = {
    "aRCL":  {"alpha": 1.01, "beta": 0.080, "K": 49.2,  "eta": 3.7570, "area": 5.67,  "F_uts": 36.67},
    "cRCL":  {"alpha": 1.01, "beta": 0.080, "K": 49.2,  "eta": 3.7570, "area": 5.67,  "F_uts": 36.67},
    "pRCL":  {"alpha": 1.01, "beta": 0.080, "K": 49.2,  "eta": 3.7570, "area": 5.67,  "F_uts": 36.67},
    "RCL":   {"alpha": 1.01, "beta": 0.080, "K": 49.2,  "eta": 3.7570, "area": 17.01, "F_uts": 110.0},
    "LUCL":  {"alpha": 1.01, "beta": 0.080, "K": 49.2,  "eta": 4.9953, "area": 13.35, "F_uts": 102.4},
    "aaUCL": {"alpha": 1.01, "beta": 0.041, "K": 105.0, "eta": 6.81,   "area": 4.31,  "F_uts": 89.2},
    "caUCL": {"alpha": 1.01, "beta": 0.041, "K": 105.0, "eta": 6.01,   "area": 4.31,  "F_uts": 89.2},
    "paUCL": {"alpha": 1.01, "beta": 0.041, "K": 105.0, "eta": 7.35,   "area": 4.31,  "F_uts": 89.2},
    "pUCL":  {"alpha": 1.01, "beta": 0.315, "K": 235.6, "eta": 19.95,  "area": 8.90,  "F_uts": 160.0},
    "tUCL":  {"alpha": 1.01, "beta": 0.315, "K": 235.6, "eta": 19.95,  "area": 2.23,  "F_uts": 160.0},
    "pmCAP": {"alpha": 1.28, "beta": 0.150, "K": 180.0, "eta": 9.62,   "area": 4.39,  "F_uts": 126.3},
    "plCAP": {"alpha": 1.28, "beta": 0.150, "K": 180.0, "eta": 9.96,   "area": 4.39,  "F_uts": 126.3},
    "amCAP": {"alpha": 1.28, "beta": 0.150, "K": 180.0, "eta": 9.62,   "area": 4.39,  "F_uts": 126.3},
    "alCAP": {"alpha": 1.28, "beta": 0.150, "K": 180.0, "eta": 9.96,   "area": 4.39,  "F_uts": 126.3},
    "aAL":   {"alpha": 1.01, "beta": 0.080, "K": 49.2,  "eta": 4.94,   "area": 6.48,  "F_uts": 102.95},
    "pAL":   {"alpha": 1.01, "beta": 0.080, "K": 49.2,  "eta": 9.87,   "area": 6.48,  "F_uts": 102.95},
    "ALCL":  {"alpha": 1.01, "beta": 0.080, "K": 49.2,  "eta": 2.44,   "area": 4.25,  "F_uts": 65.0},
    "QL":    {"alpha": 1.01, "beta": 0.080, "K": 49.2,  "eta": 0.00,   "area": 0.00,  "F_uts": 0.0},
    "OC":    {"alpha": 1.01, "beta": 0.080, "K": 49.2,  "eta": 0.00,   "area": 0.00,  "F_uts": 0.0},
}

# Ultimate tensile force caps from Regan (1991)
TABLE2_F_UTS = {"aRCL": 90.2, "cRCL": 90.2, "pRCL": 90.2, "LUCL": 212.3, "pUCL": 170.9}

# Separate +z wrap cylinder for alCAP so the wrapping path stays continuous above 155 deg
ALCAP_WRAP = ("capsule_wrap_ant", "capsule_wrap_ant_alCAP", "+z")


def ensure_output_dirs():
    for d in (SIM, RESULTS, CROSS, TABLES, FIGS):
        os.makedirs(d, exist_ok=True)


def inputs_parameters():
    par = pd.read_excel(INPUTS, sheet_name="Parameters").dropna(subset=["K (MPa)"])
    col = {
        k: [c for c in par.columns if c.startswith(k)][0]
        for k in ("K (", "alpha", "beta", "eta", "A (", "Force ceiling", "eps0", "eps_peak")
    }
    out = {}
    for _, r in par.iterrows():
        d = {
            "K": r[col["K ("]],
            "alpha": r[col["alpha"]],
            "beta": r[col["beta"]],
            "eta": r[col["eta"]],
            "area": r[col["A ("]],
            "F_uts": r[col["Force ceiling"]],
            "eps0": r[col["eps0"]],
            "eps_peak": r[col["eps_peak"]],
        }
        out[r.Band] = {k: float(v) for k, v in d.items() if pd.notna(v)}
    return out


def calibrated_eta():
    p = os.path.join(TABLES, "Eta_Calibration.xlsx")
    if not os.path.exists(p):
        return {}
    d = pd.read_excel(p, sheet_name="Eta_used")
    return {r.Structure: float(r.eta_MPa_s) for r in d.itertuples()}


def props_of_record():
    props = {k: dict(v) for k, v in _BASE_PROPS.items()}
    for band, p in inputs_parameters().items():
        props[band].update({k: v for k, v in p.items() if k in ("K", "alpha", "beta", "eta", "area", "F_uts")})
    for band, f in TABLE2_F_UTS.items():
        props[band]["F_uts"] = f
    for band, e in calibrated_eta().items():
        props[band]["eta"] = e
    return props


def inputs_l0():
    l0 = pd.read_excel(INPUTS, sheet_name="L0").dropna(subset=["Band"])
    return {(r.Participant, r.Band): float(r["L0 (mm)"]) / 1000.0 for _, r in l0.iterrows()}


def model_l0(sid, models_dir=MODELS):
    with open(os.path.join(models_dir, f"Elbow_model-{sid}.osim"), encoding="utf-8") as fh:
        txt = fh.read()
    return {
        m.group(1): float(m.group(2))
        for m in re.finditer(r'<NonLinearLigament name="([^"]+)">.*?<resting_length>([^<]+)</resting_length>', txt, re.S)
    }


def cohort_l0(structures):
    l0s = [model_l0(s[0]) for s in SUBJECTS]
    return {st: float(np.mean([d[st] for d in l0s])) for st in structures}


def nlsr_components(eps, epsdot, p):
    """De Vita NLSR total, elastic, and viscous forces (N)."""
    pos = eps > 0
    u = np.zeros_like(eps)
    cdf = np.zeros_like(eps)
    fm = np.zeros_like(eps)
    u[pos] = (eps[pos] / p["beta"]) ** p["alpha"]
    cdf[pos] = 1.0 - np.exp(-u[pos])
    sp = 1.0 + 1.0 / p["alpha"]
    fm[pos] = p["beta"] * special.gamma(sp) * special.gammainc(sp, u[pos])
    se = np.zeros_like(eps)
    sv = np.zeros_like(eps)
    se[pos] = np.maximum(0.0, p["K"] * (eps[pos] * cdf[pos] - fm[pos]))
    sv[pos] = p["eta"] * epsdot[pos] * cdf[pos]
    st = np.maximum(0.0, se + sv)
    return (
        np.minimum(p["F_uts"], st * p["area"]),
        np.minimum(p["F_uts"], se * p["area"]),
        np.minimum(p["F_uts"], sv * p["area"]),
    )


def blankevoort_elastic(eps, k, eps_t):
    f = np.zeros_like(eps)
    m1 = (eps > 0) & (eps <= 2.0 * eps_t)
    m2 = eps > 2.0 * eps_t
    f[m1] = (k / (4.0 * eps_t)) * eps[m1] ** 2
    f[m2] = k * (eps[m2] - eps_t)
    return np.maximum(0.0, f)


def blankevoort_damped(eps, epsdot, k, eps_t, c):
    fs = blankevoort_elastic(eps, k, eps_t)
    t = eps > 0
    out = np.zeros_like(eps)
    out[t] = np.maximum(0.0, fs[t] + c * epsdot[t])
    return out


def blankevoort_params():
    p = os.path.join(TABLES, "Blankevoort_Parameters.xlsx")
    d = pd.read_excel(p, sheet_name="Blankevoort_Parameters").set_index("Structure")
    return {st: {"k": float(r.k_N), "eps_t": float(r.eps_t), "c": float(r.c_Ns)} for st, r in d.iterrows()}


def read_opensim_storage(filepath):
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()
    skip_lines = 0
    for i, line in enumerate(lines):
        if line.strip() == "endheader":
            skip_lines = i + 1
            break
    df = pd.read_csv(filepath, sep="\t", skiprows=skip_lines)
    df.columns = [col.strip() for col in df.columns]
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def read_sto(path):
    return read_opensim_storage(path)


def get_sampling_frequency(time_array):
    dt = np.mean(np.diff(time_array))
    if dt == 0 or np.isnan(dt):
        return 100.0
    return 1.0 / dt


def get_ligament_column(df, lig_name):
    low = lig_name.lower()
    for col in df.columns:
        c_low = col.lower()
        if c_low == low or c_low == f"{low}_m" or c_low.startswith(f"{low}_"):
            return col
    return None


def find_rep_boundaries(flexion_data):
    flex = flexion_data.values
    peaks, _ = find_peaks(-flex, distance=80, prominence=20)
    if len(peaks) < 2:
        peaks, _ = find_peaks(-flex, distance=40, prominence=15)
    valid = []
    for i in range(len(peaks) - 1):
        s, e = peaks[i], peaks[i + 1]
        seg = flex[s:e]
        peak_val = np.max(seg)
        rom = peak_val - min(seg[0], seg[-1])
        if peak_val >= 110.0 and rom >= 45.0:
            if not valid:
                valid.append(s)
            valid.append(e)
    if len(valid) >= 2:
        return np.array(valid)
    return peaks


def trials(folder, mot_root=MOT_ROOT):
    d = os.path.join(mot_root, folder, "Motion files")
    return sorted(os.path.splitext(f)[0] for f in os.listdir(d) if f.endswith(".mot"))


def load_trial(folder, condition, mot_root=MOT_ROOT, sim_dir=SIM):
    import glob

    mot_df = read_opensim_storage(os.path.join(mot_root, folder, "Motion files", f"{condition}.mot"))
    sto = glob.glob(os.path.join(sim_dir, folder, "Analysis Results", condition, "*_MuscleAnalysis_Length.sto"))[0]
    length_df = read_opensim_storage(sto)
    flex_col = None
    for col in mot_df.columns:
        c = col.lower()
        if (
            ("elbow_flex_r" in c and "right" in condition.lower())
            or ("elbow_flex_l" in c and "left" in condition.lower())
            or "flexion" in c
        ):
            flex_col = col
            break
    if flex_col is None:
        flex_col = [c for c in mot_df.columns if "elbow_flex" in c.lower()][0]
    time = length_df["time"].values
    fs = get_sampling_frequency(time)
    b, a = butter(FILTER_ORDER, FILTER_CUTOFF, fs=fs, btype="lowpass")
    return dict(
        mot_df=mot_df,
        length_df=length_df,
        flex=mot_df[flex_col].values,
        minima=find_rep_boundaries(mot_df[flex_col]),
        time=time,
        b=b,
        a=a,
        dt=1.0 / fs,
    )


def strain_signals(tr, lig, L0):
    col = get_ligament_column(tr["length_df"], lig)
    raw = np.nan_to_num(tr["length_df"][col].values, nan=0.0)
    L = filtfilt(tr["b"], tr["a"], raw)
    eps = (L - L0) / L0
    return L, eps, np.gradient(eps, tr["dt"])


def rep_average(sig, tr, condition):
    m, time = tr["minima"], tr["time"]
    reps = []
    for i in range(len(m) - 1):
        s_idx, e_idx = m[i], m[i + 1]
        if e_idx > len(sig):
            e_idx = len(sig)
        if s_idx >= len(sig):
            break
        rep_t = time[s_idx:e_idx]
        if len(rep_t) < 2:
            continue
        rep_t_norm = (rep_t - rep_t[0]) / (rep_t[-1] - rep_t[0])
        if "rest" in condition.lower():
            rep_flex = tr["flex"][s_idx:e_idx]
            above = np.where(rep_flex > np.max(rep_flex) - 5.0)[0]
            if len(above) >= 2 and above[0] > 0 and above[-1] < len(rep_flex) - 1:
                s_hold, e_hold = above[0], above[-1]
                rep_t_norm = np.concatenate(
                    [
                        np.linspace(0, 0.33, s_hold + 1)[:-1],
                        np.linspace(0.33, 0.67, e_hold - s_hold + 1)[:-1],
                        np.linspace(0.67, 1.0, len(rep_flex) - e_hold),
                    ]
                )
        reps.append(
            interp1d(rep_t_norm, sig[s_idx:e_idx], kind="linear", fill_value="extrapolate")(np.linspace(0, 1, 101))
        )
    return np.mean(reps, axis=0) if reps else None, len(reps)


def rule_l0(lig, L_start, L_max):
    e0, ep = L0_RULES[lig]
    cand = {}
    if e0 is not None:
        cand["start"] = L_start / (1.0 + e0)
    if ep is not None:
        cand["max"] = L_max / (1.0 + ep)
    term = max(cand, key=cand.get)
    return cand[term], term


def short_condition(condition, prefix):
    return condition.replace(prefix + "_", "").replace("_right", "").replace("_left", "")
