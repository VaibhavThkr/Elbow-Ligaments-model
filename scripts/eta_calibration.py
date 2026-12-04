"""Dynamic viscosity (eta*) calibration via Brent root finding."""
import numpy as np
import pandas as pd
from scipy import optimize, signal

from common import SUBJECTS, TEMPO_DURATIONS, load_trial, nlsr_components, rep_average, strain_signals, trials

CALIBRATED = ["pRCL", "LUCL", "aaUCL", "caUCL", "paUCL", "pUCL", "pmCAP", "plCAP", "aAL", "pAL"]
INHERIT = {"aRCL": "pRCL", "cRCL": "pRCL", "ALCL": "pRCL", "tUCL": "pUCL", "amCAP": "pmCAP", "alCAP": "plCAP"}
REFERENCE = {
    "pRCL": 4.99, "LUCL": 6.19, "aaUCL": 6.94, "caUCL": 6.22, "paUCL": 6.49,
    "pUCL": 18.99, "pmCAP": 6.87, "plCAP": 7.12, "aAL": 4.70, "pAL": 6.71,
}

RISE = 1.30
DT_REF = 0.01
FILTER_HZ, FILTER_ORDER = 6.0, 4
DT_FAST = TEMPO_DURATIONS["fast"] / 100.0
BRACKET = (0.01, 150.0)


def cohort_fast_trajectory(structures):
    curves = {st: [] for st in structures}
    for sid, _name, folder, _prefix in SUBJECTS:
        cond = [c for c in trials(folder) if "nor_fast" in c]
        if len(cond) != 1:
            raise RuntimeError(f"{sid}: expected one nor_fast trial, found {cond}")
        tr = load_trial(folder, cond[0])
        for st in structures:
            L, _, _ = strain_signals(tr, st, 1.0)
            curves[st].append(rep_average(L, tr, cond[0])[0])
    return {st: np.mean(c, axis=0) for st, c in curves.items()}


def eta_star(l0, props):
    """Calibrate eta* (MPa*s) so peak total force = 1.30 * peak elastic force on cohort-mean Fast cycle."""
    traj = cohort_fast_trajectory(CALIBRATED)
    b, a = signal.butter(FILTER_ORDER, FILTER_HZ, fs=1.0 / DT_FAST, btype="lowpass")
    out, rows = {}, []
    for st in CALIBRATED:
        L0 = float(np.mean([l0[sid][st] for sid, *_ in SUBJECTS]))
        Lf = signal.filtfilt(b, a, traj[st])
        eps, epsdot = (Lf - L0) / L0, np.gradient(Lf, DT_REF) / L0
        forces = lambda eta: nlsr_components(eps, epsdot, dict(props[st], eta=eta))
        fe_max = float(forces(0.0)[1].max())
        if fe_max <= 0:
            raise RuntimeError(f"{st}: zero elastic force on cohort-mean Fast trajectory")
        root = optimize.brentq(lambda e: forces(e)[0].max() - RISE * fe_max, *BRACKET, xtol=1e-10)
        out[st] = round(root, 2)
        ft, _, fv = forces(out[st])
        i = int(np.argmax(ft))
        rows.append(dict(
            Structure=st,
            L0_cohort_mean_mm=L0 * 1000,
            Peak_strain_pct=float(eps.max() * 100),
            Peak_elastic_force_N=fe_max,
            eta_unrounded_MPa_s=root,
            eta_MPa_s=out[st],
            Peak_total_force_N=float(ft[i]),
            Rise_over_elastic_pct=(ft[i] / fe_max - 1) * 100,
            Viscous_force_at_peak_N=float(fv[i]),
        ))
    return out, pd.DataFrame(rows)
