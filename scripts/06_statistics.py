"""Cohort repeated-measures ANOVA, Greenhouse-Geisser corrections, and Holm post-hoc tests."""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
from scipy.linalg import helmert

from common import SIM, SUBJECTS, TABLES
from helpers import cohort_statistics

TEMPOS = ["fast", "med", "slow"]


def gg(Y, C):
    """Return (F, df1, df2, GG epsilon, p_GG) for orthonormal contrast matrix C."""
    Z = Y @ C.T
    n, p = Z.shape
    S = np.cov(Z, rowvar=False).reshape(p, p)
    eps = float(min(1.0, max(1.0 / p, np.trace(S) ** 2 / (p * np.trace(S @ S)))))
    zbar = Z.mean(0)
    F = (n * np.sum(zbar ** 2) / p) / (np.sum((Z - zbar) ** 2) / (p * (n - 1)))
    return F, p, p * (n - 1), eps, float(stats.f.sf(F, p * eps, p * (n - 1) * eps))


def omnibus_gg(df_nor, ligs):
    rows = []
    for col in ["Peak_Force_N", "Peak_Strain_pct", "Peak_StrainRate_s1", "Mean_Force_N"]:
        piv = df_nor.pivot_table(index="Subject", columns=["Ligament", "Tempo"], values=col)
        Y = np.stack([piv[(l, t)].values for l in ligs for t in TEMPOS], 1)
        Cl, Ct = helmert(len(ligs)), helmert(3)
        Jl, Jt = np.ones((1, len(ligs))) / np.sqrt(len(ligs)), np.ones((1, 3)) / np.sqrt(3)
        for src, C in (("Ligament", np.kron(Cl, Jt)), ("Tempo", np.kron(Jl, Ct)), ("Ligament:Tempo", np.kron(Cl, Ct))):
            F, d1, d2, eps, pgg = gg(Y, C)
            rows.append(dict(Dependent=col, Source=src, F_contrast=F, Num_DF=d1, Den_DF=d2, GG_epsilon=eps, p_GG=pgg))
    return pd.DataFrame(rows)


def main():
    df_all = cohort_statistics.load_all_cohort_data(SIM)
    df_nor = df_all[(df_all.Condition == "nor") & (df_all.Is_Primary)].copy()
    desc = cohort_statistics.compute_descriptives(df_all)
    omni = cohort_statistics.run_omnibus_anova(df_nor)
    per_lig, posthoc = cohort_statistics.run_per_ligament_anova(df_nor)
    cond = cohort_statistics.run_condition_analysis(df_all)
    omni_gg = omnibus_gg(df_nor, cohort_statistics.PRIMARY_LIGAMENTS)

    names = {
        "Peak Dynamic Force (N)": "Peak_Force_N",
        "Peak Strain (%)": "Peak_Strain_pct",
        "Peak Strain Rate (s^-1)": "Peak_StrainRate_s1",
        "Mean Cycle Force (N)": "Mean_Force_N",
    }
    omni["Dependent"] = omni.Dependent_Variable.map(names)
    omni = omni.merge(omni_gg[["Dependent", "Source", "F_contrast", "GG_epsilon", "p_GG"]], on=["Dependent", "Source"], how="left")
    if (omni.F_contrast - omni["F Value"]).abs().max() > 1e-6:
        print("FAILED: contrast F does not match AnovaRM F")
        sys.exit(1)
    omni = omni.drop(columns=["F_contrast", "Dependent"])

    t4 = pd.read_excel(os.path.join(TABLES, "Table4_Participant_and_Cohort_Peaks.xlsx"), sheet_name="All_Participant_Peaks_Unrounded")
    sid = {name: s for s, name, _, _ in SUBJECTS}
    m = df_all.assign(Participant=df_all.Subject.map(sid), Cond=df_all.Trial).merge(
        t4, left_on=["Participant", "Cond", "Ligament"], right_on=["Participant", "Condition", "Ligament"]
    )
    dmax = float((m.Peak_Force_N - m.Peak_Total_Force_N).abs().max())
    print(f"peaks vs Table 4 (unrounded): {len(m)} rows, max |diff| = {dmax:.2e} N")

    with pd.ExcelWriter(os.path.join(TABLES, "Statistics_Cohort_Inferential.xlsx")) as w:
        omni.to_excel(w, sheet_name="Omnibus_Ligament_x_Tempo", index=False)
        per_lig.to_excel(w, sheet_name="PerStructure_Tempo_ANOVA", index=False)
        posthoc.to_excel(w, sheet_name="PostHoc_Tempo_Pairwise", index=False)
        cond.to_excel(w, sheet_name="Condition_x_Tempo", index=False)
        desc.to_excel(w, sheet_name="Descriptives", index=False)
        df_all.to_excel(w, sheet_name="Peaks_Unrounded", index=False)
    if dmax > 1e-9:
        print("FAILED: statistics peaks differ from Table 4")
        sys.exit(1)


if __name__ == "__main__":
    main()
