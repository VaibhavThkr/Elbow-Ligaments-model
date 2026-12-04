"""Fit Blankevoort models, compute Table 6, and run per-participant model comparison ANOVA."""
import os

import numpy as np
import pandas as pd
from scipy import signal, stats
from scipy.linalg import helmert
from scipy.optimize import brentq, least_squares
from statsmodels.stats.anova import AnovaRM

from common import (BENCH, SIM, SUBJECTS, TABLES, TEMPO_DURATIONS, blankevoort_damped, blankevoort_elastic,
                    cohort_l0, load_trial, model_l0, nlsr_components, props_of_record,
                    rep_average, short_condition, strain_signals, trials)

TEMPOS = [("fast", "Fast"), ("med", "Medium"), ("slow", "Slow")]
MODELS = ["NLSR", "Blankevoort_Damped", "Blankevoort_Elastic"]
COMPARE = BENCH


def lowpass(L, dt, fc=6.0):
    fs = 1.0 / dt
    b, a = signal.butter(4, fc / (0.5 * fs), btype="low")
    return signal.filtfilt(b, a, L, padlen=min(15, len(L) - 1))


def cohort_kinematics(st, L0):
    out = {}
    for t, _ in TEMPOS:
        L = np.mean([
            pd.read_excel(os.path.join(SIM, folder, "Analysis Results", f"{name} Bicep_Lengths.xlsx"), st)[f"nor_{t}"].values
            for _, name, folder, _ in SUBJECTS
        ], axis=0)
        dt = TEMPO_DURATIONS[t] / 100.0
        Lf = lowpass(L, dt)
        out[t] = ((Lf - L0) / L0, np.gradient(Lf, dt) / L0)
    return out


def fit_blankevoort(p, eps_max):
    g = np.linspace(0.0, eps_max, 250)
    y = nlsr_components(g, np.zeros_like(g), p)[1]
    best = None
    for k0 in np.geomspace(10, 3000, 12):
        for e0 in np.geomspace(0.002, 0.12, 12):
            r = least_squares(
                lambda q: blankevoort_elastic(g, q[0], q[1]) - y,
                [k0, e0],
                bounds=([5.0, 0.001], [3000.0, 0.15]),
                x_scale=[100.0, 0.01],
            )
            if best is None or r.cost < best.cost:
                best = r
    k, et = map(float, best.x)
    res = blankevoort_elastic(g, k, et) - y
    r2 = 1 - np.sum(res ** 2) / np.sum((y - y.mean()) ** 2)
    return k, et, float(r2), float(np.sqrt(np.mean(res ** 2)))


def gg_epsilon(Y, C):
    S = C @ np.cov(Y, rowvar=False) @ C.T
    p = C.shape[0]
    return float(min(1.0, max(1.0 / p, np.trace(S) ** 2 / (p * np.trace(S @ S)))))


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def main():
    props = props_of_record()
    L0c = cohort_l0(BENCH)

    par_rows, t6_rows = [], []
    for st in BENCH:
        p = props[st]
        kin = cohort_kinematics(st, L0c[st])
        eps_max = max(float(np.max(kin[t][0])) for t, _ in TEMPOS)
        k, et, r2, rmse = fit_blankevoort(p, eps_max)
        target = float(np.max(nlsr_components(*kin["med"], p)[0]))
        c = float(brentq(lambda cc: np.max(blankevoort_damped(*kin["med"], k, et, cc)) - target, 0.0, 500.0))
        par_rows.append(dict(
            Structure=st, Cohort_mean_L0_mm=L0c[st] * 1000, k_N=k, eps_t=et, c_Ns=c,
            Fit_range_max_strain=eps_max, R2=r2, RMSE_N=rmse, Toe_coefficient_N=k / (4.0 * et),
            k_and_eps_t_identifiable=bool(2.0 * et < eps_max),
        ))
        row = dict(Structure=st, c_Ns=c)
        for t, lab in TEMPOS:
            e, ed = kin[t]
            row[f"{lab}_E"] = float(np.max(blankevoort_elastic(e, k, et)))
            row[f"{lab}_D"] = float(np.max(blankevoort_damped(e, ed, k, et, c)))
            row[f"{lab}_NLSR"] = float(np.max(nlsr_components(e, ed, p)[0]))
        t6_rows.append(row)
    par = pd.DataFrame(par_rows)
    t6 = pd.DataFrame(t6_rows)
    par.to_excel(os.path.join(TABLES, "Blankevoort_Parameters.xlsx"), sheet_name="Blankevoort_Parameters", index=False)
    with pd.ExcelWriter(os.path.join(TABLES, "Table6_Model_Comparison_Cohort_Mean.xlsx")) as w:
        t6.round(2).to_excel(w, sheet_name="Table6", index=False)
        t6.to_excel(w, sheet_name="Table6_full_precision", index=False)

    bp = par.set_index("Structure")
    rows = []
    for sid, _name, folder, prefix in SUBJECTS:
        l0 = model_l0(sid)
        for condition in trials(folder):
            cond = short_condition(condition, prefix)
            if not cond.startswith("nor_"):
                continue
            tempo = dict(TEMPOS)[cond[4:]]
            tr = load_trial(folder, condition)
            for st in COMPARE:
                _, eps, rate = strain_signals(tr, st, l0[st])
                k, et, c = bp.loc[st, ["k_N", "eps_t", "c_Ns"]]
                sigs = {
                    "NLSR": nlsr_components(eps, rate, props[st])[0],
                    "Blankevoort_Damped": blankevoort_damped(eps, rate, k, et, c),
                    "Blankevoort_Elastic": blankevoort_elastic(eps, k, et),
                }
                for mdl, s in sigs.items():
                    rows.append(dict(
                        Participant=sid, Structure=st, Tempo=tempo, Model=mdl,
                        Peak_Force_N=float(np.max(rep_average(s, tr, condition)[0])),
                    ))
    df = pd.DataFrame(rows)

    tempos = [t for _, t in TEMPOS]
    aov_rows, ph_rows, cell_rows = [], [], []
    for st in COMPARE:
        sub = df[df.Structure == st]
        aov = AnovaRM(sub, depvar="Peak_Force_N", subject="Participant", within=["Model", "Tempo"]).fit().anova_table
        cube = (
            sub.pivot_table(index="Participant", columns=["Model", "Tempo"], values="Peak_Force_N")
            .reindex(columns=pd.MultiIndex.from_product([MODELS, tempos]))
        )
        Y = cube.values
        Ca, Cb = helmert(3), helmert(3)
        Ja, Jb = np.ones((1, 3)) / np.sqrt(3), np.ones((1, 3)) / np.sqrt(3)
        eps = {
            "Model": gg_epsilon(Y, np.kron(Ca, Jb)),
            "Tempo": gg_epsilon(Y, np.kron(Ja, Cb)),
            "Model:Tempo": gg_epsilon(Y, np.kron(Ca, Cb)),
        }
        for src, r in aov.iterrows():
            F, d1, d2, pr = r["F Value"], r["Num DF"], r["Den DF"], r["Pr > F"]
            aov_rows.append(dict(
                Structure=st, Source=src, F=F, Num_DF=d1, Den_DF=d2, p_uncorrected=pr,
                GG_epsilon=eps[src], p_GG=float(stats.f.sf(F, d1 * eps[src], d2 * eps[src])),
                Partial_eta_sq=F * d1 / (F * d1 + d2),
            ))
        fast = sub[sub.Tempo == "Fast"].pivot_table(index="Participant", columns="Model", values="Peak_Force_N")
        pairs = [("Blankevoort_Elastic", "NLSR"), ("Blankevoort_Damped", "NLSR"), ("Blankevoort_Damped", "Blankevoort_Elastic")]
        res = []
        for m1, m2 in pairs:
            d = fast[m1] - fast[m2]
            t_stat, p_raw = stats.ttest_rel(fast[m1], fast[m2])
            res.append(dict(
                Structure=st, Tempo="Fast", Contrast=f"{m1} - {m2}", Mean_Diff_N=d.mean(),
                SD_Diff_N=d.std(ddof=1), t=t_stat, DF=len(d) - 1, p_raw=p_raw, Cohen_dz=d.mean() / d.std(ddof=1),
            ))
        for r, ph in zip(res, holm([r["p_raw"] for r in res])):
            r["p_Holm"] = ph
            r["Significant_raw"] = bool(r["p_raw"] < 0.05)
            r["Significant_Holm"] = bool(ph < 0.05)
        ph_rows += res
        g = sub.groupby(["Model", "Tempo"]).Peak_Force_N.agg(["mean", "std"]).reset_index()
        g.insert(0, "Structure", st)
        cell_rows.append(g)

    omni = AnovaRM(df, depvar="Peak_Force_N", subject="Participant", within=["Model", "Tempo", "Structure"]).fit().anova_table
    cube = (
        df.pivot_table(index="Participant", columns=["Model", "Tempo", "Structure"], values="Peak_Force_N")
        .reindex(columns=pd.MultiIndex.from_product([MODELS, tempos, COMPARE]))
    )
    Y = cube.values
    C = {"Model": helmert(3), "Tempo": helmert(3), "Structure": helmert(len(COMPARE))}
    J = {
        "Model": np.ones((1, 3)) / np.sqrt(3),
        "Tempo": np.ones((1, 3)) / np.sqrt(3),
        "Structure": np.ones((1, len(COMPARE))) / np.sqrt(len(COMPARE)),
    }
    omni_rows = []
    for src, r in omni.iterrows():
        parts = src.split(":")
        Cfull = np.kron(
            np.kron(C["Model"] if "Model" in parts else J["Model"], C["Tempo"] if "Tempo" in parts else J["Tempo"]),
            C["Structure"] if "Structure" in parts else J["Structure"],
        )
        e = gg_epsilon(Y, Cfull)
        F, d1, d2 = r["F Value"], r["Num DF"], r["Den DF"]
        omni_rows.append(dict(
            Source=src, F=F, Num_DF=d1, Den_DF=d2, p_uncorrected=r["Pr > F"], GG_epsilon=e,
            p_GG=float(stats.f.sf(F, d1 * e, d2 * e)), Partial_eta_sq=F * d1 / (F * d1 + d2),
        ))

    t4 = pd.read_excel(os.path.join(TABLES, "Table4_Participant_and_Cohort_Peaks.xlsx"), sheet_name="All_Participant_Peaks_Unrounded")
    t4 = t4[t4.Condition.str.startswith("nor_")].assign(Tempo=lambda d: d.Tempo)
    m = df[df.Model == "NLSR"].merge(t4, left_on=["Participant", "Structure", "Tempo"], right_on=["Participant", "Ligament", "Tempo"])
    dmax = float((m.Peak_Force_N - m.Peak_Total_Force_N).abs().max())
    print(f"NLSR peaks vs Table 4: {len(m)} rows, max |diff| = {dmax:.2e} N")

    with pd.ExcelWriter(os.path.join(TABLES, "Model_Comparison_Participants_ANOVA.xlsx")) as w:
        pd.DataFrame(omni_rows).to_excel(w, sheet_name="Omnibus_Model_x_Tempo_x_Struct", index=False)
        pd.DataFrame(aov_rows).to_excel(w, sheet_name="RM_ANOVA_Model_x_Tempo", index=False)
        pd.DataFrame(ph_rows).to_excel(w, sheet_name="Fast_Tempo_Pairwise", index=False)
        pd.concat(cell_rows).to_excel(w, sheet_name="Cell_Means_SD", index=False)
        df.to_excel(w, sheet_name="Participant_Peak_Forces", index=False)
    if dmax > 1e-9:
        raise SystemExit("FAILED: NLSR peaks differ from Table 4")


if __name__ == "__main__":
    main()
