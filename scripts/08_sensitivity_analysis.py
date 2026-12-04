"""Global Sobol sensitivity analysis (Table 5) and OAT tornado sweeps (Fig. 10)."""

import os

import pandas as pd

from common import BENCH, CROSS, FIGS, SIM, SUBJECTS, TABLES, model_l0, props_of_record
from helpers.oat_sensitivity import run_oat_sweeps_and_tornado
from helpers.run_gsa import run_gsa


def table5():
    run_gsa(
        cross_dir=CROSS,
        tables_dir=TABLES,
        ligament_props=props_of_record(),
        structures=BENCH,
    )


def oat():
    tornado_dir = os.path.join(FIGS, "sensitivity_tornado")
    os.makedirs(tornado_dir, exist_ok=True)
    record = props_of_record()
    lig_props = {
        st: {k: record[st][k] for k in ("alpha", "beta", "K", "eta", "area", "F_uts")}
        for st in BENCH
    }
    subj_meta = [(name, folder, f"{name} Bicep_Lengths.xlsx") for _, name, folder, _ in SUBJECTS]
    subj_l0 = {name: {st: model_l0(sid)[st] for st in BENCH} for sid, name, _, _ in SUBJECTS}
    dfs = {
        name: pd.ExcelFile(os.path.join(SIM, folder, "Analysis Results", f"{name} Bicep_Lengths.xlsx"))
        for _, name, folder, _ in SUBJECTS
    }
    tornado, multilevel = run_oat_sweeps_and_tornado(
        dfs,
        ligament_props=lig_props,
        subject_l0=subj_l0,
        subjects=subj_meta,
        tornado_dir=tornado_dir,
    )
    tornado["Low_Deviation_pct"] = (tornado.Low_Force_N - tornado.Baseline_Force_N) / tornado.Baseline_Force_N * 100
    tornado["High_Deviation_pct"] = (tornado.High_Force_N - tornado.Baseline_Force_N) / tornado.Baseline_Force_N * 100
    with pd.ExcelWriter(os.path.join(TABLES, "OAT_Sweeps_All_Structures.xlsx")) as w:
        tornado.to_excel(w, sheet_name="OAT_Tornado_Sweeps", index=False)
        multilevel.to_excel(w, sheet_name="OAT_MultiLevel_Sweeps", index=False)


def main():
    table5()
    oat()


if __name__ == "__main__":
    main()
