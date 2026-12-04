"""Verify workbook schema, L0 calibration rule compliance, and path continuity."""
import glob
import os
import sys

import numpy as np
import pandas as pd

from common import CROSS, L0_RULES, MOT_ROOT, SIM, SUBJECTS, TABLES, model_l0, read_sto, rule_l0

JUMP_MM = 2.0
VARS = ["Forces", "Lengths", "Strains", "StrainRates"]
EXPECTED_SHEETS = [
    "aRCL", "cRCL", "pRCL", "LUCL", "aaUCL", "caUCL", "paUCL", "pUCL", "tUCL",
    "pmCAP", "plCAP", "amCAP", "alCAP", "aAL", "pAL", "ALCL", "QL", "OC",
]


def main():
    schema_rows = []
    for sid, name, folder, _ in SUBJECTS:
        for var in VARS:
            p = os.path.join(SIM, folder, "Analysis Results", f"{name} Bicep_{var}.xlsx")
            xl = pd.ExcelFile(p)
            missing = [s for s in EXPECTED_SHEETS if s not in xl.sheet_names]
            schema_rows.append(dict(File=f"{sid} {var}", Missing_sheets=", ".join(missing), OK=len(missing) == 0))
    for var in VARS:
        p = os.path.join(CROSS, f"Bicep_CrossSubject_{var}.xlsx")
        xl = pd.ExcelFile(p)
        missing = [s for s in EXPECTED_SHEETS if s not in xl.sheet_names]
        schema_rows.append(dict(File=f"Cross {var}", Missing_sheets=", ".join(missing), OK=len(missing) == 0))
    df_schema = pd.DataFrame(schema_rows)

    chk = []
    for sid, name, folder, _ in SUBJECTS:
        x = pd.ExcelFile(os.path.join(SIM, folder, "Analysis Results", f"{name} Bicep_Lengths.xlsx"))
        l0 = model_l0(sid)
        for lig in L0_RULES:
            d = pd.read_excel(x, lig).drop(columns="Cycle %")
            want, term = rule_l0(lig, float(d.iloc[0].mean()), float(d.values.max()))
            chk.append(dict(
                Participant=sid,
                Structure=lig,
                Binding_term=term,
                Model_L0_mm=l0[lig] * 1000,
                Rule_L0_mm=want * 1000,
                Diff_um=(l0[lig] - want) * 1e6,
            ))
    dc = pd.DataFrame(chk)

    cont = []
    for sid, _name, folder, _ in SUBJECTS:
        for sto in sorted(glob.glob(os.path.join(SIM, folder, "Analysis Results", "*", "*_MuscleAnalysis_Length.sto"))):
            trial = os.path.basename(os.path.dirname(sto))
            mot = os.path.join(MOT_ROOT, folder, "Motion files", f"{trial}.mot")
            if not os.path.exists(mot):
                continue
            L = read_sto(sto)
            q = read_sto(mot)
            flex = np.interp(L.time, q.time, q.elbow_flex_r)
            for lig in L0_RULES:
                x = L[f"{lig}_m"].values * 1000
                dx = np.abs(np.diff(x))
                j = int(np.argmax(dx))
                cont.append(dict(
                    Participant=sid,
                    Trial=trial,
                    Structure=lig,
                    Max_step_mm=float(dx[j]),
                    Flexion_at_step_deg=float(flex[j]),
                    Peak_flexion_deg=float(flex.max()),
                    Path_failure=bool(dx[j] > JUMP_MM),
                ))
    dpc = pd.DataFrame(cont)
    bad = dpc[dpc.Path_failure] if len(dpc) else dpc
    print(f"Path continuity: {len(bad)} structure-trials with single-sample step > {JUMP_MM} mm ({len(dpc)} checked)")
    print(f"L0 rule check: max |model - rule| = {dc.Diff_um.abs().max():.2e} um across {len(dc)} entries")
    print(f"Workbook layout: {int(df_schema.OK.sum())}/{len(df_schema)} workbooks complete")

    with pd.ExcelWriter(os.path.join(TABLES, "Verification_Workbooks.xlsx")) as w:
        dc.to_excel(w, sheet_name="L0_rule_check", index=False)
        dpc.to_excel(w, sheet_name="Path_continuity", index=False)
        df_schema.to_excel(w, sheet_name="Workbook_schema", index=False)

    if dc.Diff_um.abs().max() > 1e-3 or not df_schema.OK.all():
        print("FAILED")
        sys.exit(1)


if __name__ == "__main__":
    main()
