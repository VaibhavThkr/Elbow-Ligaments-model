"""Compile calibrated constitutive, geometric, and Blankevoort parameters into one table."""
import os

import numpy as np
import pandas as pd

from common import (L0_RULE_SOURCE, L0_RULES, SUBJECTS, TABLE2_F_UTS, TABLES, blankevoort_params, calibrated_eta,
                    inputs_parameters, model_l0, props_of_record)


def main():
    record = props_of_record()
    from_inputs = inputs_parameters()
    bl = blankevoort_params()
    eta_cal = calibrated_eta()
    eta_src = {}
    if eta_cal:
        e = pd.read_excel(os.path.join(TABLES, "Eta_Calibration.xlsx"), sheet_name="Eta_used")
        eta_src = {r.Structure: f"{r.Source} (Eta_Calibration.xlsx)" for r in e.itertuples()}
    l0s = {sid: model_l0(sid) for sid, *_ in SUBJECTS}
    rows = []
    for st, p in record.items():
        if st == "RCL":
            continue
        vals = [l0s[sid][st] * 1000 for sid, *_ in SUBJECTS]
        e0, ep = L0_RULES[st]
        row = dict(
            Structure=st,
            K_MPa=p["K"],
            alpha=p["alpha"],
            beta=p["beta"],
            eta_MPa_s=p["eta"],
            Area_mm2=p["area"],
            Force_ceiling_N=p["F_uts"],
            NLSR_source="inputs workbook" if st in from_inputs else "baseline model parameters",
            eta_source=eta_src.get(st, "baseline parameters"),
            Force_ceiling_source="Table 2 (Regan 1991)" if st in TABLE2_F_UTS else "baseline model parameters",
            L0_rule_eps0=e0,
            L0_rule_eps_peak=ep,
            L0_rule_source=L0_RULE_SOURCE[st],
            **{f"L0_{sid}_mm": v for (sid, *_), v in zip(SUBJECTS, vals)},
            L0_mean_mm=float(np.mean(vals)),
            L0_SD_mm=float(np.std(vals, ddof=1)),
        )
        if st in bl:
            row.update(
                Blankevoort_k_N=bl[st]["k"],
                Blankevoort_eps_t=bl[st]["eps_t"],
                Blankevoort_c_Ns=bl[st]["c"],
                Blankevoort_source="fitted to NLSR (07_blankevoort_comparison.py)",
            )
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_excel(os.path.join(TABLES, "Calibrated_Parameters.xlsx"), sheet_name="Parameters", index=False)
    print(df[["Structure", "K_MPa", "eta_MPa_s", "Area_mm2", "Force_ceiling_N", "L0_mean_mm", "L0_SD_mm"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
