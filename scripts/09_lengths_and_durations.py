"""Export repetition-averaged lengths, cycle durations, and tempo kinematics summary."""

import os

import pandas as pd

from common import (
    MODELS,
    MOT_ROOT,
    SIM,
    SUBJECTS,
    TABLES,
    TEMPO_DURATIONS,
    find_rep_boundaries,
    props_of_record,
    read_opensim_storage,
    short_condition,
    trials,
)
from helpers.export_rep_lengths import export_lengths_and_durations

TEMPO_NAMES = {"fast": "Fast", "med": "Medium", "slow": "Slow"}


def tempo_kinematics():
    reps = []
    for sid, _name, folder, prefix in SUBJECTS:
        for condition in trials(folder):
            mot = read_opensim_storage(os.path.join(MOT_ROOT, folder, "Motion files", f"{condition}.mot"))
            col = "elbow_flex_r" if "right" in condition.lower() else "elbow_flex_l"
            q, t = mot[col].values, mot["time"].values
            m = find_rep_boundaries(mot[col])
            for i, (a, b) in enumerate(zip(m[:-1], m[1:]), start=1):
                seg, dur = q[a:b + 1], t[b] - t[a]
                reps.append(dict(
                    Participant=sid,
                    Trial=condition,
                    Condition=short_condition(condition, prefix),
                    Rep=i,
                    Cycle_duration_s=dur,
                    Start_flexion_deg=seg[0],
                    Peak_flexion_deg=seg.max(),
                    End_flexion_deg=seg[-1],
                    ROM_deg=seg.max() - min(seg[0], seg[-1]),
                    Angular_velocity_deg_s=2.0 * (seg.max() - seg[0]) / dur,
                ))
    r = pd.DataFrame(reps)
    rows = []
    for cond, d in r.groupby("Condition", sort=False):
        tempo = cond.split("_")[1]
        row = dict(
            Condition=cond,
            Tempo=TEMPO_NAMES[tempo],
            n_participants=d.Participant.nunique(),
            n_reps=len(d),
            Nominal_duration_s=TEMPO_DURATIONS[tempo],
        )
        for c in ("Cycle_duration_s", "Angular_velocity_deg_s", "ROM_deg", "Peak_flexion_deg"):
            row[f"{c}_mean"], row[f"{c}_SD"] = d[c].mean(), d[c].std(ddof=1)
        rows.append(row)
    summ = pd.DataFrame(rows)
    defs = pd.DataFrame({
        "Quantity": [
            "Repetition", "Cycle_duration_s", "Angular_velocity_deg_s",
            "ROM_deg", "Peak_flexion_deg", "Pooling", "Nominal_duration_s",
        ],
        "Definition": [
            "between consecutive flexion minima (find_rep_boundaries)",
            "time between the two minima",
            "2 x (peak - start flexion) / cycle duration",
            "peak - min(start, end flexion)",
            "maximum elbow flexion in the repetition",
            "mean and SD over all repetitions of all participants of the condition",
            "TEMPO_DURATIONS (nominal cycle durations used by Tables 5 and 6)",
        ],
    })
    with pd.ExcelWriter(os.path.join(TABLES, "Tempo_Kinematics.xlsx")) as w:
        summ.to_excel(w, sheet_name="Tempo_summary", index=False)
        r.to_excel(w, sheet_name="Repetitions", index=False)
        defs.to_excel(w, sheet_name="Definitions", index=False)


def main():
    export_lengths_and_durations(
        model_dir=MODELS,
        sim_dir=SIM,
        tables_dir=TABLES,
        mot_root=MOT_ROOT,
        props=props_of_record(),
    )
    tempo_kinematics()


if __name__ == "__main__":
    main()
