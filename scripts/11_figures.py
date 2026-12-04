"""Render manuscript figures, stacked waveform plots, paired comparisons, and Figure S3."""

import os
import sys

import pandas as pd

from common import BENCH, CROSS, FIGS, MOT_ROOT, SIM, TABLES, blankevoort_params, props_of_record
from helpers import blankevoort_fig_s3, generate_figures, generate_paired_plots, generate_stacked_plots


def fig_s3():
    bl = pd.read_excel(os.path.join(TABLES, "Blankevoort_Parameters.xlsx")).set_index("Structure")
    record = props_of_record()
    params = {
        st: dict(
            alpha=record[st]["alpha"],
            beta=record[st]["beta"],
            K=record[st]["K"],
            area=record[st]["area"],
            eps_max=float(bl.loc[st, "Fit_range_max_strain"]),
        )
        for st in BENCH
    }
    fitted = {st: (float(bl.loc[st, "k_N"]), float(bl.loc[st, "eps_t"])) for st in BENCH}
    blankevoort_fig_s3.generate_fig_s3(
        fitted_params=fitted,
        params=params,
        out_dir=os.path.join(FIGS, "manuscript_figures"),
        bundles=list(BENCH),
    )


def main():
    include_composite = "--composite" in sys.argv
    generate_figures.main(
        cross_dir=CROSS,
        tables_dir=TABLES,
        sim_dir=SIM,
        mot_root=MOT_ROOT,
        fig_dir=FIGS,
        include_stacked=False,
        include_composite=include_composite,
    )
    generate_stacked_plots.generate_all_plots(
        data_dir=CROSS,
        out_dir=os.path.join(FIGS, "stacked_neon_plots"),
    )
    generate_paired_plots.main(
        data_dir=CROSS,
        out_dir=os.path.join(FIGS, "stacked_neon_plots", "paired_groups"),
    )
    fig_s3()


if __name__ == "__main__":
    main()
