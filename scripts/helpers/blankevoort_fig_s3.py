"""Figure S3: Elastic Blankevoort (1991) piecewise fits to De Vita NLSR curves."""

import os
import sys

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.optimize import minimize

_SCRIPTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from common import BENCH, FIGS, TABLES, props_of_record

BUNDLE_NAMES = {
    "pRCL": "Posterior Radial Collateral Ligament",
    "LUCL": "Lateral Ulnar Collateral Ligament",
    "aaUCL": "Anterior Anterior UCL",
    "caUCL": "Central Anterior UCL",
    "paUCL": "Posterior Anterior UCL",
    "pUCL": "Posterior UCL",
    "pmCAP": "Posteromedial Capsule",
    "plCAP": "Posterolateral Capsule",
}


def devita_stress(eps: float, alpha: float, beta: float, K: float) -> float:
    if eps <= 0:
        return 0.0

    def integrand(x):
        term_dist = alpha * (beta ** -alpha) * (x ** (alpha - 1.0)) * np.exp(-((x / beta) ** alpha))
        term_mech = K * (eps - x)
        return term_dist * term_mech

    val, _ = quad(integrand, 0.0, eps, limit=200, epsabs=1e-9, epsrel=1e-7)
    return max(val, 0.0)


def devita_force(eps_arr: np.ndarray, props: dict) -> np.ndarray:
    return np.array([devita_stress(e, props["alpha"], props["beta"], props["K"]) * props["area"] for e in eps_arr])


def blankevoort_force(eps_arr: np.ndarray, k_lin: float, eps_t: float) -> np.ndarray:
    forces = np.zeros_like(eps_arr)
    mask_toe = (eps_arr > 0) & (eps_arr <= 2.0 * eps_t)
    mask_lin = eps_arr > 2.0 * eps_t
    forces[mask_toe] = (k_lin / (4.0 * eps_t)) * (eps_arr[mask_toe] ** 2)
    forces[mask_lin] = k_lin * (eps_arr[mask_lin] - eps_t)
    return forces


def _default_params(bundles):
    record = props_of_record()
    bl_path = os.path.join(TABLES, "Blankevoort_Parameters.xlsx")
    eps_max_map = {}
    if os.path.exists(bl_path):
        bl = pd.read_excel(bl_path).set_index("Structure")
        eps_max_map = {st: float(bl.loc[st, "Fit_range_max_strain"]) for st in bl.index}
    return {
        st: {
            "alpha": record[st]["alpha"],
            "beta": record[st]["beta"],
            "K": record[st]["K"],
            "area": record[st]["area"],
            "eps_max": eps_max_map.get(st, 0.05),
        }
        for st in bundles
    }


def generate_fig_s3(fitted_params=None, params=None, out_dir=None, bundles=BENCH):
    out_dir = out_dir or os.path.join(FIGS, "manuscript_figures")
    os.makedirs(out_dir, exist_ok=True)
    params = params or _default_params(bundles)

    print("Generating Figure S3 Blankevoort vs De Vita NLSR curves...")
    fit_results = {}

    for lig in bundles:
        props = params[lig]
        eps_max = props["eps_max"]
        eps_grid = np.linspace(0.0, eps_max, 300)
        y_devita = devita_force(eps_grid, props)

        if fitted_params and lig in fitted_params:
            k_fit, et_fit = fitted_params[lig]
        else:
            def objective(p):
                return np.sum((blankevoort_force(eps_grid, p[0], p[1]) - y_devita) ** 2)

            k0 = props["K"] * props["area"] * 0.5
            et0 = eps_max / 2.0
            opt = minimize(objective, [k0, et0], bounds=[(5.0, 3500.0), (0.001, 0.15)], method="L-BFGS-B")
            k_fit, et_fit = float(opt.x[0]), float(opt.x[1])

        y_blank = blankevoort_force(eps_grid, k_fit, et_fit)
        residuals = y_devita - y_blank
        ss_res = np.sum(residuals ** 2)
        ss_tot = np.sum((y_devita - np.mean(y_devita)) ** 2)
        r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 1.0
        rmse = np.sqrt(np.mean(residuals ** 2))
        mae = np.mean(np.abs(residuals))

        fit_results[lig] = {
            "eps_grid": eps_grid,
            "eps_pct": eps_grid * 100.0,
            "y_devita": y_devita,
            "y_blank": y_blank,
            "residuals": residuals,
            "k_fit": k_fit,
            "et_fit": et_fit,
            "trans_pct": 2.0 * et_fit * 100.0,
            "r2": r2,
            "rmse": rmse,
            "mae": mae,
            "eps_max_pct": eps_max * 100.0,
        }
        print(f"  {lig:6s} | k_lin = {k_fit:7.2f} N | eps_t = {et_fit:.4f} (2*eps_t = {2.0 * et_fit * 100.0:5.2f}%) | R2 = {r2:.4f} | RMSE = {rmse:.4f} N")

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.labelweight": "bold",
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "lines.linewidth": 2.2,
        "axes.linewidth": 1.6,
        "axes.edgecolor": "#000000",
        "axes.grid": True,
        "grid.color": "#EDEDED",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "grid.alpha": 0.75,
    })

    fig = plt.figure(figsize=(18, 20), facecolor="#FFFFFF")
    fig.suptitle(
        "Figure S3: Elastic Blankevoort (1991) Piecewise Constitutive Fits to DeVita NLSR Quasi-Static Curves & Residuals\n"
        "Comparison across All Eight Primary Elbow Ligament and Capsular Bundles",
        fontsize=15, fontweight="bold", y=0.992,
    )

    outer_gs = gridspec.GridSpec(4, 2, hspace=0.34, wspace=0.24, left=0.06, right=0.96, top=0.955, bottom=0.04)

    for idx, lig in enumerate(bundles):
        data = fit_results[lig]
        row, col = divmod(idx, 2)

        inner_gs = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer_gs[row, col], height_ratios=[3.0, 1.1], hspace=0.12)
        ax_top = fig.add_subplot(inner_gs[0])
        ax_bot = fig.add_subplot(inner_gs[1], sharex=ax_top)

        eps_pct = data["eps_pct"]
        ax_top.plot(eps_pct, data["y_devita"], color="#1F77B4", lw=2.5, label=r"DeVita NLSR Quasi-Static ($F_{\mathrm{NLSR}}$)")
        ax_top.plot(eps_pct, data["y_blank"], color="#D62728", ls="--", lw=2.3, label=r"Calibrated Blankevoort ($F_{\mathrm{Blank}}$)")

        trans_pct = data["trans_pct"]
        if trans_pct <= data["eps_max_pct"]:
            ax_top.axvline(trans_pct, color="#555555", ls=":", lw=1.5, alpha=0.9)
            ax_top.axvspan(0, trans_pct, color="#F0F4F8", alpha=0.55, zorder=0)
        else:
            ax_top.axvspan(0, data["eps_max_pct"], color="#F0F4F8", alpha=0.55, zorder=0)

        ax_top.set_title(f"({chr(97 + idx)}) {lig} — {BUNDLE_NAMES[lig]}", fontsize=11.5, fontweight="bold", pad=7, loc="left")
        ax_top.set_ylabel(r"Tensile Force $F$ (N)", fontsize=11, fontweight="bold")
        ax_top.spines["top"].set_visible(False)
        ax_top.spines["right"].set_visible(False)
        ax_top.tick_params(labelbottom=False, labelsize=9.5)

        y_max = max(max(np.max(data["y_devita"]), np.max(data["y_blank"])) * 1.25, 2.5)
        ax_top.set_ylim(0, y_max)
        ax_top.yaxis.set_major_locator(ticker.LinearLocator(numticks=6))
        ax_top.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.1f"))

        box_text = (
            rf"$k_{{\mathrm{{lin}}}} = {data['k_fit']:.1f}\ \mathrm{{N}}$" + "\n" +
            rf"$\varepsilon_t = {data['et_fit']:.4f}\quad (2\varepsilon_t = {trans_pct:.2f}\%)$" + "\n" +
            rf"$R^2 = {data['r2']:.4f},\quad \mathrm{{RMSE}} = {data['rmse']:.3f}\ \mathrm{{N}}$"
        )
        ax_top.text(
            0.04, 0.92, box_text, transform=ax_top.transAxes, fontsize=9.0, fontweight="bold",
            verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFFFFF", edgecolor="#AAAAAA", alpha=0.92, lw=1.0),
        )

        if idx == 0:
            ax_top.legend(loc="lower right", frameon=True, framealpha=0.92, facecolor="#FFFFFF", edgecolor="#CCCCCC", fontsize=8.5)

        ax_bot.plot(eps_pct, data["residuals"], color="#2CA02C", lw=1.8, label="Residual")
        ax_bot.axhline(0.0, color="#333333", lw=1.0, ls="-")
        ax_bot.set_ylabel(r"Residual (N)", fontsize=10, fontweight="bold")
        ax_bot.set_xlabel(r"Tensile Strain $\varepsilon$ (%)", fontsize=11, fontweight="bold")
        ax_bot.spines["top"].set_visible(False)
        ax_bot.spines["right"].set_visible(False)
        ax_bot.tick_params(labelsize=9.5)

        max_res = max(0.15, np.max(np.abs(data["residuals"])) * 1.35)
        ax_bot.set_ylim(-max_res, max_res)
        ax_bot.yaxis.set_major_locator(ticker.LinearLocator(numticks=5))
        ax_bot.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))
        ax_bot.set_xlim(0, data["eps_max_pct"] * 1.02)

    p_png = os.path.join(out_dir, "Fig_S3_Blankevoort_Fits_and_Residuals_8_Structures.png")
    p_svg = os.path.join(out_dir, "Fig_S3_Blankevoort_Fits_and_Residuals_8_Structures.svg")
    fig.savefig(p_png, dpi=300, bbox_inches="tight")
    fig.savefig(p_svg, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {p_png}")


if __name__ == "__main__":
    generate_fig_s3()
