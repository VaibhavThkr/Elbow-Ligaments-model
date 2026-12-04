"""Compare OpenSim NLSR_Plugin ForceReporter output against the closed-form De Vita equation."""
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy import special

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "scripts"))
from common import nlsr_components  # noqa: E402

OPENSIM_CMD = os.environ.get("OPENSIM_CMD") or shutil.which("opensim-cmd") or "opensim-cmd"
PLUGIN_DLL = os.environ.get("NLSR_PLUGIN") or "NLSR_Plugin.dll"
PARAMS = os.path.join(REPO, "results", "tables", "Calibrated_Parameters.xlsx")
OUT = os.path.join(HERE, "output")
STRUCTURES = ["pRCL", "aaUCL"]
MAX_STRAIN = 0.3
PLUGIN_RULE_SHIFT = 0.01
DT = 0.001
PROTOCOL = [
    (0.0, 0.6, 0.00, 0.06, "Stretch"),
    (0.6, 1.6, 0.06, 0.06, "Hold"),
    (1.6, 2.2, 0.06, 0.03, "Release"),
    (2.2, 2.5, 0.03, 0.00, "Release"),
    (2.5, 3.0, 0.00, 0.00, "Slack"),
]


def parameters():
    d = pd.read_excel(PARAMS).set_index("Structure")
    return {
        st: dict(
            K=float(d.loc[st, "K_MPa"]),
            alpha=float(d.loc[st, "alpha"]),
            beta=float(d.loc[st, "beta"]),
            eta=float(d.loc[st, "eta_MPa_s"]),
            area=float(d.loc[st, "Area_mm2"]),
            F_uts=float(d.loc[st, "Force_ceiling_N"]),
            L0=float(d.loc[st, "L0_mean_mm"]) / 1000.0,
        )
        for st in STRUCTURES
    }


def protocol():
    t = np.round(np.arange(0.0, PROTOCOL[-1][1] + DT / 2, DT), 6)
    eps, rate, phase = np.zeros_like(t), np.zeros_like(t), np.empty(t.size, dtype=object)
    for i, ti in enumerate(t):
        for k, (a, b, ea, eb, name) in enumerate(PROTOCOL):
            if a <= ti < b or (k == len(PROTOCOL) - 1 and ti >= a):
                eps[i] = ea + (eb - ea) * (ti - a) / (b - a)
                rate[i] = (eb - ea) / (b - a)
                phase[i] = name
                break
    return t, eps, rate, phase


def devita(x, rate, p):
    x, rate = np.asarray(x, float), np.asarray(rate, float)
    pos = x > 0
    u = np.where(pos, (np.clip(x, 0, None) / p["beta"]) ** p["alpha"], 0.0)
    P = np.where(pos, 1.0 - np.exp(-u), 0.0)
    sp = 1.0 + 1.0 / p["alpha"]
    se = np.where(pos, p["K"] * (x * P - p["beta"] * special.gamma(sp) * special.gammainc(sp, u)), 0.0)
    sv = np.where(pos, p["eta"] * rate * P, 0.0)
    return se * p["area"], sv * p["area"], (se + sv) * p["area"]


def closed_form(eps, rate, p):
    return devita(eps, rate, p)


def plugin_rule(eps, rate, p):
    return devita(np.log1p(eps) - PLUGIN_RULE_SHIFT, rate, p)[2]


def write_model(path, props, pcsa_override=None):
    bodies, joints, forces = [], [], []
    for k, (st, p) in enumerate(props.items()):
        y = 0.1 * k
        pcsa = p["F_uts"] if pcsa_override is None else pcsa_override
        bodies.append(f"""
				<Body name="b_{st}">
					<mass>1</mass>
					<mass_center>0 0 0</mass_center>
					<inertia>0.001 0.001 0.001 0 0 0</inertia>
				</Body>""")
        joints.append(f"""
				<SliderJoint name="s_{st}">
					<socket_parent_frame>ground_offset</socket_parent_frame>
					<socket_child_frame>b_{st}_offset</socket_child_frame>
					<coordinates>
						<Coordinate name="x_{st}">
							<default_value>{p['L0']!r}</default_value>
							<default_speed_value>0</default_speed_value>
							<range>-1 1</range>
							<clamped>false</clamped>
							<locked>false</locked>
						</Coordinate>
					</coordinates>
					<frames>
						<PhysicalOffsetFrame name="ground_offset">
							<socket_parent>/ground</socket_parent>
							<translation>0 {y} 0</translation>
							<orientation>0 0 0</orientation>
						</PhysicalOffsetFrame>
						<PhysicalOffsetFrame name="b_{st}_offset">
							<socket_parent>/bodyset/b_{st}</socket_parent>
							<translation>0 0 0</translation>
							<orientation>0 0 0</orientation>
						</PhysicalOffsetFrame>
					</frames>
				</SliderJoint>""")
        forces.append(f"""
				<NonLinearLigament name="{st}">
					<GeometryPath name="path">
						<PathPointSet>
							<objects>
								<PathPoint name="origin">
									<socket_parent_frame>/ground</socket_parent_frame>
									<location>0 {y} 0</location>
								</PathPoint>
								<PathPoint name="insertion">
									<socket_parent_frame>/bodyset/b_{st}</socket_parent_frame>
									<location>0 0 0</location>
								</PathPoint>
							</objects>
							<groups />
						</PathPointSet>
						<PathWrapSet>
							<objects />
							<groups />
						</PathWrapSet>
					</GeometryPath>
					<resting_length>{p['L0']!r}</resting_length>
					<pcsa_force>{pcsa}</pcsa_force>
					<eta_a>{p['eta']:.4f}</eta_a>
					<alphaa_a>{p['alpha']}</alphaa_a>
					<beta_a>{p['beta']}</beta_a>
					<ka_a>{p['K']}</ka_a>
					<areaa_a>{p['area']}</areaa_a>
					<max_strain>{MAX_STRAIN}</max_strain>
				</NonLinearLigament>""")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(f"""<?xml version="1.0" encoding="UTF-8" ?>
<OpenSimDocument Version="40000">
	<Model name="NLSR_plugin_check">
		<Ground name="ground" />
		<gravity>0 0 0</gravity>
		<BodySet name="bodyset">
			<objects>{''.join(bodies)}
			</objects>
			<groups />
		</BodySet>
		<JointSet name="jointset">
			<objects>{''.join(joints)}
			</objects>
			<groups />
		</JointSet>
		<ForceSet name="forceset">
			<objects>{''.join(forces)}
			</objects>
			<groups />
		</ForceSet>
	</Model>
</OpenSimDocument>
""")


def write_states(path, t, eps, rate, props):
    cols, data = ["time"], [t]
    for st, p in props.items():
        cols += [f"/jointset/s_{st}/x_{st}/value", f"/jointset/s_{st}/x_{st}/speed"]
        data += [p["L0"] * (1.0 + eps), p["L0"] * rate]
    arr = np.column_stack(data)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(f"NLSR_plugin_check_states\nversion=1\nnRows={arr.shape[0]}\nnColumns={arr.shape[1]}\n"
                 f"inDegrees=no\nendheader\n" + "\t".join(cols) + "\n")
        np.savetxt(fh, arr, delimiter="\t", fmt="%.12g")


def write_setup(path, model, states, results, t_end):
    analyses = "".join(f"""
				<{kind} name="{kind}">
					<on>true</on>
					<start_time>0</start_time>
					<end_time>{t_end}</end_time>
					<step_interval>1</step_interval>
					<in_degrees>false</in_degrees>{extra}
				</{kind}>""" for kind, extra in (
        ("ForceReporter", "\n\t\t\t\t\t<include_forces>true</include_forces>"),
        ("Kinematics", "\n\t\t\t\t\t<coordinates>all</coordinates>"),
    ))
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(f"""<?xml version="1.0" encoding="UTF-8" ?>
<OpenSimDocument Version="40000">
	<AnalyzeTool name="NLSR_plugin_check">
		<model_file>{model}</model_file>
		<replace_force_set>false</replace_force_set>
		<force_set_files />
		<results_directory>{results}</results_directory>
		<output_precision>12</output_precision>
		<initial_time>0</initial_time>
		<final_time>{t_end}</final_time>
		<solve_for_equilibrium_for_auxiliary_states>false</solve_for_equilibrium_for_auxiliary_states>
		<AnalysisSet name="Analyses">
			<objects>{analyses}
			</objects>
			<groups />
		</AnalysisSet>
		<states_file>{states}</states_file>
		<lowpass_cutoff_frequency_for_coordinates>-1</lowpass_cutoff_frequency_for_coordinates>
	</AnalyzeTool>
</OpenSimDocument>
""")


def read_sto(path):
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh):
            if line.strip() == "endheader":
                break
    return pd.read_csv(path, sep="\t", skiprows=n + 1)


def run_case(name, eps, rate, props, pcsa_override=None):
    t = np.round(np.arange(eps.size) * DT, 6)
    d = os.path.join(OUT, name)
    res = os.path.join(d, "opensim_results")
    os.makedirs(res)
    model, states, setup = (os.path.join(d, f) for f in ("NLSR_plugin_check.osim", "states.sto", "setup_analyze.xml"))
    write_model(model, props, pcsa_override)
    write_states(states, t, eps, rate, props)
    write_setup(setup, model, states, res, float(t[-1]))
    r = subprocess.run([OPENSIM_CMD, "-L", PLUGIN_DLL, "run-tool", setup], capture_output=True, text=True, cwd=d)
    with open(os.path.join(d, "opensim.log"), "w", encoding="utf-8") as fh:
        fh.write(r.stdout + "\n--- stderr ---\n" + r.stderr)
    if r.returncode != 0:
        raise RuntimeError(f"{name}: opensim-cmd failed (rc={r.returncode})")
    f = read_sto(os.path.join(res, "NLSR_plugin_check_ForceReporter_forces.sto"))
    q = read_sto(os.path.join(res, "NLSR_plugin_check_Kinematics_q.sto"))
    u = read_sto(os.path.join(res, "NLSR_plugin_check_Kinematics_u.sto"))
    if len(f) != t.size or np.max(np.abs(f["time"].to_numpy() - t)) > 1e-9:
        raise RuntimeError(f"{name}: unexpected output timestamps")
    for st, p in props.items():
        de = np.max(np.abs(q[f"x_{st}"].to_numpy() / p["L0"] - 1.0 - eps))
        dr = np.max(np.abs(u[f"x_{st}"].to_numpy() / p["L0"] - rate))
        if de > 1e-9 or dr > 1e-9:
            raise RuntimeError(f"{name} {st}: kinematics mismatch")
    return {st: f[st].to_numpy() for st in props}


def main():
    shutil.rmtree(OUT, ignore_errors=True)
    os.makedirs(OUT)
    props = parameters()
    t, eps, rate, phase = protocol()
    qs_eps = np.round(np.arange(-0.02, 0.3201, 0.0005), 6)
    rs = [(e, r) for e in (0.01, 0.03, 0.06) for r in (-0.2, -0.1, -0.05, 0.05, 0.1, 0.2, 0.5, 1.0)]
    rs_eps, rs_rate = np.array([e for e, _ in rs]), np.array([r for _, r in rs])

    plug = run_case("protocol", eps, rate, props)
    qs = run_case("quasi_static", qs_eps, np.zeros_like(qs_eps), props)
    rs_dyn = run_case("rate_steps", rs_eps, rs_rate, props)
    rs_0 = run_case("rate_steps_at_rate_0", rs_eps, np.zeros_like(rs_eps), props)
    ceil = run_case("ceiling_test", qs_eps, np.zeros_like(qs_eps), props, pcsa_override=1.0)

    per_sample, curve, visc, rule_fit, notes = [], [], [], [], []
    for st, p in props.items():
        fe, fv, ft = closed_form(eps, rate, p)
        post = nlsr_components(eps, rate, p)[0]
        pr = plugin_rule(eps, rate, p)
        f = plug[st]
        diff = f - ft
        per_sample.append(pd.DataFrame(dict(
            Structure=st, time_s=t, Phase=phase, strain=eps, strain_rate_per_s=rate, F_elastic_N=fe, F_viscous_N=fv,
            F_closed_form_N=ft, F_plugin_N=f, Plugin_minus_closed_form_N=diff, F_plugin_rule_N=pr,
            F_used_in_results_N=post)))
        qe, _, qt = closed_form(qs_eps, np.zeros_like(qs_eps), p)
        curve.append(pd.DataFrame(dict(Structure=st, strain=qs_eps, F_closed_form_N=qt, F_plugin_N=qs[st],
                                       F_plugin_pcsa_force_1N=ceil[st],
                                       F_plugin_rule_N=plugin_rule(qs_eps, np.zeros_like(qs_eps), p))))
        v_cf = closed_form(rs_eps, rs_rate, p)[1]
        v_pl = rs_dyn[st] - rs_0[st]
        v_rule = plugin_rule(rs_eps, rs_rate, p) - plugin_rule(rs_eps, np.zeros_like(rs_eps), p)
        visc.append(pd.DataFrame(dict(Structure=st, strain=rs_eps, strain_rate_per_s=rs_rate, Viscous_closed_form_N=v_cf,
                                      Viscous_plugin_N=v_pl, Viscous_plugin_rule_N=v_rule)))
        for run, e_, x_pl, x_rule in (("protocol", eps, f, pr),
                                      ("quasi_static", qs_eps, qs[st], plugin_rule(qs_eps, np.zeros_like(qs_eps), p)),
                                      ("rate_steps (viscous)", rs_eps, v_pl, v_rule)):
            above = np.log1p(e_) - PLUGIN_RULE_SHIFT > 0.005
            rule_fit.append(dict(Structure=st, Run=run, Samples_strain_above_1_5pct=int(above.sum()),
                                 Max_abs_plugin_minus_rule_N=float(np.max(np.abs(x_pl[above] - x_rule[above]))),
                                 Max_abs_plugin_N=float(np.max(np.abs(x_pl[above])))))
        hold = phase == "Hold"
        rel = np.isin(phase, ["Release"])
        i_hold = int(np.argmax(hold))
        i_qs6 = int(np.argmin(np.abs(qs_eps - 0.06)))
        low = (qs_eps > 0) & (qs_eps < 0.0105)
        notes.append(dict(
            Structure=st, K_MPa=p["K"], alpha=p["alpha"], beta=p["beta"], eta_MPa_s=p["eta"], Area_mm2=p["area"],
            Force_ceiling_N=p["F_uts"], L0_mm=p["L0"] * 1000,
            Peak_closed_form_N=float(ft.max()), Peak_plugin_N=float(f.max()),
            Peak_plugin_vs_closed_form_pct=float((f.max() / ft.max() - 1) * 100),
            Closed_form_at_end_of_stretch_elastic_N=float(fe[i_hold - 1]),
            Closed_form_at_end_of_stretch_viscous_N=float(fv[i_hold - 1]),
            Hold_closed_form_N=float(ft[i_hold]), Hold_plugin_N=float(f[i_hold]),
            Hold_plugin_range_N=float(f[hold].max() - f[hold].min()),
            Drop_at_hold_closed_form_N=float(ft[i_hold - 1] - ft[i_hold]),
            Drop_at_hold_plugin_N=float(f[i_hold - 1] - f[i_hold]),
            Max_abs_plugin_minus_closed_form_N=float(np.max(np.abs(diff))),
            Max_abs_plugin_minus_closed_form_pct_of_peak=float(np.max(np.abs(diff)) / ft.max() * 100),
            RMS_plugin_minus_closed_form_N=float(np.sqrt(np.mean(diff ** 2))),
            Min_closed_form_N=float(ft.min()), Min_plugin_N=float(f.min()),
            Release_time_closed_form_below_0_s=float(np.sum(ft[rel] < 0) * DT),
            Release_time_plugin_below_0_s=float(np.sum(f[rel] < 0) * DT),
            Min_used_in_results_N=float(post.min()), Max_abs_plugin_in_slack_N=float(np.max(np.abs(f[phase == "Slack"]))),
            Quasi_static_6pct_closed_form_N=float(qe[i_qs6]), Quasi_static_6pct_plugin_N=float(qs[st][i_qs6]),
            Quasi_static_plugin_min_0_to_1pct_strain_N=float(qs[st][low].min()),
            Quasi_static_plugin_at_32pct_N=float(qs[st][-1]),
            Ceiling_test_max_abs_change_N=float(np.max(np.abs(ceil[st] - qs[st]))),
        ))
    note = pd.DataFrame(notes)
    per_sample, curve, visc = pd.concat(per_sample), pd.concat(curve), pd.concat(visc)
    with pd.ExcelWriter(os.path.join(OUT, "Plugin_Check.xlsx")) as w:
        note.to_excel(w, sheet_name="Note_S1_numbers", index=False)
        pd.DataFrame(rule_fit).to_excel(w, sheet_name="Plugin_rule", index=False)
        per_sample.to_excel(w, sheet_name="Protocol_per_sample", index=False)
        curve.to_excel(w, sheet_name="Quasi_static_curve", index=False)
        visc.to_excel(w, sheet_name="Rate_steps_viscous", index=False)
        pd.DataFrame([dict(Phase=n, Start_s=a, End_s=b, Strain_start=ea, Strain_end=eb,
                           Strain_rate_per_s=(eb - ea) / (b - a)) for a, b, ea, eb, n in PROTOCOL]
                     ).to_excel(w, sheet_name="Protocol", index=False)
        pd.DataFrame([dict(Item=k, Value=v) for k, v in (
            ("Plugin", "NLSR_Plugin.dll (OpenSim 4.0 plugin)"),
            ("OpenSim", "opensim-cmd (OpenSim 4.0)"),
            ("Parameters", "results/tables/Calibrated_Parameters.xlsx"),
            ("Closed form", "F = A [K (eps P - beta Gamma(1+1/alpha) gammainc(1+1/alpha,(eps/beta)^alpha)) + eta epsdot P], "
                            "P = 1 - exp(-(eps/beta)^alpha), eps = L/L0 - 1, epsdot = Ldot/L0; F = 0 for eps <= 0"),
            ("Plugin rule", f"closed form with eps -> x = ln(L/L0) - {PLUGIN_RULE_SHIFT} in both terms, epsdot = Ldot/L0; "
                            "F = 0 for x <= 0"),
            ("Used in results", "max(0, closed form) capped at the force ceiling (scripts/common.py)"))]
                     ).to_excel(w, sheet_name="Definitions", index=False)
    plot(per_sample, curve, note)


INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
C_EQ, C_PLUG, C_RULE = "#2a78d6", "#eb6834", "#1baf7a"


def plot(per_sample, curve, note):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 9,
                         "axes.labelsize": 9.5, "axes.titlesize": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 1.8,
                         "legend.frameon": False, "legend.fontsize": 8.5})
    fig, axes = plt.subplots(4, 2, figsize=(10, 11.5))
    shade = [(0.6, 1.6, "hold"), (2.5, 3.0, "slack")]
    for c, st in enumerate(STRUCTURES):
        d = per_sample[per_sample.Structure == st]
        n = note.set_index("Structure").loc[st]
        t = d.time_s.to_numpy()
        for ax in axes[:3, c]:
            for a, b, _lab in shade:
                ax.axvspan(a, b, color="#f2f1ee", zorder=0, lw=0)
            ax.set_xlim(0, 3)
        ax = axes[0, c]
        ax.plot(t, d.strain * 100, color=INK)
        ax.set_ylabel("Strain (%)")
        ax.set_title(f"({'ae'[c]}) {st}: K {n.K_MPa:g} MPa, \u03b1 {n.alpha:g}, \u03b2 {n.beta:g}, "
                     f"\u03b7* {n.eta_MPa_s:.2f} MPa\u00b7s, A {n.Area_mm2:g} mm$^2$", loc="left", fontsize=9.5)
        for a, b, lab in [(0, 0.6, "stretch"), (0.6, 1.6, "hold"), (1.6, 2.5, "release"), (2.5, 3.0, "slack")]:
            ax.text((a + b) / 2, 6.6, lab, ha="center", va="bottom", color=INK2, fontsize=8.5)
        ax.set_ylim(-0.3, 7.4)
        ax = axes[1, c]
        ax.plot(t, d.strain_rate_per_s, color=INK, drawstyle="steps-post")
        ax.set_ylabel(r"Strain rate (s$^{-1}$)")
        ax.set_title(f"({'bf'[c]}) Strain rate", loc="left")
        ax.set_ylim(-0.13, 0.13)
        ax = axes[2, c]
        ax.plot(t, d.F_closed_form_N, color=C_EQ, label="Closed-form equation")
        ax.plot(t, d.F_plugin_N, color=C_PLUG, label="NLSR plugin (OpenSim)")
        ax.plot(t, d.F_elastic_N, color=INK2, lw=1.1, ls=":", label="Equation, elastic term only")
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_ylabel("Force (N)")
        ax.set_title(f"({'cg'[c]}) Force", loc="left")
        ax.text(0.99, 0.97, f"peak: equation {n.Peak_closed_form_N:.2f} N, plugin {n.Peak_plugin_N:.2f} N\n"
                            f"hold: equation {n.Hold_closed_form_N:.2f} N, plugin {n.Hold_plugin_N:.2f} N",
                transform=ax.transAxes, ha="right", va="top", color=INK2, fontsize=8.5)
        if c == 0:
            ax.legend(loc="lower left", bbox_to_anchor=(0.2, 0.06))
        axes[2, c].set_xlabel("Time (s)")
        q = curve[(curve.Structure == st) & (curve.strain >= 0) & (curve.strain <= 0.10)]
        ax = axes[3, c]
        ax.plot(q.strain * 100, q.F_closed_form_N, color=C_EQ, label="Closed-form equation, \u03b5 = L/L$_0$ \u2212 1")
        ax.plot(q.strain * 100, q.F_plugin_N, color=C_PLUG, label="NLSR plugin (OpenSim)")
        ax.plot(q.strain * 100, q.F_plugin_rule_N, color=C_RULE, ls=(0, (4, 2.5)), lw=1.5,
                label=f"Equation with ln(L/L$_0$) \u2212 {PLUGIN_RULE_SHIFT:g} for \u03b5")
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xlim(0, 10)
        ax.set_xlabel("Strain (%)")
        ax.set_ylabel("Force at zero strain rate (N)")
        ax.set_title(f"({'dh'[c]}) Elastic force\u2013strain curve", loc="left")
        if c == 0:
            ax.legend(loc="upper left")
    fig.tight_layout(h_pad=1.6, w_pad=2.0)
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(OUT, f"Fig_S1_Plugin_Check.{ext}"), dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
