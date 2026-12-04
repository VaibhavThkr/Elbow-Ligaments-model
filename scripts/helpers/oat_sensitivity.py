"""One-at-a-time (OAT) parameter sweeps and tornado sensitivity plots."""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.signal as signal
from scipy import special

_SCRIPTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from common import BENCH, FIGS, SUBJECTS as _COMMON_SUBJECTS, TEMPO_DURATIONS, model_l0, props_of_record


def set_plot_style():
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica"]
    plt.rcParams["font.weight"] = "bold"
    plt.rcParams["axes.labelweight"] = "bold"
    plt.rcParams["axes.titleweight"] = "bold"
    plt.rcParams["axes.linewidth"] = 2.0
    plt.rcParams["xtick.direction"] = "out"
    plt.rcParams["ytick.direction"] = "out"
    plt.rcParams["xtick.major.width"] = 2.0
    plt.rcParams["ytick.major.width"] = 2.0

def filter_trajectory(L_raw, fc=6.0, fs=100.0):
    if fc is None or fc <= 0 or fc >= 0.5 * fs:
        return L_raw
    wn = fc / (0.5 * fs)
    b, a = signal.butter(4, wn, btype='low')
    padlen = min(15, len(L_raw) - 1)
    return signal.filtfilt(b, a, L_raw, padlen=padlen)

def evaluate_kinematics_and_dynamics(L_t, dt, L0, K, alpha, beta, eta, area, F_uts, fc=6.0, L_filt=None, v_filt=None):
    # Apply Butterworth low-pass filter if not precomputed
    if L_filt is None:
        L_filt = filter_trajectory(L_t, fc, fs=1.0/dt)
    if v_filt is None:
        v_filt = np.gradient(L_filt, dt)
    
    eps = (L_filt - L0) / L0
    epsdot = v_filt / L0
    
    pos_mask = eps > 0
    sigma_elast = np.zeros_like(eps)
    sigma_visc  = np.zeros_like(eps)
    
    if np.any(pos_mask):
        eps_pos = eps[pos_mask]
        epsdot_pos = epsdot[pos_mask]
        
        u_max = (eps_pos / beta)**alpha
        cdf = 1.0 - np.exp(-u_max)
        
        # Viscous stress
        viscous_s = eta * epsdot_pos * cdf
        
        # Elastic stress
        shape_p = 1.0 + 1.0 / alpha
        first_m = beta * special.gamma(shape_p) * special.gammainc(shape_p, u_max)
        elastic_s = K * (eps_pos * cdf - first_m)
        
        sigma_elast[pos_mask] = np.maximum(0.0, elastic_s)
        sigma_visc[pos_mask]  = viscous_s
        
    sigma_tot = np.maximum(0.0, sigma_elast + sigma_visc)
    F_tot   = np.minimum(F_uts, sigma_tot * area)
    F_elast = np.minimum(F_uts, sigma_elast * area)
    F_visc  = sigma_visc * area
    
    peak_force_idx = np.argmax(F_tot)
    peak_force = F_tot[peak_force_idx]
    
    # Viscous share at peak force instant (clamped >= 0 as passive ligaments cannot bear tensile force in compression)
    if peak_force > 0:
        viscous_share = max(0.0, (F_visc[peak_force_idx] / peak_force) * 100.0)
    else:
        viscous_share = 0.0
        
    peak_strain = np.max(eps) * 100.0          # in %
    peak_strain_rate = np.max(np.abs(epsdot))  # in 1/s
    
    return {
        'peak_force': peak_force,
        'peak_strain': peak_strain,
        'peak_strain_rate': peak_strain_rate,
        'viscous_share': viscous_share,
        'F_elast_at_peak': F_elast[peak_force_idx],
        'F_visc_at_peak': F_visc[peak_force_idx]
    }

def run_oat_sweeps_and_tornado(subject_length_dfs, ligament_props=None, subject_l0=None, subjects=None, tornado_dir=None):
    ligament_props = ligament_props or props_of_record()
    if subjects is None:
        subjects = [(name, folder, f"{name} Bicep_Lengths.xlsx") for _, name, folder, _ in _COMMON_SUBJECTS]
    if subject_l0 is None:
        subject_l0 = {name: model_l0(sid) for sid, name, _, _ in _COMMON_SUBJECTS}
    tornado_dir = tornado_dir or os.path.join(FIGS, "sensitivity_tornado")
    os.makedirs(tornado_dir, exist_ok=True)
    set_plot_style()

    print("Running one-at-a-time sensitivity sweeps and tornado plots...")

    lig_list = list(BENCH)
    
    tornado_summary_records = []
    multilevel_records = []
    
    for lig in lig_list:
        props = ligament_props[lig]
        alpha_b = props['alpha']
        beta_b  = props['beta']
        K_b     = props['K']
        eta_b   = props['eta']
        area_b  = props['area']
        F_uts   = props['F_uts']
        
        # Aggregate baseline dynamic trajectories across cohort (Fast, Normal)
        fast_dt = TEMPO_DURATIONS['fast'] / 100.0
        
        # Gather all subjects' Fast trajectories
        cohort_L_t = []
        cohort_L0 = []
        for sub, _, _ in subjects:
            if sub in subject_length_dfs and lig in subject_length_dfs[sub].sheet_names:
                df = pd.read_excel(subject_length_dfs[sub], lig)
                if 'nor_fast' in df.columns:
                    cohort_L_t.append(df['nor_fast'].values)
                    cohort_L0.append(subject_l0[sub][lig])
                    
        L_t = np.mean(cohort_L_t, axis=0)
        L0_b = np.mean(cohort_L0)
        
        # 1. Baseline Evaluation
        base_res = evaluate_kinematics_and_dynamics(L_t, fast_dt, L0_b, K_b, alpha_b, beta_b, eta_b, area_b, F_uts, fc=6.0)
        base_F = base_res['peak_force']
        base_eps = base_res['peak_strain']
        base_rate = base_res['peak_strain_rate']
        
        # Multi-level sensitivity sweeps across structural & kinematic parameters
        # L0 sweep: 0.90, 0.95, 1.00, 1.05, 1.10
        for mult in [0.90, 0.95, 1.00, 1.05, 1.10]:
            r = evaluate_kinematics_and_dynamics(L_t, fast_dt, mult*L0_b, K_b, alpha_b, beta_b, eta_b, area_b, F_uts, fc=6.0)
            multilevel_records.append({'Ligament': lig, 'Parameter': 'L0', 'Multiplier_or_Value': f"{mult:.2f}x", 'Actual_Value': mult*L0_b*1000.0, 'Unit': 'mm', 'Peak_Force_N': r['peak_force'], 'Peak_Strain_pct': r['peak_strain'], 'Peak_StrainRate_s1': r['peak_strain_rate']})
            
        # K sweep: 0.75, 1.00, 1.25
        for mult in [0.75, 1.00, 1.25]:
            r = evaluate_kinematics_and_dynamics(L_t, fast_dt, L0_b, mult*K_b, alpha_b, beta_b, eta_b, area_b, F_uts, fc=6.0)
            multilevel_records.append({'Ligament': lig, 'Parameter': 'K', 'Multiplier_or_Value': f"{mult:.2f}x", 'Actual_Value': mult*K_b, 'Unit': 'MPa', 'Peak_Force_N': r['peak_force'], 'Peak_Strain_pct': r['peak_strain'], 'Peak_StrainRate_s1': r['peak_strain_rate']})

        # alpha sweep: 0.75, 1.00, 1.25
        for mult in [0.75, 1.00, 1.25]:
            r = evaluate_kinematics_and_dynamics(L_t, fast_dt, L0_b, K_b, mult*alpha_b, beta_b, eta_b, area_b, F_uts, fc=6.0)
            multilevel_records.append({'Ligament': lig, 'Parameter': 'alpha', 'Multiplier_or_Value': f"{mult:.2f}x", 'Actual_Value': mult*alpha_b, 'Unit': '-', 'Peak_Force_N': r['peak_force'], 'Peak_Strain_pct': r['peak_strain'], 'Peak_StrainRate_s1': r['peak_strain_rate']})

        # beta sweep: 0.75, 1.00, 1.25
        for mult in [0.75, 1.00, 1.25]:
            r = evaluate_kinematics_and_dynamics(L_t, fast_dt, L0_b, K_b, alpha_b, mult*beta_b, eta_b, area_b, F_uts, fc=6.0)
            multilevel_records.append({'Ligament': lig, 'Parameter': 'beta', 'Multiplier_or_Value': f"{mult:.2f}x", 'Actual_Value': mult*beta_b, 'Unit': '-', 'Peak_Force_N': r['peak_force'], 'Peak_Strain_pct': r['peak_strain'], 'Peak_StrainRate_s1': r['peak_strain_rate']})

        # eta sweep: 0, 0.5, 1.0, 1.5, 2.0x
        for mult in [0.0, 0.5, 1.0, 1.5, 2.0]:
            r = evaluate_kinematics_and_dynamics(L_t, fast_dt, L0_b, K_b, alpha_b, beta_b, mult*eta_b, area_b, F_uts, fc=6.0)
            multilevel_records.append({'Ligament': lig, 'Parameter': 'eta', 'Multiplier_or_Value': f"{mult:.1f}x", 'Actual_Value': mult*eta_b, 'Unit': 'MPa*s', 'Peak_Force_N': r['peak_force'], 'Peak_Strain_pct': r['peak_strain'], 'Peak_StrainRate_s1': r['peak_strain_rate']})

        # Filter cut-off sweep: 4, 6, 8, 10 Hz
        for fc_val in [4.0, 6.0, 8.0, 10.0]:
            r = evaluate_kinematics_and_dynamics(L_t, fast_dt, L0_b, K_b, alpha_b, beta_b, eta_b, area_b, F_uts, fc=fc_val)
            multilevel_records.append({'Ligament': lig, 'Parameter': 'Filter_Cutoff', 'Multiplier_or_Value': f"{fc_val:.0f} Hz", 'Actual_Value': fc_val, 'Unit': 'Hz', 'Peak_Force_N': r['peak_force'], 'Peak_Strain_pct': r['peak_strain'], 'Peak_StrainRate_s1': r['peak_strain_rate']})

        # Area / CSA Sweep
        if lig == 'LUCL':
            for r_ratio in [0.375, 0.785, 0.981]: # 0.785 is baseline, 0.785*1.25 = 0.981
                r = evaluate_kinematics_and_dynamics(L_t, fast_dt, L0_b, K_b, alpha_b, beta_b, eta_b, r_ratio*17.01, F_uts, fc=6.0)
                multilevel_records.append({'Ligament': lig, 'Parameter': 'LUCL_Area_Ratio', 'Multiplier_or_Value': f"Ratio {r_ratio:.3f}", 'Actual_Value': r_ratio*17.01, 'Unit': 'mm2', 'Peak_Force_N': r['peak_force'], 'Peak_Strain_pct': r['peak_strain'], 'Peak_StrainRate_s1': r['peak_strain_rate']})
        elif 'CAP' in lig:
            # Total posterior capsule area = 8.78 mm2 (baseline 4.39 mm2 each)
            # Swept across: 40% share (3.512 mm2), 50% baseline (4.390 mm2), 60% share (5.268 mm2)
            c_steps = [
                (0.40 * 8.78, "40% Share (-20%)"),
                (area_b, "Equal Split (Baseline 50%)"),
                (0.60 * 8.78, "60% Share (+20%)")
            ]
            for c_val, c_lbl in c_steps:
                r = evaluate_kinematics_and_dynamics(L_t, fast_dt, L0_b, K_b, alpha_b, beta_b, eta_b, c_val, F_uts, fc=6.0)
                multilevel_records.append({'Ligament': lig, 'Parameter': 'Capsule_CSA', 'Multiplier_or_Value': c_lbl, 'Actual_Value': c_val, 'Unit': 'mm2', 'Peak_Force_N': r['peak_force'], 'Peak_Strain_pct': r['peak_strain'], 'Peak_StrainRate_s1': r['peak_strain_rate']})
        else:
            for mult in [0.75, 1.00, 1.25]:
                r = evaluate_kinematics_and_dynamics(L_t, fast_dt, L0_b, K_b, alpha_b, beta_b, eta_b, mult*area_b, F_uts, fc=6.0)
                multilevel_records.append({'Ligament': lig, 'Parameter': 'PCSA', 'Multiplier_or_Value': f"{mult:.2f}x", 'Actual_Value': mult*area_b, 'Unit': 'mm2', 'Peak_Force_N': r['peak_force'], 'Peak_Strain_pct': r['peak_strain'], 'Peak_StrainRate_s1': r['peak_strain_rate']})

        # Min-max sweeps for tornado plot layout
        sweeps = {}
        
        # L0 (+/- 10%)
        sweeps[r'$L_0$ (Resting Length)'] = {
            'low':  evaluate_kinematics_and_dynamics(L_t, fast_dt, 0.90*L0_b, K_b, alpha_b, beta_b, eta_b, area_b, F_uts, fc=6.0),
            'high': evaluate_kinematics_and_dynamics(L_t, fast_dt, 1.10*L0_b, K_b, alpha_b, beta_b, eta_b, area_b, F_uts, fc=6.0),
            'low_lbl': '-10%', 'high_lbl': '+10%'
        }
        
        # K (+/- 25%)
        sweeps[r'$K$ (Fibril Stiffness)'] = {
            'low':  evaluate_kinematics_and_dynamics(L_t, fast_dt, L0_b, 0.75*K_b, alpha_b, beta_b, eta_b, area_b, F_uts, fc=6.0),
            'high': evaluate_kinematics_and_dynamics(L_t, fast_dt, L0_b, 1.25*K_b, alpha_b, beta_b, eta_b, area_b, F_uts, fc=6.0),
            'low_lbl': '-25%', 'high_lbl': '+25%'
        }
        
        # alpha (+/- 25%)
        sweeps[r'$\alpha$ (Weibull Shape)'] = {
            'low':  evaluate_kinematics_and_dynamics(L_t, fast_dt, L0_b, K_b, 0.75*alpha_b, beta_b, eta_b, area_b, F_uts, fc=6.0),
            'high': evaluate_kinematics_and_dynamics(L_t, fast_dt, L0_b, K_b, 1.25*alpha_b, beta_b, eta_b, area_b, F_uts, fc=6.0),
            'low_lbl': '-25%', 'high_lbl': '+25%'
        }
        
        # beta (+/- 25%)
        sweeps[r'$\beta$ (Weibull Scale)'] = {
            'low':  evaluate_kinematics_and_dynamics(L_t, fast_dt, L0_b, K_b, alpha_b, 0.75*beta_b, eta_b, area_b, F_uts, fc=6.0),
            'high': evaluate_kinematics_and_dynamics(L_t, fast_dt, L0_b, K_b, alpha_b, 1.25*beta_b, eta_b, area_b, F_uts, fc=6.0),
            'low_lbl': '-25%', 'high_lbl': '+25%'
        }
        
        # eta (0x to 2x)
        sweeps[r'$\eta$ (Viscosity)'] = {
            'low':  evaluate_kinematics_and_dynamics(L_t, fast_dt, L0_b, K_b, alpha_b, beta_b, 0.0*eta_b, area_b, F_uts, fc=6.0),
            'high': evaluate_kinematics_and_dynamics(L_t, fast_dt, L0_b, K_b, alpha_b, beta_b, 2.0*eta_b, area_b, F_uts, fc=6.0),
            'low_lbl': '0x', 'high_lbl': '2.0x'
        }
        
        # Area / CSA
        if lig == 'LUCL':
            sweeps['LUCL Area Ratio'] = {
                'low':  evaluate_kinematics_and_dynamics(L_t, fast_dt, L0_b, K_b, alpha_b, beta_b, eta_b, 0.375*17.01, F_uts, fc=6.0),
                'high': evaluate_kinematics_and_dynamics(L_t, fast_dt, L0_b, K_b, alpha_b, beta_b, eta_b, 0.785*17.01*1.25, F_uts, fc=6.0),
                'low_lbl': 'Ratio 0.375', 'high_lbl': 'Ratio 0.785 (+25%)'
            }
        elif lig == 'pmCAP':
            # Medial posterior capsule: in 60/40 medial-biased split, pmCAP has 60% area (5.268 mm2, +20%, 4.01 N)
            # In reverse 40/60 lateral-biased split, pmCAP has 40% area (3.512 mm2, -20%, 2.67 N)
            sweeps['Capsule CSA Split'] = {
                'low':  evaluate_kinematics_and_dynamics(L_t, fast_dt, L0_b, K_b, alpha_b, beta_b, eta_b, 0.40*8.78, F_uts, fc=6.0),
                'high': evaluate_kinematics_and_dynamics(L_t, fast_dt, L0_b, K_b, alpha_b, beta_b, eta_b, 0.60*8.78, F_uts, fc=6.0),
                'low_lbl': '40% Share', 'high_lbl': '60% Share (60/40 Split)'
            }
        elif lig == 'plCAP':
            # Lateral posterior capsule: in the 60/40 medial-biased split described in text, plCAP has 40% area (3.512 mm2, -20%, 2.72 N)
            # In reverse 40/60 lateral-biased split, plCAP has 60% area (5.268 mm2, +20%, 4.08 N)
            # 'high' corresponds to the 60/40 medial split (plCAP = 40%, 2.72 N); 'low' corresponds to 40/60 split (plCAP = 60%, 4.08 N)
            # This ensures that across both capsules, the 60/40 condition does NOT raise both together, but raises pmCAP and lowers plCAP!
            sweeps['Capsule CSA Split'] = {
                'low':  evaluate_kinematics_and_dynamics(L_t, fast_dt, L0_b, K_b, alpha_b, beta_b, eta_b, 0.60*8.78, F_uts, fc=6.0),
                'high': evaluate_kinematics_and_dynamics(L_t, fast_dt, L0_b, K_b, alpha_b, beta_b, eta_b, 0.40*8.78, F_uts, fc=6.0),
                'low_lbl': '60% Share (40/60 Split)', 'high_lbl': '40% Share (60/40 Split)'
            }
        else:
            sweeps['PCSA Area'] = {
                'low':  evaluate_kinematics_and_dynamics(L_t, fast_dt, L0_b, K_b, alpha_b, beta_b, eta_b, 0.75*area_b, F_uts, fc=6.0),
                'high': evaluate_kinematics_and_dynamics(L_t, fast_dt, L0_b, K_b, alpha_b, beta_b, eta_b, 1.25*area_b, F_uts, fc=6.0),
                'low_lbl': '-25%', 'high_lbl': '+25%'
            }
            
        # Filter cut-off (4 Hz to 10 Hz, baseline 6 Hz)
        sweeps['Filter Cut-off'] = {
            'low':  evaluate_kinematics_and_dynamics(L_t, fast_dt, L0_b, K_b, alpha_b, beta_b, eta_b, area_b, F_uts, fc=4.0),
            'high': evaluate_kinematics_and_dynamics(L_t, fast_dt, L0_b, K_b, alpha_b, beta_b, eta_b, area_b, F_uts, fc=10.0),
            'low_lbl': '4 Hz', 'high_lbl': '10 Hz'
        }
        
        # Compile record for Tornado plotting
        param_names = []
        force_swings = []
        force_lows = []
        force_highs = []
        strain_lows = []
        strain_highs = []
        rate_lows = []
        rate_highs = []
        low_labels = []
        high_labels = []
        
        for p_name, sw in sweeps.items():
            f_l = sw['low']['peak_force']
            f_h = sw['high']['peak_force']
            eps_l = sw['low']['peak_strain']
            eps_h = sw['high']['peak_strain']
            r_l = sw['low']['peak_strain_rate']
            r_h = sw['high']['peak_strain_rate']
            
            param_names.append(p_name)
            force_lows.append(f_l)
            force_highs.append(f_h)
            force_swings.append(abs(f_h - f_l))
            strain_lows.append(eps_l)
            strain_highs.append(eps_h)
            rate_lows.append(r_l)
            rate_highs.append(r_h)
            low_labels.append(sw['low_lbl'])
            high_labels.append(sw['high_lbl'])
            
            tornado_summary_records.append({
                'Ligament': lig,
                'Parameter': p_name,
                'Baseline_Force_N': base_F,
                'Low_Force_N': f_l,
                'High_Force_N': f_h,
                'Force_Swing_N': abs(f_h - f_l),
                'Baseline_Strain_pct': base_eps,
                'Low_Strain_pct': eps_l,
                'High_Strain_pct': eps_h,
                'Baseline_StrainRate_s1': base_rate,
                'Low_StrainRate_s1': r_l,
                'High_StrainRate_s1': r_h
            })
            
        # Sort by Force Swing descending (Classic Tornado Layout)
        sort_idx = np.argsort(force_swings)  # ascending for horizontal bar (largest at top)
        
        sorted_params = [param_names[i] for i in sort_idx]
        s_flow = [force_lows[i] for i in sort_idx]
        s_fhigh = [force_highs[i] for i in sort_idx]
        s_slow = [strain_lows[i] for i in sort_idx]
        s_shigh = [strain_highs[i] for i in sort_idx]
        s_rlow = [rate_lows[i] for i in sort_idx]
        s_rhigh = [rate_highs[i] for i in sort_idx]
        s_lbl_l = [low_labels[i] for i in sort_idx]
        s_lbl_h = [high_labels[i] for i in sort_idx]
        
        # Generate 3-panel tornado figure per structure
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 7), facecolor='#FFFFFF', sharey=True)
        y_pos = np.arange(len(sorted_params))
        bar_height = 0.55
        
        # Panel 1: Peak Force
        ax1.set_facecolor('#FFFFFF')
        for idx in range(len(sorted_params)):
            val_l = s_flow[idx]
            val_h = s_fhigh[idx]
            ax1.barh(y_pos[idx], val_l - base_F, left=base_F, height=bar_height, color='#1E88E5', edgecolor='black', linewidth=1.2, label='Low Parameter Value' if idx==0 else "")
            ax1.barh(y_pos[idx], val_h - base_F, left=base_F, height=bar_height, color='#D81B60', edgecolor='black', linewidth=1.2, label='High Parameter Value' if idx==0 else "")
            
        ax1.axvline(base_F, color='black', linestyle='--', linewidth=2, label=f'Baseline ({base_F:.1f} N)')
        ax1.set_yticks(y_pos)
        ax1.set_yticklabels(sorted_params, fontsize=13, fontweight='bold')
        ax1.set_xlabel('Peak Force (N)', fontsize=14, fontweight='bold')
        ax1.set_title(f'(a) Peak Force [Baseline: {base_F:.1f} N]', fontsize=14, fontweight='bold')
        ax1.legend(loc='lower right', frameon=True, fontsize=10)
        ax1.spines['top'].set_visible(False)
        ax1.spines['right'].set_visible(False)
        
        # Panel 2: Peak Strain
        ax2.set_facecolor('#FFFFFF')
        for idx in range(len(sorted_params)):
            val_l = s_slow[idx]
            val_h = s_shigh[idx]
            ax2.barh(y_pos[idx], val_l - base_eps, left=base_eps, height=bar_height, color='#1E88E5', edgecolor='black', linewidth=1.2)
            ax2.barh(y_pos[idx], val_h - base_eps, left=base_eps, height=bar_height, color='#D81B60', edgecolor='black', linewidth=1.2)
            
        ax2.axvline(base_eps, color='black', linestyle='--', linewidth=2, label=f'Baseline ({base_eps:.2f}%)')
        ax2.set_xlabel('Peak Strain (%)', fontsize=14, fontweight='bold')
        ax2.set_title(f'(b) Peak Strain [Baseline: {base_eps:.2f}%]', fontsize=14, fontweight='bold')
        ax2.legend(loc='lower right', frameon=True, fontsize=10)
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)
        
        # Panel 3: Peak Strain Rate
        ax3.set_facecolor('#FFFFFF')
        for idx in range(len(sorted_params)):
            val_l = s_rlow[idx]
            val_h = s_rhigh[idx]
            ax3.barh(y_pos[idx], val_l - base_rate, left=base_rate, height=bar_height, color='#1E88E5', edgecolor='black', linewidth=1.2)
            ax3.barh(y_pos[idx], val_h - base_rate, left=base_rate, height=bar_height, color='#D81B60', edgecolor='black', linewidth=1.2)
            
        ax3.axvline(base_rate, color='black', linestyle='--', linewidth=2, label=f'Baseline ({base_rate:.2f}/s)')
        ax3.set_xlabel('Peak Strain Rate (1/s)', fontsize=14, fontweight='bold')
        ax3.set_title(f'(c) Peak Strain Rate [Baseline: {base_rate:.2f}/s]', fontsize=14, fontweight='bold')
        ax3.legend(loc='lower right', frameon=True, fontsize=10)
        ax3.spines['top'].set_visible(False)
        ax3.spines['right'].set_visible(False)
        
        fig.suptitle(f'Tornado Sensitivity Analysis: {lig} Dynamic Mechanics', fontsize=16, fontweight='bold', y=0.98)
        fig.tight_layout()
        
        out_png = os.path.join(tornado_dir, f"Tornado_{lig}.png")
        out_svg = os.path.join(tornado_dir, f"Tornado_{lig}.svg")
        fig.savefig(out_png, dpi=300, bbox_inches='tight')
        fig.savefig(out_svg, bbox_inches='tight')
        plt.close(fig)
        print(f"  Saved: {out_png}")

    df_tornado_summary = pd.DataFrame(tornado_summary_records)
    df_multilevel = pd.DataFrame(multilevel_records)
    return df_tornado_summary, df_multilevel
