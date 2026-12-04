"""Cohort inferential statistical analysis across participants, tempos, and conditions."""

import os
import sys
import numpy as np
import pandas as pd
import scipy.stats as stats
from statsmodels.stats.anova import AnovaRM

_SCRIPTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from common import LIGAMENTS as ALL_LIGAMENTS, SIM, SUBJECTS as _COMMON_SUBJECTS

SUBJECTS = [(sid, folder, name) for sid, name, folder, _ in _COMMON_SUBJECTS]
PRIMARY_LIGAMENTS = ['pRCL', 'LUCL', 'aaUCL', 'caUCL', 'paUCL', 'pUCL', 'pmCAP', 'plCAP']


def load_all_cohort_data(sim_dir=SIM):
    print("Loading cohort simulation data across 6 participants...")
    records = []

    for sub_id, sub_folder, sub_name in SUBJECTS:
        folder_path = os.path.join(sim_dir, sub_folder)
        res_dir = os.path.join(folder_path, "Analysis Results")
        if not os.path.exists(res_dir):
            res_dir = os.path.join(folder_path, "Analysis results")
            
        force_file  = os.path.join(res_dir, f"{sub_name} Bicep_Forces.xlsx")
        strain_file = os.path.join(res_dir, f"{sub_name} Bicep_Strains.xlsx")
        rate_file   = os.path.join(res_dir, f"{sub_name} Bicep_StrainRates.xlsx")
        length_file = os.path.join(res_dir, f"{sub_name} Bicep_Lengths.xlsx")
        
        xls_f = pd.ExcelFile(force_file)
        xls_s = pd.ExcelFile(strain_file)
        xls_r = pd.ExcelFile(rate_file)
        xls_l = pd.ExcelFile(length_file) if os.path.exists(length_file) else None
        
        for lig in ALL_LIGAMENTS:
            if lig not in xls_f.sheet_names:
                continue
            df_f = pd.read_excel(xls_f, lig)
            df_s = pd.read_excel(xls_s, lig)
            df_r = pd.read_excel(xls_r, lig)
            df_l = pd.read_excel(xls_l, lig) if xls_l and lig in xls_l.sheet_names else None
            
            trial_cols = [c for c in df_f.columns if c != 'Cycle %']
            for trial in trial_cols:
                parts = trial.split('_')
                cond_type = parts[0]   # 'nor' or 'rest'
                tempo_type = parts[1]  # 'fast', 'med', 'slow'
                
                f_series = df_f[trial]
                s_series = df_s[trial]
                r_series = df_r[trial]
                l_series = df_l[trial] if df_l is not None and trial in df_l.columns else None
                
                peak_f = float(f_series.max())
                mean_f = float(f_series.mean())
                peak_s = float(s_series.max()) * 100.0   # convert to %
                min_s  = float(s_series.min()) * 100.0
                peak_r = float(r_series.max())           # s^-1
                peak_idx = int(f_series.idxmax())
                peak_cycle_pct = float(df_f['Cycle %'].iloc[peak_idx])
                
                records.append({
                    'Subject': sub_name,
                    'Condition': cond_type,
                    'Tempo': tempo_type,
                    'Trial': trial,
                    'Ligament': lig,
                    'Is_Primary': lig in PRIMARY_LIGAMENTS,
                    'Peak_Force_N': peak_f,
                    'Mean_Force_N': mean_f,
                    'Peak_Strain_pct': peak_s,
                    'Min_Strain_pct': min_s,
                    'Peak_StrainRate_s1': peak_r,
                    'Peak_Cycle_pct': peak_cycle_pct
                })
                
    df = pd.DataFrame(records)
    print(f"Aggregated {len(df)} participant-trial-ligament observations.")
    return df


def compute_descriptives(df):
    print("Computing descriptive statistics...")
    summary_list = []
    
    for (lig, cond, tempo), group in df.groupby(['Ligament', 'Condition', 'Tempo']):
        n = len(group)
        f = group['Peak_Force_N'].values
        s = group['Peak_Strain_pct'].values
        r = group['Peak_StrainRate_s1'].values
        
        f_mean, f_std = np.mean(f), np.std(f, ddof=1)
        f_sem = f_std / np.sqrt(n) if n > 1 else 0.0
        f_ci95 = stats.t.ppf(0.975, df=n-1) * f_sem if n > 1 else 0.0
        
        s_mean, s_std = np.mean(s), np.std(s, ddof=1)
        s_sem = s_std / np.sqrt(n) if n > 1 else 0.0
        
        r_mean, r_std = np.mean(r), np.std(r, ddof=1)
        r_sem = r_std / np.sqrt(n) if n > 1 else 0.0
        
        cyc = group['Peak_Cycle_pct'].values
        cyc_mean, cyc_std = np.mean(cyc), np.std(cyc, ddof=1)
        
        summary_list.append({
            'Ligament': lig,
            'Condition': cond,
            'Tempo': tempo,
            'N': n,
            'Force_Mean_N': f_mean,
            'Force_SD_N': f_std,
            'Force_SEM_N': f_sem,
            'Force_Median_N': np.median(f),
            'Force_IQR_N': np.percentile(f, 75) - np.percentile(f, 25),
            'Force_95CI_Low_N': f_mean - f_ci95,
            'Force_95CI_High_N': f_mean + f_ci95,
            'Strain_Mean_pct': s_mean,
            'Strain_SD_pct': s_std,
            'Strain_SEM_pct': s_sem,
            'StrainRate_Mean_s1': r_mean,
            'StrainRate_SD_s1': r_std,
            'StrainRate_SEM_s1': r_sem,
            'Peak_Cycle_Mean': cyc_mean,
            'Peak_Cycle_SD': cyc_std
        })
        
    df_desc = pd.DataFrame(summary_list)
    return df_desc

def run_omnibus_anova(df_nor_primary):
    print("Running two-way repeated-measures ANOVA (Ligament x Tempo)...")
    results = []
    
    dep_vars = [
        ('Peak_Force_N', 'Peak Dynamic Force (N)'),
        ('Peak_Strain_pct', 'Peak Strain (%)'),
        ('Peak_StrainRate_s1', 'Peak Strain Rate (s^-1)'),
        ('Mean_Force_N', 'Mean Cycle Force (N)')
    ]
    
    for col, name in dep_vars:
        aov = AnovaRM(df_nor_primary, col, 'Subject', within=['Ligament', 'Tempo']).fit()
        tbl = aov.anova_table.copy()
        
        # Add effect size (partial eta squared)
        eta_p2_list = []
        for idx, row in tbl.iterrows():
            f_val = row['F Value']
            num_df = row['Num DF']
            den_df = row['Den DF']
            eta_p2 = (f_val * num_df) / (f_val * num_df + den_df) if (f_val * num_df + den_df) > 0 else 0.0
            eta_p2_list.append(eta_p2)
            
        tbl['Partial_Eta_Squared'] = eta_p2_list
        tbl['Dependent_Variable'] = name
        tbl.reset_index(names='Source', inplace=True)
        results.append(tbl)
        
    df_omnibus = pd.concat(results, ignore_index=True)
    return df_omnibus

def run_per_ligament_anova(df_nor_primary):
    print("Running one-way RM ANOVA and pairwise tests per ligament...")
    aov_records = []
    posthoc_records = []
    
    for lig in PRIMARY_LIGAMENTS:
        df_lig = df_nor_primary[df_nor_primary['Ligament'] == lig].copy()
        
        # 1-Way RM ANOVA on Force
        aov = AnovaRM(df_lig, 'Peak_Force_N', 'Subject', within=['Tempo']).fit()
        f_val = float(aov.anova_table['F Value'].iloc[0])
        num_df = float(aov.anova_table['Num DF'].iloc[0])
        den_df = float(aov.anova_table['Den DF'].iloc[0])
        p_val = float(aov.anova_table['Pr > F'].iloc[0])
        eta_p2 = (f_val * num_df) / (f_val * num_df + den_df)
        
        # Calculate Greenhouse-Geisser Epsilon for sphericity
        # Pivot matrix: rows = subjects, cols = tempos
        piv = df_lig.pivot(index='Subject', columns='Tempo', values='Peak_Force_N')[['fast', 'med', 'slow']].values
        k = piv.shape[1] # 3
        cov = np.cov(piv, rowvar=False)
        mean_var = np.mean(np.diag(cov))
        mean_cov = np.mean(cov)
        var_diag = np.var(np.diag(cov), ddof=0)
        sum_sq_cov = np.sum(cov**2)
        
        # Box / Greenhouse-Geisser epsilon formula
        num_eps = (k * (mean_var - mean_cov))**2
        den_eps = (k - 1) * (sum_sq_cov - 2 * k * np.sum(np.mean(cov, axis=0)**2) + k**2 * mean_cov**2)
        eps_gg = float(np.clip(num_eps / den_eps if den_eps > 0 else 1.0, 1.0/(k-1), 1.0))
        p_gg = float(stats.f.sf(f_val, num_df * eps_gg, den_df * eps_gg))
        
        aov_records.append({
            'Ligament': lig,
            'F_Value': f_val,
            'Num_DF': num_df,
            'Den_DF': den_df,
            'p_value': p_val,
            'GG_Epsilon': eps_gg,
            'p_value_GG': p_gg,
            'Partial_Eta_Squared': eta_p2,
            'Significant_05': p_val < 0.05
        })
        
        # Pairwise Post-Hoc Paired t-tests
        v_fast = df_lig[df_lig['Tempo'] == 'fast']['Peak_Force_N'].values
        v_med  = df_lig[df_lig['Tempo'] == 'med']['Peak_Force_N'].values
        v_slow = df_lig[df_lig['Tempo'] == 'slow']['Peak_Force_N'].values
        
        pairs = [
            ('Fast', 'Medium', v_fast, v_med),
            ('Fast', 'Slow', v_fast, v_slow),
            ('Medium', 'Slow', v_med, v_slow)
        ]
        
        lig_pair_tests = []
        for name_a, name_b, arr_a, arr_b in pairs:
            diff = arr_a - arr_b
            mean_diff = float(np.mean(diff))
            std_diff = float(np.std(diff, ddof=1))
            t_stat, p_raw = stats.ttest_rel(arr_a, arr_b)
            cohen_dz = float(mean_diff / std_diff if std_diff > 0 else 0.0)
            lig_pair_tests.append({
                'Ligament': lig,
                'Comparison': f"{name_a} vs. {name_b}",
                'Mean_Diff_N': mean_diff,
                'Std_Diff_N': std_diff,
                't_Statistic': t_stat,
                'df': len(arr_a) - 1,
                'p_raw': p_raw,
                'Cohen_dz': cohen_dz
            })
            
        # Holm adjustment across the 3 pairwise comparisons for this ligament
        lig_pair_tests.sort(key=lambda x: x['p_raw'])
        m_pair = len(lig_pair_tests)
        run_max_p = 0.0
        for idx_p, ptest in enumerate(lig_pair_tests):
            val = min(1.0, ptest['p_raw'] * (m_pair - idx_p))
            run_max_p = max(run_max_p, val)
            ptest['p_Holm'] = run_max_p
            ptest['p_bonferroni'] = min(1.0, ptest['p_raw'] * m_pair)
            ptest['Significant_Holm'] = ptest['p_Holm'] < 0.05
            ptest['Significant_Bonf'] = ptest['p_bonferroni'] < 0.05
            posthoc_records.append(ptest)
            
    df_aov_per_lig = pd.DataFrame(aov_records)
    
    # Multiple-comparison corrections across the 8 primary bundles
    m = len(df_aov_per_lig)
    df_aov_per_lig = df_aov_per_lig.sort_values('p_value').reset_index(drop=True)
    df_aov_per_lig['Holm_Rank'] = np.arange(1, m + 1)
    df_aov_per_lig['Bonferroni_Alpha'] = 0.05 / m  # 0.00625
    df_aov_per_lig['Holm_Alpha'] = 0.05 / (m - df_aov_per_lig['Holm_Rank'] + 1)
    df_aov_per_lig['p_Bonferroni'] = np.minimum(1.0, df_aov_per_lig['p_value'] * m)
    
    # Step-down Holm adjusted p-values enforcing monotonicity
    p_holm_adj = []
    running_max = 0.0
    for idx, row in df_aov_per_lig.iterrows():
        val = min(1.0, row['p_value'] * (m - row['Holm_Rank'] + 1))
        running_max = max(running_max, val)
        p_holm_adj.append(min(1.0, running_max))
    df_aov_per_lig['p_Holm'] = p_holm_adj
    df_aov_per_lig['Sig_Uncorrected'] = df_aov_per_lig['p_value'] < 0.05
    df_aov_per_lig['Sig_Bonferroni'] = df_aov_per_lig['p_value'] < df_aov_per_lig['Bonferroni_Alpha']
    df_aov_per_lig['Sig_Holm'] = df_aov_per_lig['p_Holm'] < 0.05

    df_posthoc = pd.DataFrame(posthoc_records)
    return df_aov_per_lig, df_posthoc

def run_condition_analysis(df_all):
    print("Running continuous vs isometric-pause condition ANOVA...")
    # Balanced comparison across all 6 subjects for Fast and Med
    df_cond_sub = df_all[(df_all['Is_Primary']) & (df_all['Tempo'].isin(['fast', 'med']))].copy()
    
    cond_records = []
    for lig in PRIMARY_LIGAMENTS:
        df_l = df_cond_sub[df_cond_sub['Ligament'] == lig]
        aov = AnovaRM(df_l, 'Peak_Force_N', 'Subject', within=['Condition', 'Tempo']).fit()
        tbl = aov.anova_table.copy()
        
        row_cond = tbl.loc['Condition']
        f_cond, p_cond = row_cond['F Value'], row_cond['Pr > F']
        eta_cond = (f_cond * row_cond['Num DF']) / (f_cond * row_cond['Num DF'] + row_cond['Den DF'])
        
        row_tempo = tbl.loc['Tempo']
        f_tempo, p_tempo = row_tempo['F Value'], row_tempo['Pr > F']
        eta_tempo = (f_tempo * row_tempo['Num DF']) / (f_tempo * row_tempo['Num DF'] + row_tempo['Den DF'])
        
        row_int = tbl.loc['Condition:Tempo']
        f_int, p_int = row_int['F Value'], row_int['Pr > F']
        eta_int = (f_int * row_int['Num DF']) / (f_int * row_int['Num DF'] + row_int['Den DF'])
        
        nor_mean = df_l[df_l['Condition'] == 'nor']['Peak_Force_N'].mean()
        rest_mean = df_l[df_l['Condition'] == 'rest']['Peak_Force_N'].mean()
        
        cond_records.append({
            'Ligament': lig,
            'Continuous_CONT_Mean_N': nor_mean,
            'Isometric_Pause_PAUS_Mean_N': rest_mean,
            'Normal_Mean_N': nor_mean,        # Backward compatibility
            'Restricted_Mean_N': rest_mean,  # Backward compatibility
            'Delta_N': rest_mean - nor_mean,
            'Pct_Change': ((rest_mean - nor_mean) / nor_mean) * 100.0,
            'F_Condition': f_cond,
            'p_Condition': p_cond,
            'Eta_p2_Condition': eta_cond,
            'F_Tempo': f_tempo,
            'p_Tempo': p_tempo,
            'F_Interaction': f_int,
            'p_Interaction': p_int
        })
        
    df_condition = pd.DataFrame(cond_records)
    return df_condition

