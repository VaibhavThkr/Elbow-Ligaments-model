# Subject-Specific Elbow Ligament Model

OpenSim 4.0 musculoskeletal elbow models ($n = 6$ participants, `S1`–`S6`) and analysis scripts for passive ligament and capsular mechanics during continuous and paused elbow flexion-extension. The model aligns the humeroulnar flexion-extension axis anatomically and represents the radial collateral complex as a three-fiber fan (`aRCL`, `cRCL`, `pRCL`) alongside the lateral ulnar collateral (`LUCL`), medial collateral complex (`aaUCL`, `caUCL`, `paUCL`, `pUCL`, `tUCL`), annular and accessory structures (`aAL`, `pAL`, `ALCL`), quadrate ligament (`QL`), oblique cord (`OC`), and joint capsule (`amCAP`, `alCAP`, `pmCAP`, `plCAP`).

## Directory Layout

- `inputs/` — Baseline constitutive parameters and resting-length target definitions (`calibration_inputs.xlsx`).
- `models/` — Calibrated OpenSim 4.0 models (`calibrated_devita_nlsr/Elbow_model-S1..S6.osim`) and bone/cartilage geometry meshes (`Geometry/`).
- `simulations/` — Per-participant `AnalyzeTool` setups (`setup_analyze.xml`) and cycle-normalized Excel workbooks (`Forces`, `Lengths`, `Strains`, `StrainRates`), plus the `flexion_sweep_0_to_150.mot` template motion. Raw marker trajectories (`.trc`), coordinate files (`.mot`), and OpenSim `.sto` time histories are excluded via `.gitignore`.
- `results/` — Cross-participant average workbooks (`Cross_Subject_Average/`), calibration/statistical/sensitivity tables (`tables/`), and exported figures (`figures/`).
- `verification/` — Standalone check comparing the compiled `NLSR_Plugin.dll` against the closed-form Python evaluation (`check_plugin.py`, outputs in `output/`).
- `scripts/` — Processing pipeline (`common.py`, `eta_calibration.py`, `01`–`11`, `run_all.py`) and helper modules in `scripts/helpers/`.

## Constitutive Model and Calibration

Ligament forces are evaluated from filtered OpenSim `MuscleAnalysis` lengths using the De Vita and Slaughter non-linear strain-rate dependent (NLSR) formulation for $\varepsilon = L/L_0 - 1 > 0$:

$$F(\varepsilon, \dot{\varepsilon}) = \min\!\left(F_{\max},\; \max\!\left(0,\; A \left[ K \left(\varepsilon P(\varepsilon) - \beta\,\Gamma\!\left(1 + \frac{1}{\alpha}\right)\gamma\!\left(1 + \frac{1}{\alpha},\,\left(\frac{\varepsilon}{\beta}\right)^\alpha\right)\right) + \eta^* \dot{\varepsilon} P(\varepsilon) \right]\right)\right)$$

where $P(\varepsilon) = 1 - \exp\!\left(-(\varepsilon/\beta)^\alpha\right)$, $A$ is PCSA, $\eta^*$ is dynamic viscosity, and $F_{\max}$ is the tensile force ceiling ($F = 0$ when $\varepsilon \le 0$).

- **Inverse kinematics (`01_inverse_kinematics.py`):** Flexion range opened to $-10^\circ\text{--}180^\circ$ to avoid artificial capping at $150^\circ$, with a `+z` wrap cylinder (`capsule_wrap_ant_alCAP`) for `alCAP` path continuity.
- **Resting lengths ($L_0$):** Calibrated per participant via $L_0 = \max\!\big(L_{\text{start}}/(1 + \varepsilon_0),\; L_{\max}/(1 + \varepsilon_{\text{peak}})\big)$ (`results/tables/L0_Calibration.xlsx`).
- **Viscosity ($\eta^*$):** Solved via Brent's method (`eta_calibration.py`) on the cohort-mean continuous fast cycle ($6\text{ Hz}$ low-pass filter, $1.0\text{ s}$ reference rate) such that peak total force equals $1.30\times$ peak elastic force (`results/tables/Eta_Calibration.xlsx`).

Full calibrated geometric, NLSR, and Blankevoort fit parameters are saved in `results/tables/Calibrated_Parameters.xlsx`.

## Requirements and Usage

Python 3.9+ with packages listed in `requirements.txt`:

```bash
pip install -r requirements.txt
```

Scripts `06_statistics.py`, `08_sensitivity_analysis.py`, and `10_parameter_table.py` run directly from the included Excel workbooks and `.osim` models. Scripts `01`–`05`, `07`, `09`, and Figure S6 generation in `11` require the local `.trc`/`.mot` motion files and OpenSim `.sto` time histories (and `01`, `03`, and `verification/check_plugin.py` require OpenSim 4.0 CLI with `NLSR_Plugin.dll`):

```bash
python scripts/06_statistics.py
python scripts/08_sensitivity_analysis.py
python scripts/10_parameter_table.py
```

When local `.trc`, `.mot`, and OpenSim 4.0 CLI (`opensim-cmd` + `NLSR_Plugin.dll`) are present:

```bash
export OPENSIM_CMD=/path/to/opensim-cmd
export NLSR_PLUGIN=/path/to/NLSR_Plugin.dll
python scripts/run_all.py
```

## License

MIT License
