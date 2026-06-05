# Ion-Induced Electron Emission Model

This repository contains a Python implementation of an ion-induced electron emission model for metal and carbon surfaces exposed to energetic ion bombardment.

The code reads SRIM/TRIM output files, reconstructs primary projectile and recoil trajectories, generates electron excitation events, transports excited electrons through the target, and computes electron emission yields.

The model includes:

- Binary-collision electron excitation from primary projectiles
- Binary-collision electron excitation from recoils
- Firsov-type electronic excitation using TFM and ZBL screened potentials
- Electron transport / ray tracing inside the target
- Elastic, plasmon, and residual inelastic scattering channels
- Surface transmission through a work-function barrier
- Potential emission through Auger neutralization
- Export of raw and processed data for plotting

# Repository Structure

Recommended folder structure:

```text
project_root/
├── ion_induced_electron_emission.py
├── README.md
├── SRIM Outputs/
│   ├── COLLISON.txt
│   ├── BACKSCAT.txt
│   └── EXYZ.txt
└── results/
```

The `SRIM Outputs/` folder should contain the required SRIM/TRIM output files. This folder name matches the default folder name used by SRIM when saving output files.

The `results/` folder is where the script writes output files.

By default, the path section in the script can be set as:

```python
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "SRIM Outputs"
RESULTS_DIR = BASE_DIR / "results"
COLLISON_PATH = DATA_DIR / "COLLISON.txt"
BACKSCAT_PATH = DATA_DIR / "BACKSCAT.txt"
XYZ_PATH = DATA_DIR / "EXYZ.txt"
```

Note: SRIM names the collision-history file `COLLISON.txt`. The spelling is intentionally preserved in the code.

# Required Input Files

The script requires the following SRIM/TRIM output files:

```text
COLLISON.txt
BACKSCAT.txt
EXYZ.txt
```

By default, the script expects these files to be located in:

```text
SRIM Outputs/
```

The default path settings are:

```python
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "SRIM Outputs"
RESULTS_DIR = BASE_DIR / "results"
COLLISON_PATH = DATA_DIR / "COLLISON.txt"
BACKSCAT_PATH = DATA_DIR / "BACKSCAT.txt"
XYZ_PATH = DATA_DIR / "EXYZ.txt"
```

# Generating the Required SRIM/TRIM Files

Before running the Python script, generate the required input files using TRIM.

1. Open TRIM.
2. Select the projectile species, target material, projectile energy, and collision geometry corresponding to the case you want to simulate.
3. Under Type of TRIM Calculation, select:

```text
Detailed Calculation with Full Damage Cascades
```

4. Make sure the target thickness is large enough to avoid transmitted ions. The target should be thick enough for the incident ions to stop inside the material.
5. Choose the total number of ions to simulate. Because SRIM/TRIM may not properly write the final entries of some output files, run slightly more ions than you intend to process in the Python script.

For example, if the Python script uses:

```python
ION_MAX = 5000
```

then run TRIM with:

```text
5010 ions
```

In general, run:

```text
ION_MAX + 10 ions
```

6. In the TRIM output options, enable:

```text
Backscattered Ions
Collision Details
```

7. For the Special EXYZ file increment, enter:

```text
10
```

8. Run TRIM.
9. After the run finishes, keep the output files in the default SRIM output folder:

```text
SRIM Outputs/
```

Alternatively, save them in a custom folder and update `DATA_DIR` in the Python script.

The Python script requires the following TRIM output files:

```text
COLLISON.txt
BACKSCAT.txt
EXYZ.txt
```

Make sure these files are located in the folder specified by:

```python
DATA_DIR
```

# Changing Input and Output Paths

If your SRIM/TRIM files are stored elsewhere, modify the `DATA_DIR` and `RESULTS_DIR` variables near the top of the script.

Example for Windows:

```python
DATA_DIR = Path(r"C:\Users\YourName\Desktop\SRIM Outputs")
RESULTS_DIR = Path(r"C:\Users\YourName\Desktop\IIEE Results")
```

Then the script will look for:

```python
DATA_DIR / "COLLISON.txt"
DATA_DIR / "BACKSCAT.txt"
DATA_DIR / "EXYZ.txt"
```

and will save results to:

```python
RESULTS_DIR
```

# Python Requirements

The script requires Python 3.10 or newer.

Required packages:

```text
numpy
matplotlib
```

Install them with:

```bash
pip install numpy matplotlib
```

`matplotlib` is only required if plots are enabled.

# Basic Usage

1. Generate the required SRIM/TRIM output files using Detailed Calculation with Full Damage Cascades.
2. When selecting the number of ions in TRIM, run 10 more ions than you intend to process in Python. For example, if the Python script uses:

```python
ION_MAX = 1000
```

then run TRIM with:

```text
1010 ions
```

3. In TRIM, enable:

```text
Backscattered Ions
Collision Details
```

and set the Special EXYZ file increment to:

```text
10
```

4. Place the resulting files in the input folder:

```text
SRIM Outputs/
```

The folder should contain:

```text
COLLISON.txt
BACKSCAT.txt
EXYZ.txt
```

5. Open `ion_induced_electron_emission.py`.
6. Edit the user-configuration section near the top of the script.
7. Run:

```bash
python ion_induced_electron_emission.py
```

# Main User Inputs

The main simulation inputs are near the top of the script:

```python
E0_KEV = 3.0
ION_MAX = 1000
T_K = 300.0
PROJECTILE = "Ar"
TARGET_MATERIAL = "Mo"
```

where:

- `E0_KEV` is the projectile impact energy at the target surface, in keV.
- `ION_MAX` is the number of incident ions to process from the SRIM/TRIM files.
- `T_K` is the target temperature, in K.
- `PROJECTILE` selects the incident ion species.
- `TARGET_MATERIAL` selects the target material.

The selected `E0_KEV`, `PROJECTILE`, and `TARGET_MATERIAL` should match the SRIM/TRIM simulation that produced the input files.

# Available Projectiles

The current projectile database includes:

```text
H
Ar
Kr
Xe
In
```

Example:

```python
PROJECTILE = "Ar"
```

# Available Target Materials

The current material database includes:

```text
Fe
C
Cu
W
Ag
Au
Mo
Ni
Al
```

Example:

```python
TARGET_MATERIAL = "Mo"
```

# Output Controls

The following flags control plots and terminal output:

```python
SHOW_PLOTS = True
SHOW_RECOIL_PLOT = False
PRINT_FIRSOV_THRESHOLDS = True
PRINT_YIELD_TABLE = True
PRINT_TOTALS = True
PRINT_RECOIL_SUMMARY = False
PRINT_FILE_SAVE_MESSAGES = False
PRINT_QUICK_STATS = False
PRINT_RAYTRACE_STATS = False
SAVE_TIKZ_DATA = True
```

Recommended default behavior:

- Show the main spectra.
- Do not show the recoil-energy plot.
- Print only Firsov thresholds, the yield table, and total yields.
- Save raw and processed data files.

For a silent or batch run, use:

```python
SHOW_PLOTS = False
PRINT_FIRSOV_THRESHOLDS = True
PRINT_YIELD_TABLE = True
PRINT_TOTALS = True
SAVE_TIKZ_DATA = True
```

# Main Terminal Output

By default, the script prints:

1. Firsov threshold energies:

```text
Firsov threshold projectile TFM Elab (keV)
Firsov threshold projectile ZBL Elab (keV)
Firsov threshold recoil TFM Elab (keV)
Firsov threshold recoil ZBL Elab (keV)
```

2. Emission yields by contribution:

```text
BCA projectile
BCA recoil
Firsov TFM projectile/recoil, LOW/MEAN/HIGH
Firsov ZBL projectile/recoil, LOW/MEAN/HIGH
Potential emission
```

3. Total yields:

```text
Total BCA yield
Total Firsov ZBL yield, LOW/MEAN/HIGH
Potential emission yield
Total IIEE yield, LOW/MEAN/HIGH
```

# Generated Plots

When `SHOW_PLOTS = True`, the script displays:

1. Inelastic energy-loss spectrum
2. Emitted-electron energy spectrum
3. Emitted-electron angular distribution

The recoil-energy distribution plot is disabled by default and can be enabled with:

```python
SHOW_RECOIL_PLOT = True
```

# Generated Output Files

When `SAVE_TIKZ_DATA = True`, the script writes data files to `RESULTS_DIR`.

Typical outputs include:

```text
energy_loss_spectrum_<case>.dat
energy_loss_raw_<case>.dat
emitted_energy_spectrum_<case>.dat
emitted_energy_raw_<case>.dat
emitted_angle_spectrum_<case>.dat
emitted_angle_raw_<case>.dat
emitted_energy_angle_raw_<case>.dat
firsov_zbl_primary_E2_depth_raw_<case>.dat
firsov_zbl_recoil_E2_depth_raw_<case>.dat
bca_projectile_electrons_E2_ge_WF.txt
zbl_firsov_excited_electrons.txt
```

where `<case>` is generated from the projectile, target, and impact energy.

Example:

```text
Ar_Mo_3keV
```

# Changing the Output File Prefix

By default, the output tag is:

```python
OUTPUT_TAG = f"{PROJECTILE}_{TARGET_MATERIAL}_{E0_KEV:g}keV"
```

To use a custom filename prefix, set:

```python
CUSTOM_OUTPUT_TAG = "my_custom_run"
```

Otherwise, leave:

```python
CUSTOM_OUTPUT_TAG = None
```

# Material-Dependent Firsov Absorption Factor

By default, the script uses an internal material-dependent `f(v)` database:

```python
USE_MATERIAL_F_DATABASE = True
```

If the selected target material is not included in the `f(v)` database, or if you want to use a fixed value instead, set:

```python
USE_MATERIAL_F_DATABASE = False
F_FIRSOV_ABSORB = 0.5
```

where `F_FIRSOV_ABSORB` is the fraction of the Firsov inelastic energy assigned to the excited electron.

# Adding a New Projectile

To add a new projectile, add an entry to `PROJECTILE_DB`.

Each projectile entry should include:

```text
Z_PROJECTILE
M_PROJECTILE_AMU
R_VDW_PROJECTILE_A
U_ION_EV
POTENTIAL_EMISSION_N
```

Example:

```python
"Ar": {
    "Z_PROJECTILE": 18,
    "M_PROJECTILE_AMU": 39.948,
    "R_VDW_PROJECTILE_A": 1.88,
    "U_ION_EV": 14.7,
    "POTENTIAL_EMISSION_N": 15000,
},
```

# Adding a New Target Material

To add a new target, add an entry to `MATERIAL_DB`.

Each material entry should include:

```text
Z
M_AMU
rho_g_cm3
N_ATOMS_CM3
WF_EV
EF_EV
N_FREE_E_CM3
E_PLASMON_EV
R_VDW_RECOIL_A
PLASMON_Z
EL_A1
EL_B1
EL_C1
EL_D1
EL_EPARAM
EL_A2
EL_B2
EL_C2
EL_D2
IMFP_TABLE
```

If `USE_MATERIAL_F_DATABASE = True`, the target material should also exist in `F_V_DB`.

Otherwise, set:

```python
USE_MATERIAL_F_DATABASE = False
```

# Important Notes

- The SRIM/TRIM files must correspond to the selected projectile, target, energy, and number of ions.
- `ION_MAX` should not exceed the number of ions available in the SRIM/TRIM output files.
- Because SRIM/TRIM may not properly write the final entries of some files, it is recommended to run `ION_MAX + 10` ions in TRIM.
- The code assumes lengths in Angstrom where indicated.
- Energies are generally in eV, except projectile input energy `E0_KEV`, which is in keV.
- The output yield is reported per incident ion.
- The material database contains model parameters and tabulated values used by the transport and excitation models. Users should verify these values before applying the model to new materials.

# Quick Example

For a 3 keV Ar ion simulation on Mo using 1000 processed ions:

```python
E0_KEV = 3.0
ION_MAX = 1000
T_K = 300.0
PROJECTILE = "Ar"
TARGET_MATERIAL = "Mo"
```

In TRIM:

1. Select Ar as the projectile.
2. Select Mo as the target.
3. Set the projectile energy to 3 keV.
4. Select the desired collision geometry.
5. Under Type of TRIM Calculation, select:

```text
Detailed Calculation with Full Damage Cascades
```

6. Choose a target thickness large enough to avoid transmitted ions.
7. Since the Python script will process 1000 ions, run TRIM with:

```text
1010 ions
```

8. Enable:

```text
Backscattered Ions
Collision Details
```

9. Set the Special EXYZ file increment to:

```text
10
```

10. Run TRIM.

After the run, place the SRIM/TRIM files in:

```text
SRIM Outputs/
```

The folder should contain:

```text
COLLISON.txt
BACKSCAT.txt
EXYZ.txt
```

Then run:

```bash
python ion_induced_electron_emission.py
```

Results will be saved in:

```text
results/
```

# License

This script is open and free to use. Please cite the associated work if you use or modify this code for research, publication, or derivative modeling.

# Citation

```bibtex
@article{fernandez2025analytical,
  title={Analytical quantum model of potential electron emission from metal surfaces by low-energy noble gas ions},
  author={Fernandez-Coppel, Jorge and Wirz, Richard E and Marian, Jaime},
  journal={Applied Surface Science},
  volume={707},
  pages={163251},
  year={2025},
  publisher={Elsevier}
}

@article{fernandez2024fully,
  title={Fully discrete model of kinetic ion-induced electron emission from metal surfaces},
  author={Fernandez-Coppel, Jorge and Wirz, Richard and Marian, Jaime},
  journal={Journal of Applied Physics},
  volume={135},
  number={8},
  year={2024},
  publisher={AIP Publishing}
}

@phdthesis{fernandez-coppel2026ion,
  author={Fernandez-coppel Velasco,Jorge},
  year={2026},
  title={Ion-Induced Electron Emission From Facility Walls During High-Power Electric Thruster Testing},
  journal={ProQuest Dissertations and Theses},
  pages={193},
  note={Copyright - Database copyright ProQuest LLC; ProQuest does not claim copyright in the individual underlying works; Last updated - 2026-06-03},
  abstract={High-power electric propulsion systems are increasingly used for spacecraft station-keeping, orbital transfer, and deep-space missions, yet their ground-based qualification relies on measurements performed inside vacuum facilities. In these facilities, energetic plume species interact with chamber walls and diagnostic surfaces, producing electron emission that can modify plasma sheaths, alter local charge balance, and contribute to facility effects. While electron-induced secondary electron emission has been widely studied for relevant materials and energy ranges, ion-induced electron emission from low-energy propellant ions incident on facility-relevant surfaces remains comparatively under-characterized, particularly in the energy regime relevant to electric propulsion ground testing. This dissertation investigates ion-induced electron emission from facility wall materials during electric thruster testing. A physics-based computational framework is developed to describe electron emission from ion-surface interactions through potential and kinetic electron-emission mechanisms. Potential emission is modeled through Auger neutralization as the incoming ion approaches the surface, while kinetic emission is described through electron excitation processes associated with ion transport in the solid. These include direct excitations from binary collisions between the ion and quasi-free conduction electrons, as well as Firsov-type inelastic energy transfer during atomic collisions. A Monte Carlo ray-tracing algorithm is also developed to model electron transport, tracking excited electrons as they undergo elastic and inelastic scattering before either thermalizing in the target or escaping through the surface barrier. The resulting framework is applied to xenon, krypton, and argon ions incident on molybdenum, copper, tungsten, gold, silver, nickel, iron, stainless-steel, and amorphous-carbon surfaces over low-to-intermediate impact energies. The calculations provide predicted electron yields, emitted-energy distributions, angular distributions, excitation-depth distributions, and inelastic energy-loss spectra. These results clarify the relative importance of kinetic and potential emission mechanisms, the role of material properties in controlling emission probability, and the extent to which low-energy ion impacts can contribute to facility-induced perturbations in electric propulsion experiments. Overall, this work provides a computational basis for estimating ion-induced electron emission under electric propulsion ground-test conditions and supplies material and energy-dependent emission data for use in predictive engineering models of facility effects, or other fields were IIEE may be relevant.},
  keywords={Electric propulsion systems; Electron emission; Facility effects; Solid-state physics; Applied physics; Aerospace engineering; Materials science; Engineering; Plasma physics; 0794:Materials science; 0538:Aerospace engineering; 0759:Plasma physics; 0537:Engineering; 0215:Applied physics},
  isbn={9798247949060},
  language={English},
  url={https://www.proquest.com/dissertations-theses/ion-induced-electron-emission-facility-walls/docview/3348082499/se-2}
}
```
