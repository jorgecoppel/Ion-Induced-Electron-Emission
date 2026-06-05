from __future__ import annotations

"""
Ion-induced electron emission simulation.

This script reads SRIM/TRIM output files, reconstructs ion and recoil tracks,
generates electron excitation events, transports excited electrons through the
target, and exports emission data for analysis or PGFPlots/TikZ plotting.

The numerical material database is defined below in MATERIAL_DB.
"""

# ============================================================
# IMPORTS
# ============================================================
from dataclasses import dataclass
from pathlib import Path
import math
import random
import re
import warnings
from typing import Any, Dict, Iterable, Iterator, List, Literal, Optional, Tuple

import numpy as np


# ============================================================
# USER CONFIGURATION
# ============================================================
# The script is intentionally configured from this section so that users do not
# need to modify the physics/model functions below.

# --- Simulation case ---
E0_KEV = 3.0        # Projectile impact energy at the target surface [keV]
ION_MAX = 1000      # Number of incident ions to process from the SRIM files
T_K = 300.0         # Target local temperature [K]

# --- Species selection ---
# Available projectiles in PROJECTILE_DB:
#   "H", "Ar", "Kr", "Xe", "In"
PROJECTILE = "Ar"

# Available targets in MATERIAL_DB:
#   "Fe", "C", "Cu", "W", "Ag", "Au", "Mo", "Ni", "Al"
TARGET_MATERIAL = "Mo"

# If True, the material-dependent Firsov prefactor is computed automatically
# from the internal f(v) database. If False, F_FIRSOV_ABSORB is used directly.
USE_MATERIAL_F_DATABASE = True


# ============================================================
# INPUT / OUTPUT PATHS
# ============================================================
# Repository-friendly default layout:
#
#   project_root/
#       ion_induced_electron_emission.py
#       data/
#           srim_outputs/
#               COLLISON.txt
#               BACKSCAT.txt
#               EXYZ.txt
#       results/
#
# These paths are relative to the location of this Python file.
# Users can change DATA_DIR and RESULTS_DIR if needed.

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = Path()           # Specify the path where SRIM/TRIM saves the data in your computer (Used as inputs)
RESULTS_DIR = Path()        # Specify the path where you would like to save all the different outputs from this code in your computer

# SRIM/TRIM output files.
#
# NOTE:
# The variable name COLLISON_PATH is intentionally preserved for backward
# compatibility with the rest of the script, even though SRIM's file is usually
# named COLLISON.txt.
COLLISON_PATH = DATA_DIR / "COLLISON.txt"
COLLISION_PATH = COLLISON_PATH  # Correctly spelled alias; safe to use later.

BACKSCAT_PATH = DATA_DIR / "BACKSCAT.txt"
XYZ_PATH = DATA_DIR / "EXYZ.txt"



# ============================================================
# TERMINAL OUTPUT / PLOT CONTROLS
# ============================================================
SAVE_TIKZ_DATA = True
SHOW_PLOTS = True
SHOW_RECOIL_PLOT = False

PRINT_FIRSOV_THRESHOLDS = True
PRINT_YIELD_TABLE = True
PRINT_TOTALS = True

PRINT_RECOIL_SUMMARY = False
PRINT_FILE_SAVE_MESSAGES = False
PRINT_QUICK_STATS = False
PRINT_RAYTRACE_STATS = False

# Set CUSTOM_OUTPUT_TAG to a string if you want a custom filename prefix.
# Example:
#   CUSTOM_OUTPUT_TAG = "Xe_W_6keV_validation_run"
CUSTOM_OUTPUT_TAG: Optional[str] = None

OUTPUT_TAG = CUSTOM_OUTPUT_TAG or f"{PROJECTILE}_{TARGET_MATERIAL}_{E0_KEV:g}keV"

# Inelastic energy-loss spectrum
ENERGY_LOSS_SPECTRUM_FILENAME = f"energy_loss_spectrum_{OUTPUT_TAG}.dat"
ENERGY_LOSS_RAW_FILENAME = f"energy_loss_raw_{OUTPUT_TAG}.dat"

# Emitted electron energy spectrum
EMITTED_ENERGY_SPECTRUM_FILENAME = f"emitted_energy_spectrum_{OUTPUT_TAG}.dat"
EMITTED_ENERGY_RAW_FILENAME = f"emitted_energy_raw_{OUTPUT_TAG}.dat"

# Emitted electron angle spectrum
EMITTED_ANGLE_SPECTRUM_FILENAME = f"emitted_angle_spectrum_{OUTPUT_TAG}.dat"
EMITTED_ANGLE_RAW_FILENAME = f"emitted_angle_raw_{OUTPUT_TAG}.dat"

# Paired raw emitted energy-angle data
EMITTED_ENERGY_ANGLE_RAW_FILENAME = f"emitted_energy_angle_raw_{OUTPUT_TAG}.dat"

# Raw ZBL/Firsov excited-electron energy-depth data
FIRSOV_ZBL_PRIMARY_E2_DEPTH_RAW_FILENAME = (
    f"firsov_zbl_primary_E2_depth_raw_{OUTPUT_TAG}.dat"
)
FIRSOV_ZBL_RECOIL_E2_DEPTH_RAW_FILENAME = (
    f"firsov_zbl_recoil_E2_depth_raw_{OUTPUT_TAG}.dat"
)


# ============================================================
# MANUAL PROJECTILE PARAMETERS
# ============================================================
# These values are used only when PROJECTILE is not found in PROJECTILE_DB.
# This keeps the script flexible for custom projectiles while preserving the
# database-based workflow for common species.

Z_PROJECTILE = 18
M_PROJECTILE_AMU = 39.948
R_VDW_PROJECTILE_A = 1.88       # Projectile van der Waals radius [Angstrom]
U_ION_EV = 14.7                 # Potential energy brought by ion [eV]

# By default, potential-emission statistics match the number of incident ions.
POTENTIAL_EMISSION_N = ION_MAX


# ============================================================
# MODEL OPTIONS
# ============================================================
# Fraction of the Firsov inelastic energy assigned to the excited electron.
# Used directly only when USE_MATERIAL_F_DATABASE is False.
F_FIRSOV_ABSORB = 0.5

# Include the projectile exit segment, when BACKSCAT data are available.
INCLUDE_EXIT_IN_PRIMARY = True


# ============================================================
# TARGET-MATERIAL DATABASE
# ============================================================
# Notes:
#   Z                : atomic number
#   M_AMU            : atomic mass [amu]
#   rho_g_cm3        : mass density [g/cm^3]
#   WF_EV            : work function used for emission threshold / barrier [eV]
#   EF_EV            : Fermi energy used for DOS sampling and IMFP abscissa [eV]
#   N_ATOMS_CM3      : atomic number density for elastic transport [cm^-3]
#   N_FREE_E_CM3     : free-electron density used in BCA electron counting [cm^-3]
#   E_PLASMON_EV     : plasmon energy used in transport [eV]
#   PLASMON_Z        : prefactor in plasmon cross section
#   R_VDW_RECOIL_A   : recoil/target van der Waals radius [Angstrom]
#   EL_*             : elastic angular-scattering fit parameters
#   IMFP_TABLE       : total IMFP table as (E - E_F [eV], lambda_total [Angstrom])

MATERIAL_DB = {
    "Fe": {
        "Z": 26,
        "M_AMU": 55.845,
        "rho_g_cm3": 8,
        "N_ATOMS_CM3": 8.49e22,
        "WF_EV": 4.9,
        "EF_EV": 11.2,
        "N_FREE_E_CM3": 1.7e23,
        "E_PLASMON_EV": 23.0,
        "R_VDW_RECOIL_A": 1.26,
        "PLASMON_Z": 1.0,
        "EL_A1": -2.0537,
        "EL_B1": -0.250559,
        "EL_C1": -0.468794,
        "EL_D1": 0.214185,
        "EL_EPARAM": 2.7813,
        "EL_A2": 1.01676,
        "EL_B2": -0.00545282,
        "EL_C2": -0.0117494,
        "EL_D2": -0.0556975,
        "IMFP_TABLE": [
            (2.3642991285239687, 350.39222063109065),
            (3.0509076771010752, 150.7362899294123),
            (3.753137397544222, 85.24974121288697),
            (4.616999862227677, 55.2807921196648),
            (6.150739524654292, 38.38472343622814),
            (9.308037654194278, 27.2673896573547),
            (14.312297088823843, 21.708692319540635),
            (21.316687727810397, 15.776832036995195),
            (31.24709793500998, 11.207402013097797),
            (50.3990262178797, 7.43510538726014),
            (90.88192316928568, 6.195540608875715),
            (153.7627760065477, 6.634102514187433),
            (225.39339047347934, 7.606556908840938),
            (346.57113412729876, 9.554281212853747),
            (550.1541952580782, 12.560585988318856),
            (845.9323629453039, 16.893621992017888),
            (1182.127607127214, 21.708692319540635),
            (1788.9374497323006, 29.870846131809213),
            (2664.4374934270395, 41.10185153009276),
            (3905.669603172397, 56.555552251424146),
            (5371.601744882804, 76.06556908840938),
            (7042.889346028744, 93.38928054889384),
            (9088.192316928573, 117.30240887216134),
        ],
    },
    "C": {
        "Z": 6,
        "M_AMU": 12.011,
        "rho_g_cm3": 1.9,
        "N_ATOMS_CM3": 9.03e22,
        "WF_EV": 5.3,
        "EF_EV": 5.0,
        "N_FREE_E_CM3": 9.0e22,
        "E_PLASMON_EV": 25.0,
        "R_VDW_RECOIL_A": 1.70,
        "PLASMON_Z": 1.0,
        "EL_A1": -2.0537,
        "EL_B1": -0.250559,
        "EL_C1": -0.468794,
        "EL_D1": 0.214185,
        "EL_EPARAM": 2.7813,
        "EL_A2": 1.01676,
        "EL_B2": -0.00545282,
        "EL_C2": -0.0117494,
        "EL_D2": -0.0556975,
        "IMFP_TABLE": [
            (2.3642991285239687, 350.39222063109065),
            (3.0509076771010752, 150.7362899294123),
            (3.753137397544222, 85.24974121288697),
            (4.616999862227677, 55.2807921196648),
            (6.150739524654292, 38.38472343622814),
            (9.308037654194278, 27.2673896573547),
            (14.312297088823843, 21.708692319540635),
            (21.316687727810397, 15.776832036995195),
            (31.24709793500998, 11.207402013097797),
            (50.3990262178797, 7.43510538726014),
            (90.88192316928568, 6.195540608875715),
            (153.7627760065477, 6.634102514187433),
            (225.39339047347934, 7.606556908840938),
            (346.57113412729876, 9.554281212853747),
            (550.1541952580782, 12.560585988318856),
            (845.9323629453039, 16.893621992017888),
            (1182.127607127214, 21.708692319540635),
            (1788.9374497323006, 29.870846131809213),
            (2664.4374934270395, 41.10185153009276),
            (3905.669603172397, 56.555552251424146),
            (5371.601744882804, 76.06556908840938),
            (7042.889346028744, 93.38928054889384),
            (9088.192316928573, 117.30240887216134),
        ],
    },
    "Cu": {
        "Z": 29,
        "M_AMU": 63.546,
        "rho_g_cm3": 8.92,
        "N_ATOMS_CM3": 8.453e22,
        "WF_EV": 4.65,
        "EF_EV": 7.0,
        "N_FREE_E_CM3": 8.453e22,
        "E_PLASMON_EV": 10.3,
        "R_VDW_RECOIL_A": 1.28,
        "PLASMON_Z": 1.0,
        "EL_A1": -2.11246,
        "EL_B1": -1.1456,
        "EL_C1": 0.22332,
        "EL_D1": -0.620971,
        "EL_EPARAM": 2.7813,
        "EL_A2": 0.712004,
        "EL_B2": 0.00196709,
        "EL_C2": -0.0218025,
        "EL_D2": -0.059572,
        "IMFP_TABLE": [
            (2.184490601268505, 1596.2675393691054),
            (3.0972390716062583, 961.3667018459481),
            (4.041086949167564, 657.2252759839015),
            (4.61593758478467, 298.4371443578453),
            (5.729579419317212, 115.67808104705398),
            (7.475602651368503, 52.48002890579711),
            (9.753706321398274, 31.624577111225737),
            (12.939376725996592, 21.61725048985594),
            (17.45328804813335, 13.440977039952816),
            (27.341548331008074, 8.3486478297379),
            (45.02249959989415, 6.069406621141657),
            (75.38003203664381, 5.005199512580424),
            (137.14630632654044, 5.309312968557096),
            (249.52376419619677, 6.5939919113068415),
            (424.77489848104165, 8.726770765259785),
            (723.1123454746664, 12.301440953293413),
            (1251.6212390719909, 19.66995976815508),
            (2239.65180956498, 29.522612728230754),
            (4428.018088232859, 50.23471085199194),
            (6072.86325148245, 64.51390505060826),
            (8191.386173346258, 82.86138881443888),
            (10000.0, 90.9608805809188),
        ],
    },

    "W": {
        "Z": 74,
        "M_AMU": 183.84,
        "rho_g_cm3": 19.25,
        "N_ATOMS_CM3": 6.31e22,
        "WF_EV": 4.55,
        "EF_EV": 9.2,
        "N_FREE_E_CM3": 6.31e22,
        "E_PLASMON_EV": 23.0,
        "R_VDW_RECOIL_A": 1.41,
        "PLASMON_Z": 1.0,
        "EL_A1": -2.0205,
        "EL_B1": -1.2589,
        "EL_C1": 0.271737,
        "EL_D1": -0.695477,
        "EL_EPARAM": 2.7813,
        "EL_A2": 0.71392,
        "EL_B2": 0.00197916,
        "EL_C2": -0.0172852,
        "EL_D2": -0.0570799,
        "IMFP_TABLE": [
            (2.1027947992461913, 135.2926275115967),
            (2.6151557574830853, 96.50637093820455),
            (3.3083320407755727, 72.61124127563346),
            (4.184969873591899, 53.66976945540476),
            (5.294587773297503, 41.105469584146995),
            (6.927354487752687, 30.3826382414102),
            (9.373420811969446, 21.672416377274388),
            (12.8972837086156, 14.919187557455711),
            (17.747070629232482, 10.454542183327751),
            (27.479502611623282, 7.196856730011521),
            (41.14564739839084, 5.225727004490331),
            (60.60139753980748, 4.22165389436085),
            (90.8107162291209, 3.7944652436364033),
            (120.97043031968511, 3.7944652436364033),
            (158.49241601482603, 4.074164967019032),
            (207.69335563132412, 4.61416014989725),
            (311.5513492302728, 5.5120448330370255),
            (451.8399791389024, 6.584651866079408),
            (612.6613753375318, 8.296958520834906),
            (967.2976405090958, 11.631535905098549),
            (1334.0698024874978, 15.186831746587275),
            (2141.982420695154, 20.915262540324616),
            (3382.079522447773, 29.8471916972271),
            (5251.144943547648, 43.35764019746312),
            (7365.435634483453, 56.610338650058324),
            (9493.53547157635, 70.07447384829753),
        ],
    },

    "Ag": {
        "Z": 47,
        "M_AMU": 107.868,
        "rho_g_cm3": 10.49,
        "N_ATOMS_CM3": 5.86e22,
        "WF_EV": 4.3,
        "EF_EV": 5.5,
        "N_FREE_E_CM3": 5.86e22,
        "E_PLASMON_EV": 24.3,
        "R_VDW_RECOIL_A": 1.44,
        "PLASMON_Z": 1.0,
        "EL_A1": -4.59599,
        "EL_B1": 1.2821,
        "EL_C1": -0.647178,
        "EL_D1": 1.75712,
        "EL_EPARAM": 2.7813,
        "EL_A2": 0.747686,
        "EL_B2": -0.000290016,
        "EL_C2": -0.0298252,
        "EL_D2": -0.0522691,
        "IMFP_TABLE": [
            (2.0683586989546567, 87.17377359396751),
            (2.7424943643820017, 57.19228895722457),
            (3.5182684599566505, 37.51595136344875),
            (4.3661877284190815, 25.78867885191604),
            (5.886589686521746, 16.143939040715097),
            (8.337905384512768, 10.595157902003836),
            (11.805035420671667, 7.820325560508898),
            (16.986334093563038, 6.34153488740616),
            (27.43302818282265, 5.267734109089452),
            (43.56821735406522, 4.694922387802197),
            (75.13362170291353, 4.387565819240669),
            (152.756348543173, 4.615344017345266),
            (250.49155437291168, 5.454168315904588),
            (468.42594713573595, 7.783532434850795),
            (904.9113100305713, 12.791499531630684),
            (1691.3536834882723, 21.01807961708611),
            (3213.62062082258, 35.3594152650235),
            (5531.182108337398, 56.72700927037573),
            (7438.4444642455555, 71.85999020948061),
            (9061.695665561572, 86.80748844396993),
        ],
    },

    "Au": {
        "Z": 79,
        "M_AMU": 196.97,
        "rho_g_cm3": 19.3,
        "N_ATOMS_CM3": 5.90e22,
        "WF_EV": 5.1,
        "EF_EV": 5.5,
        "N_FREE_E_CM3": 5.90e22,
        "E_PLASMON_EV": 9,
        "R_VDW_RECOIL_A": 1.35,
        "PLASMON_Z": 1.0,
        "EL_A1": -2.55333,
        "EL_B1": -0.701946,
        "EL_C1": 0.0717782,
        "EL_D1": -0.197945,
        "EL_EPARAM": 2.7813,
        "EL_A2": 0.711771,
        "EL_B2": 0.00193186,
        "EL_C2": -0.0260514,
        "EL_D2": -0.0609567,
        "IMFP_TABLE": [
            (1, 710.27),
            (1.1659,590.78),
            (1.3761528271160848, 26.63209012363029),
            (1.5655490055903127, 398.1071705534969),
            (1.75927338812345, 331.1311214825911),
            (2.038606165443762, 261.30207419916957),
            (2.362290662634462, 193.06977288832496),
            (2.805433637951714, 137.13327791846373),
            (3.3522263332273434, 100),
            (3.767037989839089, 77.88047137249815),
            (4.285485203974396, 63.09573444801933),
            (5.058246620031142, 46.6199097631957),
            (6.3875355956866775, 31.004774099477906),
            (7.679506871546844, 24.466476439896336),
            (9.346879992136534, 18.805535912662634),
            (11.446340650956772, 14.45439770745928),
            (14.632998677061341, 11.25715306862486),
            (18.592309200624992, 8.767123872968686),
            (22.629067957319762, 7.292176014304688),
            (28.400980479142152, 6.393141042090027),
            (35.21005201684521, 5.6791810532527425),
            (45.01252062061341, 5.1794746792312125),
            (58.255017000379574, 4.786300923226385),
            (76.32497428783039, 4.481553356637859),
            (89.53647655495946, 4.196209308723006),
            (97.57382571758481, 4.141358785742328),
        ],
    },

    "Mo": {
        "Z": 42,
        "M_AMU": 95.95,
        "rho_g_cm3": 10.223,
        "N_ATOMS_CM3": 6.4e22,
        "WF_EV": 4.6,
        "EF_EV": 5.8,
        "N_FREE_E_CM3": 6.4e22,
        "E_PLASMON_EV": 23,
        "R_VDW_RECOIL_A": 1.9,
        "PLASMON_Z": 1,
        "EL_A1": -4.74055,
        "EL_B1": 1.39016,
        "EL_C1": -0.595739,
        "EL_D1": 1.92633,
        "EL_EPARAM": 2.7813,
        "EL_A2": 0.703552,
        "EL_B2": 0.00204226,
        "EL_C2": -0.0382748,
        "EL_D2": -0.0578807,
        "IMFP_TABLE": [
            (1.5566838780652106, 313.0957939326444),
            (1.7304647089814678, 249.85872787940457),
            (1.9475378916890742, 202.05774613772462),
            (2.1381634608368936, 165.58468755112588),
            (2.3770275226634445, 128.67971384453958),
            (2.7769232769622, 97.3806395541073),
            (3.224536925530031, 69.88442616798005),
            (3.838437769709694, 48.83833020827855),
            (4.456998459352438, 35.516672990439986),
            (5.371820240879731, 24.4933952832337),
            (6.315180896337372, 17.81231886901687),
            (7.60950358735962, 13.479785986329814),
            (9.513655753999318, 11.194155989542402),
            (12.492748303230925, 10.90094069530079),
            (14.675112891529862, 10.615405766497862),
            (19.271831768563565, 10.06657756892687),
            (25.942822790129686, 9.546124395078452),
            (33.233424762141944, 9.296076988558045),
            (41.03834714466626, 7.7198359088375605),
            (52.57868320403828, 7.128956038555544),
            (65.71921320123975, 6.496510059587433),
            (82.13797994360226, 6.079413330908829),
            (100.75559894852363, 5.9992641250073415),
        ],
    },

    "Ni": {
        "Z": 28,
        "M_AMU": 58.6934,
        "rho_g_cm3": 8.908,
        "N_ATOMS_CM3": 9.13e22,
        "WF_EV": 5.15,
        "EF_EV": 11.8,
        "N_FREE_E_CM3": 1.826e23,
        "E_PLASMON_EV": 28.7,
        "R_VDW_RECOIL_A": 1.63,
        "PLASMON_Z": 1.0,
        "EL_A1": -7.31648,
        "EL_B1": 4.55352,
        "EL_C1": -1.8224,
        "EL_D1": 4.6264,
        "EL_EPARAM": 2.7813,
        "EL_A2": 0.867156,
        "EL_B2": -0.00269452,
        "EL_C2": -0.0802867,
        "EL_D2": -0.179627,
        "IMFP_TABLE": [
            (1.2812276164500882, 100.44342680922374),
            (1.4490584577963286, 85.97355531235301),
            (3.451175606738882, 28.94136516473351),
            (4.202566744878935, 22.328379278999325),
            (5.277670916825205, 16.352804058730822),
            (6.668587308257477, 11.977821362403306),
            (8.740114651589188, 9.500595089150586),
            (11.315473261665758, 7.533948613833436),
            (15.384316579667205, 6.303111884011481),
            (22.10801006935314, 4.878187568828567),
            (35.91431655534645, 3.885091883992953),
            (52.54147548456605, 3.66409245825106),
            (66.74327932615208, 3.6326580153724675),
            (77.80432335016124, 3.6432474796863765),
            (90.14384351605031, 3.6534424059156527),
            (98.83113540630524, 3.659828716894118),

        ],
    },

    "Al": {
        "Z": 13,
        "M_AMU": 26.9815385,
        "rho_g_cm3": 2.70,
        "N_ATOMS_CM3": 6.026e22,
        "WF_EV": 4.26,
        "EF_EV": 11.7,
        "N_FREE_E_CM3": 1.808e23,   # ~3 free electrons/atom
        "E_PLASMON_EV": 15.0,
        "R_VDW_RECOIL_A": 1.84,
        "PLASMON_Z": 1.0,
        # TEMPORARY placeholders copied from Cu so the code runs.
        # Replace with Al-specific elastic angular-fit values when available.
        "EL_A2": 0.7976,
        "EL_B2": -0.000759557,
        "EL_C2": -0.00127674,
        "EL_D2": -0.0109756,
        "EL_EPARAM": 2.7813,
        "EL_A1": -2.88866,
        "EL_B1": -0.265004,
        "EL_C1": -0.2557,
        "EL_D1": 0.237916,
        "IMFP_TABLE": [
            (2.632024060704876, 634.3450881519387),
            (3.1099515499401984, 447.8811562345999),
            (3.8632829886662816, 276.60527949179124),
            (5.216645251859959, 161.92068244593722),
            (8.463231720621133, 89.84385372349035),
            (13.059965479060534, 51.20381568180055),
            (19.491940296028524, 29.18208237644092),
            (26.763088602948635, 15.764290110818695),
            (29.581111794364343, 8.0719180518879),
            (30.584912782328093, 4.85340475878608),
            (33.805355490070404, 3.2480888972387323),
            (46.41588833612777, 3.078733469549195),
            (76.56988080124196, 3.6152599901104883),
            (116.20301363862609, 4.360485872092677),
            (185.40265201140588, 6.343450881519387),
            (272.13387683753086, 8.0719180518879),
            (419.9411234979421, 10.836367396184611),
            (670.0187503509591, 15.764290110818695),
            (1105.2951411260221, 24.1947383705256),
            (2861.0255691043762, 54.02044277534291),
            (4879.842410125143, 89.84385372349035),
            (8897.65090305472, 137.8906706079852),
        ],
    },
}

# ============================================================
# PROJECTILE DATABASE
# ============================================================
# POTENTIAL_EMISSION_N values are retained as reference metadata, but the active
# value is forced to ION_MAX below so that the potential-emission Monte Carlo
# uses the same number of ions as the rest of the simulation.

PROJECTILE_DB = {
    "H": {
        "Z_PROJECTILE": 1,
        "M_PROJECTILE_AMU": 1.00784,
        "R_VDW_PROJECTILE_A": 1.20,
        "U_ION_EV": 13.6,
        "POTENTIAL_EMISSION_N": 15000,
    },
    "Ar": {
        "Z_PROJECTILE": 18,
        "M_PROJECTILE_AMU": 39.948,
        "R_VDW_PROJECTILE_A": 1.88,
        "U_ION_EV": 14.7,
        "POTENTIAL_EMISSION_N": 15000,
    },
    "Kr": {
        "Z_PROJECTILE": 36,
        "M_PROJECTILE_AMU": 83.798,
        "R_VDW_PROJECTILE_A": 2.02,
        "U_ION_EV": 13.3,
        "POTENTIAL_EMISSION_N": 15000,
    },
    "Xe": {
        "Z_PROJECTILE": 54,
        "M_PROJECTILE_AMU": 131.293,
        "R_VDW_PROJECTILE_A": 2.16,
        "U_ION_EV": 11.5,
        "POTENTIAL_EMISSION_N": 15000,
    },
    "In": {
        "Z_PROJECTILE": 49,
        "M_PROJECTILE_AMU": 114.82,
        "R_VDW_PROJECTILE_A": 1.93,
        "U_ION_EV": 5.78,
        "POTENTIAL_EMISSION_N": 15000,
    },
}


# ============================================================
# DATABASE LOADING
# ============================================================
def _require_database_entry(
    selected_key: str,
    database: Dict[str, Dict[str, Any]],
    database_name: str,
) -> Dict[str, Any]:
    """Return a database entry or raise a clear error listing valid options."""
    if selected_key not in database:
        valid_keys = ", ".join(sorted(database.keys()))
        raise ValueError(
            f"Unknown {database_name}={selected_key!r}. "
            f"Valid options are: {valid_keys}"
        )
    return database[selected_key]


# --- Load selected target material ---
_TARGET = _require_database_entry(
    TARGET_MATERIAL,
    MATERIAL_DB,
    "TARGET_MATERIAL",
)

# --- Material-loaded target parameters ---
WF_EV = float(_TARGET["WF_EV"])
EF_EV = float(_TARGET["EF_EV"])
N_FREE_E_CM3 = float(_TARGET["N_FREE_E_CM3"])
E_plasmon_eV = float(_TARGET["E_PLASMON_EV"])
PLASMON_Z_FACTOR = float(_TARGET["PLASMON_Z"])

# Geometry
R_VDW_RECOIL_A = float(_TARGET["R_VDW_RECOIL_A"])

# Elastic scattering fit parameters
EL_A1 = float(_TARGET["EL_A1"])
EL_B1 = float(_TARGET["EL_B1"])
EL_C1 = float(_TARGET["EL_C1"])
EL_D1 = float(_TARGET["EL_D1"])
EL_EPARAM = float(_TARGET["EL_EPARAM"])
EL_A2 = float(_TARGET["EL_A2"])
EL_B2 = float(_TARGET["EL_B2"])
EL_C2 = float(_TARGET["EL_C2"])
EL_D2 = float(_TARGET["EL_D2"])

Z_TARGET = int(_TARGET["Z"])
M_TARGET_AMU = float(_TARGET["M_AMU"])

# Recoil species are treated as host-species atoms in recoil cascades.
Z_RECOIL = Z_TARGET
M_RECOIL_AMU = M_TARGET_AMU

# --- Transport material parameters used by the ray tracer ---
TRANSPORT_Z = float(_TARGET["Z"])
TRANSPORT_RHO_G_CM3 = float(_TARGET["rho_g_cm3"])
TRANSPORT_AW_G_MOL = float(_TARGET["M_AMU"])
TRANSPORT_N_ATOMS_CM3 = float(_TARGET["N_ATOMS_CM3"])
TRANSPORT_EF_IMFP_EV = float(_TARGET["EF_EV"])
TRANSPORT_IMFP_TABLE = list(_TARGET["IMFP_TABLE"])
TRANSPORT_E_PLASMON_EV = float(_TARGET["E_PLASMON_EV"])
TRANSPORT_PLASMON_Z = float(_TARGET["PLASMON_Z"])

# --- Load selected projectile, if available ---
if PROJECTILE in PROJECTILE_DB:
    _PROJECTILE = PROJECTILE_DB[PROJECTILE]

    Z_PROJECTILE = int(_PROJECTILE["Z_PROJECTILE"])
    M_PROJECTILE_AMU = float(_PROJECTILE["M_PROJECTILE_AMU"])
    R_VDW_PROJECTILE_A = float(_PROJECTILE["R_VDW_PROJECTILE_A"])
    U_ION_EV = float(_PROJECTILE["U_ION_EV"])

    # Force potential-emission statistics to match the number of incident ions.
    POTENTIAL_EMISSION_N = int(ION_MAX)
else:
    _PROJECTILE = None
    warnings.warn(
        f"PROJECTILE={PROJECTILE!r} was not found in PROJECTILE_DB. "
        "Using the manual projectile parameters defined above.",
        RuntimeWarning,
    )


# ============================================================
# TRANSPORT / RAY-TRACING OPTIONS
# ============================================================
# --- Plasmon loss broadening ---
USE_BROADENED_PLASMON_LOSS = True
PLASMON_SIGMA_EV = 0.6       # Standard deviation of plasmon loss [eV]

# --- Ray-tracer controls ---
RAYTRACE_MAX_TREE_HEIGHT = 100
RAYTRACE_SEED_BASE = 13579
RAYTRACE_EPS_KEV = 1.0e-12

# Surface transmission criterion:
#   True  : old behavior; electron emits if E > phi and z < 0.
#   False : angle-dependent transmission/reflection using normal energy.
USE_OLD_SURFACE_CRITERION = False

# If True, electrons reflected at the surface in the new surface mode are
# immediately terminated/thermalized.
THERMALIZE_ON_SURFACE_REFLECTION = False

# If True, each plasmon excitation spawns a plasmon-decay secondary electron:
#   E_decay = E_plasmon - |E_occupied|
# where E_occupied is sampled from the occupied DOS relative to E_F.
ENABLE_PLASMON_DECAY_SECONDARY = True

# Optional cap on collected electrons per stream. Use None for no cap.
MAX_ELECTRONS_PER_STREAM: Optional[int] = None


# ============================================================
# RANDOM SEEDS
# ============================================================
# Fixed seeds improve reproducibility. Change these values to generate
# independent Monte Carlo realizations.

SEED_BCA_STREAM_PRIMARY = 123
SEED_BCA_STREAM_RECOIL = 456
SEED_FIRSOV_PRIMARY = 9101
SEED_FIRSOV_RECOIL = 9102


# ============================================================
# PHYSICAL CONSTANTS
# ============================================================
AMU_KG = 1.66053906660e-27       # Atomic mass unit [kg]
EV_TO_J = 1.602176634e-19        # Electronvolt [J]
KB_EV = 8.617333262e-5           # Boltzmann constant [eV/K]
M_E = 9.10938356e-31             # Electron mass [kg]
NA = 6.02214076e23               # Avogadro constant [mol^-1]
R_BOHR_CM = 5.29e-9              # Bohr radius [cm]

# Screened-potential constants used in Firsov threshold calculations.
A0_A = 0.529177210903            # Bohr radius [Angstrom]
E2_EVA = 14.3996454784255        # e^2 / (4 pi eps0) [eV Angstrom]

PotentialModel = Literal["TFM", "ZBL"]


# ============================================================
# GLOBAL STORAGE
# ============================================================
# Energy losses collected during electron transport. This is used later to
# generate the inelastic energy-loss spectrum.

ENERGY_LOSSES_eV: List[float] = []

# ============================================================
# PARSING: SRIM/TRIM OUTPUT FILES
# ============================================================
# This block parses three SRIM/TRIM output files:
#
#   COLLISON.txt  : collision cascade history
#   BACKSCAT.txt  : backscattered / transmitted / sputtered particles
#   EXYZ.txt      : projectile trajectory output
#
# SRIM output files can contain extended ASCII characters. For this reason,
# files are read using latin-1 with replacement of malformed characters.

_FLOAT = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?"
_FLOAT_RE = re.compile(rf"^{_FLOAT}$")

ION_LINE_RE = re.compile(
    r"^³\s*(\d{5})\s*³\s*"
    r"(" + _FLOAT + r")\s*³\s*"
    r"(" + _FLOAT + r")\s*³\s*"
    r"(" + _FLOAT + r")\s*³\s*"
    r"(" + _FLOAT + r")\s*³\s*"
    r"(" + _FLOAT + r")\s*³\s*"
    r"([A-Za-z]{1,2})\s*³\s*"
    r"(" + _FLOAT + r")\s*³"
)

RECOIL_LINE_RE = re.compile(
    r"^Û\s*(\d{05})\s+"
    r"(\d{1,3})\s+"
    r"(" + _FLOAT + r")\s+"
    r"(" + _FLOAT + r")\s+"
    r"(" + _FLOAT + r")\s+"
    r"(" + _FLOAT + r")\s+"
    r"(\d+)\s+"
    r"(\d+)\s+Û"
)

RECOIL_HEADER_RE = re.compile(
    r"^\s*Recoil Atom Energy\(eV\).+Ion Numb\s+(\d{5})="
)

SUMMARY_LINE_RE = re.compile(r"^\s*³\s*Summary of Above Cascade")
COLLISION_HISTORY_START_RE = re.compile(r"COLLISION HISTORY", re.IGNORECASE)

BACKSCAT_LINE_RE = re.compile(
    r"^\s*([BST])\s+"
    r"(\d+)\s+"
    r"(\d+)\s+"
    r"(" + _FLOAT + r")\s+"
    r"([+-])\s+"
    r"(" + _FLOAT + r")\s+"
    r"(" + _FLOAT + r")\s+"
    r"(" + _FLOAT + r")\s+"
    r"(" + _FLOAT + r")\s+"
    r"(" + _FLOAT + r")\s+"
    r"(" + _FLOAT + r")\s*$"
)

XYZ_HEADER_RE = re.compile(r"^\s*Ion\s+Energy\s+Depth\s*\(X\)", re.IGNORECASE)
XYZ_DASH_RE = re.compile(r"^\s*-{3,}\s*$")
XYZ_DATA_LINE_RE = re.compile(r"^\s*\d{7}\s+")


def _read_srim_text(path: str | Path) -> str:
    """Read a SRIM/TRIM text file using a robust legacy-compatible encoding."""
    p = Path(path)

    if not p.exists():
        raise FileNotFoundError(f"SRIM/TRIM file not found: {p}")

    return p.read_text(encoding="latin-1", errors="replace")


def _find_first_line_index(lines: List[str], pattern: re.Pattern[str]) -> Optional[int]:
    """Return the index of the first line matching a regex pattern."""
    for index, line in enumerate(lines):
        if pattern.search(line):
            return index
    return None


def _fix_xyz_tokens(tokens: List[str]) -> List[str]:
    """
    Fix occasional SRIM/EXYZ tokenization issues.

    Some SRIM outputs split a sign from the following numeric token, for example:

        ['1.23-', '4.56']

    should be interpreted as:

        ['1.23', '-4.56']

    This helper repairs that case without modifying normal tokens.
    """
    fixed_tokens: List[str] = []
    i = 0

    while i < len(tokens):
        token = tokens[i]

        if (token.endswith("-") or token.endswith("+")) and len(token) >= 2:
            sign = token[-1]
            token_without_sign = token[:-1]

            if i + 1 < len(tokens):
                next_token = tokens[i + 1]

                token_is_float = _FLOAT_RE.fullmatch(token_without_sign) is not None
                next_is_float = _FLOAT_RE.fullmatch(next_token) is not None
                next_has_no_sign = next_token and next_token[0] not in "+-"

                if token_is_float and next_is_float and next_has_no_sign:
                    fixed_tokens.append(token_without_sign)
                    fixed_tokens.append(sign + next_token)
                    i += 2
                    continue

        fixed_tokens.append(token)
        i += 1

    return fixed_tokens


@dataclass
class XYZParseResult:
    """Parsed projectile trajectory points from EXYZ.txt."""

    points_by_ion: Dict[int, List[Dict[str, float]]]


@dataclass
class CollisionParseResult:
    """Parsed collision-cascade information from COLLISON.txt."""

    projectile: List[Dict[str, Any]]
    recoils: List[Dict[str, Any]]
    cascades_by_ion: Dict[int, List[Dict[str, Any]]]


def parse_xyz_txt(path: str | Path, ion_max: int) -> XYZParseResult:
    """
    Parse SRIM EXYZ.txt projectile trajectories.

    Parameters
    ----------
    path:
        Path to EXYZ.txt.
    ion_max:
        Maximum ion number to parse.

    Returns
    -------
    XYZParseResult
        Dictionary of trajectory points grouped by ion number.
    """
    text = _read_srim_text(path)
    lines = text.splitlines()

    header_index = _find_first_line_index(lines, XYZ_HEADER_RE)
    if header_index is None:
        raise RuntimeError(f"Could not find EXYZ header in: {Path(path)}")

    # Skip non-data lines following the header.
    data_start = header_index + 1
    while data_start < len(lines):
        line = lines[data_start].strip()

        if not line:
            data_start += 1
            continue

        if XYZ_DASH_RE.match(line) or line.lower().startswith("number"):
            data_start += 1
            continue

        if XYZ_DATA_LINE_RE.match(lines[data_start]):
            break

        data_start += 1

    points_by_ion: Dict[int, List[Dict[str, float]]] = {}

    for line in lines[data_start:]:
        if not line.strip():
            continue

        if not XYZ_DATA_LINE_RE.match(line):
            continue

        tokens = _fix_xyz_tokens(line.split())
        if len(tokens) < 7:
            continue

        try:
            ion = int(tokens[0])
            if ion > ion_max:
                continue

            point = {
                "ion": float(ion),
                "E_keV": float(tokens[1]),
                "x_A": float(tokens[2]),
                "y_A": float(tokens[3]),
                "z_A": float(tokens[4]),
                "Se_eV_per_A": float(tokens[5]),
                "dE_last_recoil_eV": float(tokens[6]),
            }

        except ValueError:
            continue

        points_by_ion.setdefault(ion, []).append(point)

    return XYZParseResult(points_by_ion=points_by_ion)


def parse_backscat_txt(path: str | Path, ion_max: int) -> Dict[int, Dict[str, Any]]:
    """
    Parse SRIM BACKSCAT.txt exit records.

    The returned dictionary is keyed by ion number.
    """
    text = _read_srim_text(path)

    exits: Dict[int, Dict[str, Any]] = {}

    for line in text.splitlines():
        match = BACKSCAT_LINE_RE.match(line)
        if not match:
            continue

        ion = int(match.group(2))
        if ion > ion_max:
            continue

        # BACKSCAT stores the x-coordinate sign separately from its magnitude.
        x_A = float(match.group(5) + match.group(6))

        exits[ion] = {
            "ion": ion,
            "exit_type": match.group(1),
            "Z_leaving": int(match.group(3)),
            "E_exit_eV": float(match.group(4)),
            "x_A": x_A,
            "y_A": float(match.group(7)),
            "z_A": float(match.group(8)),
            "cosx": float(match.group(9)),
            "cosy": float(match.group(10)),
            "cosz": float(match.group(11)),
        }

    return exits


def parse_collision_txt_cascades(
    path: str | Path,
    ion_max: int,
    backscat_path: str | Path | None = None,
) -> CollisionParseResult:
    """
    Parse SRIM COLLISON.txt cascade history.

    Parameters
    ----------
    path:
        Path to COLLISON.txt.
    ion_max:
        Maximum ion number to parse.
    backscat_path:
        Optional path to BACKSCAT.txt. If provided, exit records are attached
        to the final cascade of each corresponding ion.

    Returns
    -------
    CollisionParseResult
        Projectile collisions, recoil collisions, and cascades grouped by ion.
    """
    text = _read_srim_text(path)
    lines = text.splitlines()

    start_index = _find_first_line_index(lines, COLLISION_HISTORY_START_RE)
    if start_index is None:
        raise RuntimeError(f"Could not find COLLISION HISTORY section in: {Path(path)}")

    projectile: List[Dict[str, Any]] = []
    recoils: List[Dict[str, Any]] = []
    cascades_by_ion: Dict[int, List[Dict[str, Any]]] = {}

    current_ion: Optional[int] = None
    current_cascade = 0
    in_recoil_block = False
    stop_parsing = False

    for line in lines[start_index:]:
        if stop_parsing:
            break

        ion_match = ION_LINE_RE.match(line)
        if ion_match:
            ion = int(ion_match.group(1))

            # SRIM output is normally ordered by ion number. Once ion_max is
            # exceeded, parsing can stop safely.
            if ion > ion_max:
                stop_parsing = True
                continue

            current_ion = ion
            current_cascade += 1
            in_recoil_block = False

            projectile_record = {
                "ion": ion,
                "cascade": current_cascade,
                "E_ion_keV": float(ion_match.group(2)),
                "depth_A": float(ion_match.group(3)),
                "y_A": float(ion_match.group(4)),
                "z_A": float(ion_match.group(5)),
                "Se_eV_per_A": float(ion_match.group(6)),
                "atom_hit": ion_match.group(7).strip(),
                "recoil_E_eV_from_header": float(ion_match.group(8)),
            }

            projectile.append(projectile_record)

            cascades_by_ion.setdefault(ion, []).append(
                {
                    "ion": ion,
                    "cascade": current_cascade,
                    "projectile": projectile_record,
                    "recoils": [],
                }
            )
            continue

        recoil_header_match = RECOIL_HEADER_RE.match(line)
        if recoil_header_match:
            ion_from_header = int(recoil_header_match.group(1))
            if current_ion is None:
                current_ion = ion_from_header
            in_recoil_block = True
            continue

        if in_recoil_block and current_ion is not None:
            recoil_match = RECOIL_LINE_RE.match(line)
            if recoil_match:
                ion = current_ion

                if ion > ion_max:
                    stop_parsing = True
                    continue

                # If a malformed file enters a recoil block before a projectile
                # record has been stored, skip safely rather than raising an
                # indexing error.
                if ion not in cascades_by_ion or not cascades_by_ion[ion]:
                    continue

                vacancy_flag = int(recoil_match.group(7))
                replacement_flag = int(recoil_match.group(8))

                # SRIM replacement records are not treated as independent recoil
                # trajectories in this model.
                if replacement_flag == 1:
                    continue

                recoil_record = {
                    "ion": ion,
                    "cascade": current_cascade,
                    "recoil_id": int(recoil_match.group(1)),
                    "Z_target": int(recoil_match.group(2)),
                    "E_recoil_eV": float(recoil_match.group(3)),
                    "x_A": float(recoil_match.group(4)),
                    "y_A": float(recoil_match.group(5)),
                    "z_A": float(recoil_match.group(6)),
                    "vac": vacancy_flag,
                    "repl": replacement_flag,
                    "is_prime": "Prime Recoil" in line,
                }

                recoils.append(recoil_record)
                cascades_by_ion[ion][-1]["recoils"].append(recoil_record)
                continue

        if SUMMARY_LINE_RE.match(line):
            in_recoil_block = False
            continue

    if backscat_path is not None:
        exits = parse_backscat_txt(backscat_path, ion_max=ion_max)

        for ion, exit_record in exits.items():
            if ion not in cascades_by_ion or not cascades_by_ion[ion]:
                continue

            cascades_by_ion[ion][-1]["exit"] = exit_record

    return CollisionParseResult(
        projectile=projectile,
        recoils=recoils,
        cascades_by_ion=cascades_by_ion,
    )


# ============================================================
# DISTANCE-SEGMENT CONSTRUCTION
# ============================================================
# Distance segments are built from consecutive collision/trajectory points.
# These segments are later used to sample electron excitations along primary
# and recoil tracks.


def _distance_A(a: Dict[str, Any], b: Dict[str, Any]) -> Tuple[float, float, float, float]:
    """Return dx, dy, dz, and Euclidean distance between two Angstrom points."""
    dx_A = float(b["x_A"]) - float(a["x_A"])
    dy_A = float(b["y_A"]) - float(a["y_A"])
    dz_A = float(b["z_A"]) - float(a["z_A"])
    distance_A = math.sqrt(dx_A * dx_A + dy_A * dy_A + dz_A * dz_A)

    return dx_A, dy_A, dz_A, distance_A


def build_projectile_distance_segments(
    res: CollisionParseResult,
    *,
    E0_keV: float,
    ion_max: int,
    include_exit: bool,
) -> List[Dict[str, Any]]:
    """
    Build primary-projectile track segments from COLLISON cascade records.

    The first point is the surface impact point at x = y = z = 0.
    Subsequent points are projectile collision records. If requested and
    available, the final BACKSCAT exit point is appended.
    """
    segments: List[Dict[str, Any]] = []

    for ion in sorted(res.cascades_by_ion.keys()):
        if ion > ion_max:
            break

        cascades = res.cascades_by_ion[ion]
        if not cascades:
            continue

        points: List[Dict[str, Any]] = [
            {
                "ion": ion,
                "track_kind": "PRIMARY",
                "event_kind": "INITIAL",
                "cascade": 0,
                "E_keV": float(E0_keV),
                "x_A": 0.0,
                "y_A": 0.0,
                "z_A": 0.0,
            }
        ]

        for cascade in cascades:
            projectile_record = cascade["projectile"]

            points.append(
                {
                    "ion": ion,
                    "track_kind": "PRIMARY",
                    "event_kind": "PROJECTILE",
                    "cascade": int(projectile_record["cascade"]),
                    "E_keV": float(projectile_record["E_ion_keV"]),
                    "x_A": float(projectile_record["depth_A"]),
                    "y_A": float(projectile_record["y_A"]),
                    "z_A": float(projectile_record["z_A"]),
                }
            )

        if include_exit:
            exit_record = cascades[-1].get("exit")

            if exit_record is not None:
                points.append(
                    {
                        "ion": ion,
                        "track_kind": "PRIMARY",
                        "event_kind": "EXIT",
                        "cascade": int(cascades[-1]["cascade"]),
                        "E_keV": float(exit_record["E_exit_eV"]) / 1000.0,
                        "x_A": float(exit_record["x_A"]),
                        "y_A": float(exit_record["y_A"]),
                        "z_A": float(exit_record["z_A"]),
                        "exit_type": exit_record.get("exit_type"),
                    }
                )

        for segment_index in range(len(points) - 1):
            start = points[segment_index]
            end = points[segment_index + 1]

            dx_A, dy_A, dz_A, distance_A = _distance_A(start, end)

            segments.append(
                {
                    "ion": ion,
                    "track_kind": "PRIMARY",
                    "segment_index": segment_index,
                    "from_event_kind": start["event_kind"],
                    "to_event_kind": end["event_kind"],
                    "from_cascade": start["cascade"],
                    "to_cascade": end["cascade"],
                    "from_E_keV": start["E_keV"],
                    "to_E_keV": end["E_keV"],
                    "from_x_A": start["x_A"],
                    "from_y_A": start["y_A"],
                    "from_z_A": start["z_A"],
                    "to_x_A": end["x_A"],
                    "to_y_A": end["y_A"],
                    "to_z_A": end["z_A"],
                    "dx_A": dx_A,
                    "dy_A": dy_A,
                    "dz_A": dz_A,
                    "distance_A": distance_A,
                }
            )

    return segments


def build_projectile_distance_segments_from_xyz(
    xyz: XYZParseResult,
    *,
    ion_max: int,
    include_exit: bool,
    backscat_path: str | Path | None,
) -> List[Dict[str, Any]]:
    """
    Build primary-projectile track segments from EXYZ trajectory records.

    This is useful when the EXYZ trajectory file provides a better-resolved
    projectile path than the sparse COLLISON cascade history.
    """
    exits: Dict[int, Dict[str, Any]] = {}

    if include_exit and backscat_path is not None:
        exits = parse_backscat_txt(backscat_path, ion_max=ion_max)

    segments: List[Dict[str, Any]] = []

    for ion in sorted(xyz.points_by_ion.keys()):
        if ion > ion_max:
            break

        trajectory_points = xyz.points_by_ion.get(ion, [])

        # Preserve original behavior: require at least two EXYZ points before
        # building EXYZ-based segments.
        if len(trajectory_points) < 2:
            continue

        points: List[Dict[str, Any]] = []

        for point in trajectory_points:
            points.append(
                {
                    "ion": ion,
                    "track_kind": "PRIMARY",
                    "event_kind": "XYZ",
                    "cascade": 0,
                    "E_keV": float(point["E_keV"]),
                    "x_A": float(point["x_A"]),
                    "y_A": float(point["y_A"]),
                    "z_A": float(point["z_A"]),
                }
            )

        if include_exit and ion in exits:
            exit_record = exits[ion]

            points.append(
                {
                    "ion": ion,
                    "track_kind": "PRIMARY",
                    "event_kind": "EXIT",
                    "cascade": 0,
                    "E_keV": float(exit_record["E_exit_eV"]) / 1000.0,
                    "x_A": float(exit_record["x_A"]),
                    "y_A": float(exit_record["y_A"]),
                    "z_A": float(exit_record["z_A"]),
                    "exit_type": exit_record.get("exit_type"),
                }
            )

        for segment_index in range(len(points) - 1):
            start = points[segment_index]
            end = points[segment_index + 1]

            dx_A, dy_A, dz_A, distance_A = _distance_A(start, end)

            segments.append(
                {
                    "ion": ion,
                    "track_kind": "PRIMARY",
                    "segment_index": segment_index,
                    "from_event_kind": start["event_kind"],
                    "to_event_kind": end["event_kind"],
                    "from_cascade": start["cascade"],
                    "to_cascade": end["cascade"],
                    "from_E_keV": start["E_keV"],
                    "to_E_keV": end["E_keV"],
                    "from_x_A": start["x_A"],
                    "from_y_A": start["y_A"],
                    "from_z_A": start["z_A"],
                    "to_x_A": end["x_A"],
                    "to_y_A": end["y_A"],
                    "to_z_A": end["z_A"],
                    "dx_A": dx_A,
                    "dy_A": dy_A,
                    "dz_A": dz_A,
                    "distance_A": distance_A,
                }
            )

    return segments


def build_recoil_distance_segments(
    res: CollisionParseResult,
    *,
    ion_max: int,
) -> List[Dict[str, Any]]:
    """
    Build recoil-track segments from consecutive recoil records.

    Recoils are grouped by incident ion and cascade. Within each cascade, recoil
    records are sorted by recoil id before consecutive segments are constructed.
    """
    segments: List[Dict[str, Any]] = []

    for ion in sorted(res.cascades_by_ion.keys()):
        if ion > ion_max:
            break

        cascades = res.cascades_by_ion[ion]
        if not cascades:
            continue

        for cascade in cascades:
            cascade_id = int(cascade["cascade"])
            recoil_records = cascade["recoils"]

            if not recoil_records:
                continue

            sorted_recoils = sorted(
                recoil_records,
                key=lambda recoil: int(recoil["recoil_id"]),
            )

            points: List[Dict[str, Any]] = []

            for recoil in sorted_recoils:
                points.append(
                    {
                        "ion": ion,
                        "track_kind": "RECOIL",
                        "event_kind": "RECOIL",
                        "cascade": cascade_id,
                        "recoil_seq": int(recoil["recoil_id"]),
                        "E_eV": float(recoil["E_recoil_eV"]),
                        "x_A": float(recoil["x_A"]),
                        "y_A": float(recoil["y_A"]),
                        "z_A": float(recoil["z_A"]),
                        "Z_target": int(recoil["Z_target"]),
                        "is_prime": bool(recoil["is_prime"]),
                    }
                )

            for segment_index in range(len(points) - 1):
                start = points[segment_index]
                end = points[segment_index + 1]

                dx_A, dy_A, dz_A, distance_A = _distance_A(start, end)

                segments.append(
                    {
                        "ion": ion,
                        "track_kind": "RECOIL",
                        "cascade": cascade_id,
                        "segment_index": segment_index,
                        "from_recoil_seq": start["recoil_seq"],
                        "to_recoil_seq": end["recoil_seq"],
                        "from_E_eV": start["E_eV"],
                        "to_E_eV": end["E_eV"],
                        "from_x_A": start["x_A"],
                        "from_y_A": start["y_A"],
                        "from_z_A": start["z_A"],
                        "to_x_A": end["x_A"],
                        "to_y_A": end["y_A"],
                        "to_z_A": end["z_A"],
                        "dx_A": dx_A,
                        "dy_A": dy_A,
                        "dz_A": dz_A,
                        "distance_A": distance_A,
                    }
                )

    return segments


def build_all_distance_segments(
    res: CollisionParseResult,
    *,
    E0_keV: float,
    ion_max: int,
    include_exit: bool,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Build primary and recoil distance segments from parsed collision data.

    Important:
    This function uses the E0_keV argument passed to it, not the global E0_KEV.
    This makes the function easier to test and safer to reuse.
    """
    return {
        "primary": build_projectile_distance_segments(
            res,
            E0_keV=E0_keV,
            ion_max=ion_max,
            include_exit=include_exit,
        ),
        "recoil": build_recoil_distance_segments(
            res,
            ion_max=ion_max,
        ),
    }


# ============================================================
# BASIC GEOMETRY / PHYSICS HELPERS
# ============================================================

def wrap_deg_180(angle_deg: float) -> float:
    """Wrap an angle in degrees to the interval [-180, 180)."""
    return (angle_deg + 180.0) % 360.0 - 180.0


def sample_isotropic_theta_deg(rng: random.Random) -> float:
    """
    Sample a polar angle from an isotropic distribution.

    Returns
    -------
    float
        Polar angle in degrees, measured from 0 to 180 degrees.
    """
    mu = 2.0 * rng.random() - 1.0
    return math.degrees(math.acos(mu))


def unit_vec(dx: float, dy: float, dz: float) -> Tuple[float, float, float]:
    """
    Return the unit vector associated with a 3D displacement.

    If the displacement is zero or invalid, returns (0, 0, 0).
    """
    norm = math.sqrt(dx * dx + dy * dy + dz * dz)

    if norm <= 0.0 or not math.isfinite(norm):
        return (0.0, 0.0, 0.0)

    return (dx / norm, dy / norm, dz / norm)


def dot(
    a: Tuple[float, float, float],
    b: Tuple[float, float, float],
) -> float:
    """Return the dot product of two 3D vectors."""
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def clamp(x: float, lo: float, hi: float) -> float:
    """Clamp x to the closed interval [lo, hi]."""
    return lo if x < lo else hi if x > hi else x


def signed_emission_angle_deg(theta_rad: float, psi_rad: float) -> float:
    """
    Return the signed emitted-electron angle relative to the outward normal.

    Convention
    ----------
    The target surface normal is taken to point outward along -z.

        0 deg   : emission along the outward surface normal
        + angle : emission tilted toward +x
        - angle : emission tilted toward -x

    The returned angle is the signed angle of the trajectory projected onto
    the x-z plane.
    """
    vx = math.sin(theta_rad) * math.cos(psi_rad)
    vz = math.cos(theta_rad)

    theta_emit_deg = math.degrees(math.atan2(vx, -vz))

    return clamp(theta_emit_deg, -90.0, 90.0)


def angle_2d_deg(dx: float, d_perp: float) -> float:
    """Return the 2D polar angle atan2(d_perp, dx) in degrees."""
    return math.degrees(math.atan2(d_perp, dx))


def projectile_velocity_cm_s(E0_keV: float, projectile_mass_amu: float) -> float:
    """
    Compute projectile speed from kinetic energy.

    Parameters
    ----------
    E0_keV:
        Projectile kinetic energy [keV].
    projectile_mass_amu:
        Projectile mass [amu].

    Returns
    -------
    float
        Projectile speed [cm/s].
    """
    mass_kg = projectile_mass_amu * AMU_KG
    energy_J = E0_keV * 1.0e3 * EV_TO_J

    if mass_kg <= 0.0 or energy_J <= 0.0:
        return 0.0

    velocity_m_s = math.sqrt(2.0 * energy_J / mass_kg)

    return velocity_m_s * 100.0


def fermi_velocity_cm_s(EF_eV: float) -> float:
    """
    Compute Fermi velocity from Fermi energy.

    Parameters
    ----------
    EF_eV:
        Fermi energy [eV].

    Returns
    -------
    float
        Fermi velocity [cm/s].
    """
    if EF_eV <= 0.0:
        return 0.0

    EF_J = EF_eV * EV_TO_J
    velocity_m_s = math.sqrt(2.0 * EF_J / M_E)

    return velocity_m_s * 100.0


def compute_Reff_A(R0_A: float, v_proj_cm_s: float, vF_cm_s: float) -> float:
    """
    Compute the velocity-dependent effective interaction radius.

    The model uses

        Reff = R0 * vF / sqrt(v^2 + vF^2)

    where R0 is the static interaction radius, v is the projectile velocity,
    and vF is the target Fermi velocity.
    """
    denominator = math.sqrt(v_proj_cm_s * v_proj_cm_s + vF_cm_s * vF_cm_s)

    if denominator <= 0.0:
        return R0_A

    return R0_A * vF_cm_s / denominator


def _vf_pairs_to_arrays(pairs: List[Tuple[float, float]]) -> np.ndarray:
    """
    Convert digitized f(v) pairs to a NumPy array.

    Input convention
    ----------------
    The first column is velocity in units of 10^7 cm/s.

    Output convention
    -----------------
    The first column is velocity in cm/s.
    The second column is the corresponding f(v) value.
    """
    if not pairs:
        raise ValueError("f(v) pair list cannot be empty.")

    arr = np.asarray(pairs, dtype=float)

    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError("f(v) pairs must have shape (N, 2).")

    out = np.empty_like(arr, dtype=float)
    out[:, 0] = arr[:, 0] * 1.0e7
    out[:, 1] = arr[:, 1]

    return out

F_V_DB: Dict[str, Dict[str, np.ndarray]] = {
    "Fe": {
        "low": _vf_pairs_to_arrays([
            (0.29955017162921255, 1.0037097042367313),
            (0.3122237468566735, 1.0039713478409975),
            (0.3548877748751285, 1.0091707412211788),
            (0.3841030213878761, 0.9416412625832051),
            (0.4188673149635677, 0.8672544345419668),
            (0.4725301407231567, 0.7450834583014425),
            (0.517242613710377, 0.6569642185603441),
            (0.5791289497213421, 0.5356215908971628),
            (0.6533235569657226, 0.4310370994575784),
            (0.7314915193465229, 0.3483726895665336),
            (0.7946978028668715, 0.2927738722734935),
            (0.8831021145993033, 0.24394693529228056),
            (0.9962399823935207, 0.19976792588747969),
            (1.1553282517870365, 0.15751858787420564),
            (1.2550255435955164, 0.14137549570203511),
            (1.3999234935089897, 0.12462070202454238),
            (1.5502260838872783, 0.11388297465900009),
            (1.6909985912716203, 0.10596286443152497),
            (1.8309450864397583, 0.10083967210034621),
            (1.9902065870733534, 0.09683275738948988),
        ]),
        "mean": _vf_pairs_to_arrays([
            (0.300680736492353, 1.008119157943645),
            (0.31458498953706093, 1.0084058446626758),
            (0.32913221111705515, 1.008692612909048),
            (0.349580266208333, 1.00907509743126),
            (0.3685117712486324, 0.9833470727743423),
            (0.40490410482507805, 0.9136405516763011),
            (0.45850202160233566, 0.8057582794609681),
            (0.5211543447939475, 0.6685534204019967),
            (0.5726208765041627, 0.5717800779547061),
            (0.6174301446215323, 0.4997326712544524),
            (0.6733123470904093, 0.4255167031825019),
            (0.7398052231617179, 0.35763144659145013),
            (0.806763316524, 0.3018753555765626),
            (0.8698949193710357, 0.2661480523286747),
            (0.9703127527497982, 0.22370904368932212),
            (1.070159685751769, 0.19469758018213215),
            (1.1607186496172832, 0.1723706029068562),
            (1.2236133405042902, 0.1625652800729077),
            (1.2947284740500553, 0.15194249495626572),
            (1.396314506695875, 0.14201385291607735),
            (1.5116811224148872, 0.13333333333333341),
            (1.6743367793873356, 0.12462070202454238),
            (1.8200530020441226, 0.12020918067099451),
            (1.963521266251414, 0.11647739529817323),
        ]),
        "high": _vf_pairs_to_arrays([
            (0.29955017162921255, 1.0080952710630526),
            (0.3193611817876175, 1.008501425018395),
            (0.33920219041161476, 1.0088838370443796),
            (0.36027586488752933, 1.0092663940765623),
            (0.3812199834873664, 0.975017779458851),
            (0.4064322974192161, 0.9297356318176642),
            (0.4268316700863438, 0.8864724718811021),
            (0.4637130868101391, 0.8093364547928318),
            (0.5000000000000001, 0.7292761442934896),
            (0.5290667799886836, 0.6686167883149036),
            (0.5619362054012149, 0.6103506099872555),
            (0.6013614729847058, 0.542801880309783),
            (0.6411330350752131, 0.4827174663938425),
            (0.6835349238863007, 0.4274164461472957),
            (0.7260010189944109, 0.383424197429542),
            (0.7653175745295117, 0.34695578506316155),
            (0.8601193075159504, 0.28535644848967306),
            (0.977650900178311, 0.2357358181667869),
            (1.136645685819791, 0.1999336656137015),
            (1.1616522622698582, 0.18777510868904657),
            (1.2669247977047877, 0.17159579104452735),
            (1.4459836925819696, 0.1526285656737776),
            (1.6447720660665193, 0.14201385291607735),
            (1.8152841077278463, 0.13637086157603648),
            (1.9884387751286268, 0.13213735142591457),
        ]),
    },
    "W": {
        "low": _vf_pairs_to_arrays([
            (0.297811290664453, 0.9483729706192048),
            (0.32732247819076443, 0.8960854813883683),
            (0.3611653079614131, 0.8256066237873674),
            (0.407686925872228, 0.7370784514961198),
            (0.46203280494961463, 0.6336281204125273),
            (0.5237128199744311, 0.5278031643091576),
            (0.5869358369518962, 0.44243163493474286),
            (0.6629247383695867, 0.35486559956316677),
            (0.7403121100768979, 0.28642984379088776),
            (0.8174708151614682, 0.22973967099940704),
            (0.9132120105676722, 0.17411011265922485),
            (1.0008222515164227, 0.1396502524688126),
            (1.1094934771456046, 0.10853661484420854),
            (1.2486811549344652, 0.08382511982735887),
            (1.4267154519682221, 0.06433324490047165),
            (1.6484348139978808, 0.050634121219685115),
            (1.9403596859404029, 0.04164928507004462),
        ]),
        "mean": _vf_pairs_to_arrays([
            (0.2955051012506026, 0.9911414114298548),
            (0.32234993657626787, 0.9364959317695289),
            (0.35973339500270507, 0.8574187700290341),
            (0.39846630681480466, 0.7751875791210097),
            (0.4380267582105354, 0.7097311991263333),
            (0.494584364672377, 0.6024782212682446),
            (0.5500928420786867, 0.5114330714915307),
            (0.6189120534379198, 0.4180386586862449),
            (0.6990168847786358, 0.337419991831977),
            (0.7806977237480889, 0.2672484940176325),
            (0.8819234221731678, 0.20770636894741293),
            (0.9737081110371565, 0.17084964768365468),
            (1.2237461727497925, 0.10717734625362939),
            (1.3665081565098018, 0.08760535164210716),
            (1.5375700866248432, 0.07071067811865482),
            (1.7428311525681386, 0.058900983809200363),
            (1.9601961454952779, 0.05127628463379528),
        ]),
        "high": _vf_pairs_to_arrays([
            (0.2966203991739375, 0.9911414114298548),
            (0.31269457325853006, 0.9849155306759325),
            (0.32592427089434445, 0.9849155306759325),
            (0.3515491762249546, 0.9247676361424111),
            (0.3806199072792808, 0.8682929187536675),
            (0.42479012522032567, 0.7850188369841481),
            (0.4723521672177314, 0.6964404506368991),
            (0.5213864160464616, 0.5986937385302666),
            (0.5734058222065723, 0.5050280909118459),
            (0.6282011194478473, 0.43141935701318807),
            (0.6804985683280941, 0.36853922574806003),
            (0.7427500058832588, 0.3128464092738077),
            (0.8682282348726166, 0.23119190903560294),
            (1.018769774967367, 0.16977645114372447),
            (1.1862784504589892, 0.12785826787288274),
            (1.3397248737718637, 0.10450966467156131),
            (1.565303799760047, 0.08435499795799432),
            (1.7473731737668614, 0.07297400528407234),
            (1.9650354451958254, 0.06514914641492335),
        ]),
    },
    "Mo": {
        "low": _vf_pairs_to_arrays([
            (0.3046301122067319, 0.8894571088073028),
            (0.34230961579475305, 0.8202353027598845),
            (0.37917242448063077, 0.7419022795357074),
            (0.4152398486761412, 0.6709969427050224),
            (0.4598926291901073, 0.5868065715390016),
            (0.5050069420469118, 0.513149118240777),
            (0.5576533464982028, 0.43597956765176815),
            (0.624522456918071, 0.3547454130974599),
            (0.7094147386791597, 0.28453704627588194),
            (0.8035511233350897, 0.22821923538117858),
            (0.9284807470237677, 0.18044890753435855),
            (1.0282229953595976, 0.15405505572103403),
            (1.155082855733022, 0.13280724287260892),
            (1.3200987737284162, 0.1167296995428941),
            (1.513118606052999, 0.10459520152656632),
            (1.7149559615438275, 0.09739397889874563),
            (1.8838977595815116, 0.0933256659368273),
            (1.9943030511417112, 0.0911423935806043),
        ]),
        "mean": _vf_pairs_to_arrays([
            (0.3046602862458766, 0.911124530824493),
            (0.33750212189459916, 0.8441871106395784),
            (0.36235621698970155, 0.7933716872460267),
            (0.3934816510182093, 0.7349832702127836),
            (0.4236229897525338, 0.6743281793424221),
            (0.4651885569644413, 0.5925301759864574),
            (0.4979539353920684, 0.5384012132622695),
            (0.5375655493186025, 0.47991598206481617),
            (0.5902643015171224, 0.413658729447544),
            (0.6246585566184979, 0.374035473620204),
            (0.6705131026838959, 0.3333916893361358),
            (0.7237942292523272, 0.2915088669909955),
            (0.7924855718153514, 0.2512581438505407),
            (0.8603534316319894, 0.219702173329932),
            (0.9420421811461774, 0.19119821011852023),
            (1.0199663946997437, 0.17374559065611292),
            (1.1232665090188352, 0.15340944710613308),
            (1.230137596400759, 0.1394172417832354),
            (1.3549381269719272, 0.1279319930955813),
            (1.5531751016608417, 0.1168615769927999),
            (1.7553761026930863, 0.10933873199331406),
            (1.9840972664146248, 0.10479222282776178),
        ]),
        "high": _vf_pairs_to_arrays([
            (0.3047266796529202, 0.9606689271562159),
            (0.3271801107254098, 0.9115758610279012),
            (0.3562989192659122, 0.8445049027831051),
            (0.38250692498308936, 0.7785346976589544),
            (0.40369824051553105, 0.7280710952404438),
            (0.4334013469617953, 0.6744350515585674),
            (0.4705547916571561, 0.6011966091933697),
            (0.5065699538784161, 0.5436742198428598),
            (0.556230138584249, 0.4686144979918762),
            (0.6212403320688719, 0.3943588492724058),
            (0.6918448642517485, 0.3286833963567978),
            (0.7683398702698981, 0.27926565080513804),
            (0.8532757739802643, 0.23613846249854556),
            (0.9343295308733642, 0.20749005803785459),
            (1.0556311284788829, 0.17974252959304246),
            (1.1927755086585443, 0.1587327681292451),
            (1.3555824491095418, 0.14359928111376621),
            (1.5627732703798645, 0.13054838474067573),
            (1.7463238310278417, 0.12450923482874594),
            (1.985158746807015, 0.11933663561165274),
        ]),
    },
    "Au": {
        "low": _vf_pairs_to_arrays([
            (0.30132405514095517, 0.968337660073922),
            (0.32801569103298706, 0.9150671087951614),
            (0.36215868478999014, 0.840605310922576),
            (0.39985560616252774, 0.7559901026468857),
            (0.4427271629420982, 0.6703422932136471),
            (0.4833098853185047, 0.586048639948399),
            (0.5366453256021371, 0.49106648654718565),
            (0.6026481102819103, 0.3916018973888311),
            (0.6710488953154867, 0.3035724390602673),
            (0.7284274237469965, 0.2525789997821379),
            (0.7840293632270368, 0.20719948370633318),
            (0.8558976573957299, 0.1675855733034118),
            (0.9423178739918806, 0.13364143202288173),
            (1.0404032832218364, 0.10433509309670196),
            (1.1422169783949374, 0.0849865311154168),
            (1.275462434065015, 0.06777266978917373),
            (1.4122144498414333, 0.05719169429969758),
            (1.5373100512496936, 0.05000000000000002),
            (1.7263860376748714, 0.04309864106234892),
            (1.8953298930293236, 0.03959157336368231),
            (1.9943496523409425, 0.03794655488253341),
        ]),
        "mean": _vf_pairs_to_arrays([
            (0.3004727623061635, 1.0247093518114185),
            (0.3188656085162536, 0.968337660073922),
            (0.3530536124603583, 0.8958550401057425),
            (0.3843275128124234, 0.8171564084181758),
            (0.4243319767125344, 0.729721994595664),
            (0.4606147938964479, 0.6516429216133284),
            (0.5100008047105995, 0.5499054837503936),
            (0.5711084891974686, 0.45110691078293147),
            (0.6305548940930188, 0.36745078162819056),
            (0.6806089175521486, 0.3100827049965419),
            (0.7346362751141734, 0.26352853456541203),
            (0.7951989489293163, 0.22396376002643564),
            (0.8754904006112892, 0.17860032353126518),
            (0.9503498500398909, 0.14965418805580946),
            (1.0552252709966925, 0.11934201498234127),
            (1.195109539970438, 0.09317140691367815),
            (1.3345251836188001, 0.07807091821557108),
            (1.5286359852052924, 0.06404433448821366),
            (1.6973279068501377, 0.05719169429969758),
            (1.832063346481473, 0.052537831932660976),
            (1.9943496523409425, 0.05000000000000002),
        ]),
        "high": _vf_pairs_to_arrays([
            (0.30217775983992057, 1.0247093518114185),
            (0.32340829136574845, 0.9821329730943713),
            (0.32340829136574845, 0.9821329730943713),
            (0.3510615547429147, 0.9281035089281306),
            (0.3789291416275995, 0.8647270968835534),
            (0.417189718942055, 0.7722026963482712),
            (0.4490344254263183, 0.6994022556910251),
            (0.49297686087405, 0.6071448781205345),
            (0.5396904567136274, 0.5196538788831816),
            (0.6164436027360232, 0.4056985547869311),
            (0.7121258270022675, 0.2993083761116188),
            (0.7818143439884658, 0.24553324327359283),
            (0.8754904006112892, 0.1930506740870678),
            (0.9803906099397733, 0.15394862474986765),
            (1.1009702688743241, 0.12363801944407288),
            (1.2190136542044756, 0.10507566386532202),
            (1.372820362605305, 0.0886707763589276),
            (1.626804420711052, 0.07429971445684747),
            (1.837253908140952, 0.06922608929229027),
            (1.9887152678962194, 0.06588213364135302),
        ]),
    },
    "Cu": {
        "low": _vf_pairs_to_arrays([
            (0.371349670272087, 0.9963414629567029),
            (0.4119804472480829, 0.9326604075147994),
            (0.4557759677930898, 0.8600101540104741),
            (0.5014051025666377, 0.7851244937756058),
            (0.5393567487136973, 0.7168761397780313),
            (0.573704829065948, 0.6612227760603483),
            (0.6223462947320119, 0.5857855424241548),
            (0.6675760250398177, 0.524236882735155),
            (0.7181052457216207, 0.464456356733955),
            (0.7681357485286825, 0.40332431576112643),
            (0.8239608944961658, 0.35733913011465646),
            (0.8888177382453633, 0.3071855780898702),
            (0.9750598989993952, 0.25363960355514864),
            (1.0726761462077674, 0.21153743359856325),
            (1.1967396357106352, 0.17289710919136045),
            (1.3389041012244725, 0.1434575903522766),
            (1.5191231895660335, 0.1202203332833845),
            (1.733301068164789, 0.1022724808473754),
            (1.983233094240693, 0.09011569989951172),
        ]),
        "mean": _vf_pairs_to_arrays([
            (0.4154634656354553, 0.9855807013619617),
            (0.44068318830909164, 0.9416171043002687),
            (0.4740387571695858, 0.8860703388420399),
            (0.5042271646757001, 0.8255333663244943),
            (0.5423924143581443, 0.7613826640660626),
            (0.5657112050355102, 0.7059108548936176),
            (0.5966929881570094, 0.6381966590509437),
            (0.6400583350054577, 0.574017095486778),
            (0.6827326786726725, 0.5137258430454515),
            (0.7531938459439591, 0.43713769162378757),
            (0.8403066778366461, 0.3572882676820495),
            (0.942771307500055, 0.29201260149156977),
            (1.0284601040021828, 0.24725346334375853),
            (1.1377904033292876, 0.2062029556536302),
            (1.2765293606488433, 0.16937881912773586),
            (1.4122306256337223, 0.1485338270422919),
            (1.5492596422666558, 0.13026211811628735),
            (1.713953459523429, 0.11654936537619194),
            (1.8333648603992023, 0.1102307628274992),
            (1.9888063860626102, 0.10320216346381303),
        ]),
        "high": _vf_pairs_to_arrays([
            (0.3776552375780911, 0.9912286318991766),
            (0.41897593060741145, 0.9904831079290324),
            (0.4557759677930898, 0.9849195363839153),
            (0.4834427651406471, 0.9176477749182844),
            (0.5142300520010914, 0.8421671904257826),
            (0.553152426089089, 0.7689602977699171),
            (0.5900325281677192, 0.6779011546642374),
            (0.6240952154841426, 0.6159473415307197),
            (0.6770090214316207, 0.5348215794162011),
            (0.7201232687693797, 0.4834895523716224),
            (0.7702943675522502, 0.42837300570060294),
            (0.8309269312709104, 0.3795164480645027),
            (0.9039099828868361, 0.3278730582381973),
            (0.988837710310855, 0.2790095490020126),
            (1.0726761462077674, 0.24348139479957515),
            (1.1867068253654414, 0.2071780735953583),
            (1.2945670019082234, 0.17988355616917875),
            (1.4483526879558386, 0.15773294389988277),
            (1.620407059361782, 0.1390063788755543),
            (1.7977019463910837, 0.12625884330899548),
            (1.9776754206217098, 0.118791403772121),
        ]),
    },
    "Ag": {
        "low": _vf_pairs_to_arrays([
            (0.30047276230616354, 0.9730229988055307),
            (0.32524343387564886, 0.9088925036693185),
            (0.3510615547429148, 0.858002268005651),
            (0.380002715354168, 0.7888311191588417),
            (0.41955701319011157, 0.6879642974378773),
            (0.459313477035238, 0.593640812068181),
            (0.4971788169740548, 0.5068135355586245),
            (0.5458326547062509, 0.42591775025201717),
            (0.5941831472369091, 0.3522745913211078),
            (0.6359295154878736, 0.3023195245561185),
            (0.6942221912896118, 0.24742027051681514),
            (0.7862506580094951, 0.18709285697074185),
            (0.8534795977333004, 0.15805024123589984),
            (0.931714069136781, 0.13423007004719842),
            (1.0552252709966925, 0.11105463972658183),
            (1.1951095399704375, 0.09687305307143049),
            (1.326995304027356, 0.08814285688959876),
            (1.5114344037337095, 0.0819308438562022),
            (1.6973279068501377, 0.07860469190545595),
            (1.8634281382735614, 0.07620269916838311),
            (1.9887152678962183, 0.07543800622848089),
        ]),
        "mean": _vf_pairs_to_arrays([
            (0.3030338832363003, 0.9939007062119471),
            (0.3215835034016466, 0.9531394698123619),
            (0.3412686018989993, 0.90922625979911),
            (0.3714985722842372, 0.8315500409984903),
            (0.40440634866864167, 0.7525042039575983),
            (0.43774520030564473, 0.6666823497549178),
            (0.4632284986515075, 0.6063782902100969),
            (0.4943735520954413, 0.5400136196051789),
            (0.5381657373592738, 0.4513944042166921),
            (0.5858370854182299, 0.3773180911753958),
            (0.6341329040632924, 0.3187397337691298),
            (0.6883549035616227, 0.26642703027224074),
            (0.7472131949330894, 0.2227000745100086),
            (0.8157067236437349, 0.18813824010915806),
            (0.8930016176563254, 0.16148678491108825),
            (0.9943576339481093, 0.1364455443837542),
            (1.0824389917387764, 0.12347524586345911),
            (1.1984954980864395, 0.112345234673801),
            (1.342097790630973, 0.10331486370132843),
            (1.5200108614166716, 0.09756592588126925),
            (1.7312771967026555, 0.0931211155390245),
            (1.9774942083817646, 0.09126352590675288),
        ]),
        "high": _vf_pairs_to_arrays([
            (0.3038924321826948, 0.9991951501890441),
            (0.31976901155920506, 0.9838419328139177),
            (0.34417745178081144, 0.9141091312359791),
            (0.37360659746654473, 0.8404328624846696),
            (0.40785336182186754, 0.7645939992567978),
            (0.43650849402173936, 0.6881723378351594),
            (0.46717689049317257, 0.6193890705679616),
            (0.5085599637840926, 0.5288186353082145),
            (0.5504851344371621, 0.446719929344554),
            (0.5925044765593883, 0.38542235586406987),
            (0.628773466908146, 0.3396122399990801),
            (0.6786860790501363, 0.2899335075730763),
            (0.7263694896527153, 0.25280001912782096),
            (0.7840293632270368, 0.2169652178006972),
            (0.8607543485107843, 0.1833013190660833),
            (0.9290818149320519, 0.16499092391673245),
            (1.0463069299230923, 0.14315602690172638),
            (1.1783226988305127, 0.12754073436087413),
            (1.3083559587480234, 0.12042554516937959),
            (1.440461011686135, 0.11551915607779639),
            (1.6039538731563232, 0.11082223674035774),
            (1.7910633004761853, 0.10859277969783852),
            (1.9663364621925807, 0.10752627244274017),
        ]),
    },
    "Al": {
        "low": _vf_pairs_to_arrays([
            (0.301052104223804, 1.0161703873302073),
            (0.31281991252668995, 1.0161703873302073),
            (0.3337919984894362, 1.0161703873302073),
            (0.3625294778303205, 1.0161703873302073),
            (0.4031424760603962, 1.0161703873302073),
            (0.43144065745889937, 0.9724945336839079),
            (0.4630890990800087, 0.9082557483901208),
            (0.5029582795217971, 0.8197654957232776),
            (0.5430469865529054, 0.7327085428839585),
            (0.5760457571312091, 0.6645576538180791),
            (0.6312004822732704, 0.5547473942806977),
            (0.6957282196844236, 0.45191653307056406),
            (0.7578582832551991, 0.36814693492580924),
            (0.827975265100643, 0.3013728170207329),
            (0.909931461759974, 0.24312363342097718),
            (0.9853604039943019, 0.20394342750639605),
            (1.0893022042414162, 0.1694152071190852),
            (1.2185001114174785, 0.14491543525217046),
            (1.3195079107728942, 0.1327259717562657),
            (1.4630064908368097, 0.12156181671048864),
            (1.6173333014274967, 0.11408750899180038),
            (1.793220865533867, 0.10865226952945023),
            (1.9823806940075077, 0.10551622007555823),
        ]),
        "mean": _vf_pairs_to_arrays([
            (0.301052104223804, 1.0261394723846853),
            (0.3221841544581981, 1.0261394723846853),
            (0.3458180568902796, 1.0261394723846853),
            (0.37228208181713474, 1.0261394723846853),
            (0.4019551340732541, 1.0261394723846853),
            (0.4263803230173095, 0.9916693421536522),
            (0.4617252012925597, 0.9352500336449707),
            (0.495595173501877, 0.8607735831891402),
            (0.5350969980576592, 0.7693616786530599),
            (0.5811656246174354, 0.6645576538180791),
            (0.6368105623519353, 0.5656854249492378),
            (0.6916361137805591, 0.4815233082660408),
            (0.7511818147593898, 0.3961139453952353),
            (0.8134511746992817, 0.3322788269090397),
            (0.8808823651190096, 0.277373697140349),
            (0.9510938249993428, 0.23842262179628454),
            (1.023877099877746, 0.20796460811528306),
            (1.1022301776113295, 0.1840734674629047),
            (1.2042084168952158, 0.16134410251356648),
            (1.3312356347714678, 0.14491543525217046),
            (1.4979388429403109, 0.1314365208219775),
            (1.7105592599128563, 0.12038082706651031),
            (1.896585295004149, 0.11805315673900303),
            (1.9941095664304835, 0.11690625420562151),
        ]),
        "high": _vf_pairs_to_arrays([
            (0.301941387065001, 1.0211427643125912),
            (0.3308514068098208, 1.0211427643125912),
            (0.36146174992724506, 1.0211427643125912),
            (0.3914251906928236, 1.0211427643125912),
            (0.41521051753577604, 1.0161703873302073),
            (0.4417422091283659, 1.0161703873302073),
            (0.471357509217113, 1.0013980610192172),
            (0.5000000000000001, 0.9306959047781805),
            (0.521079162197504, 0.8734714590346438),
            (0.5494919353957808, 0.7845312886828973),
            (0.5760457571312091, 0.7115602480924682),
            (0.611049729628764, 0.6328974833317691),
            (0.6481807520619207, 0.5656854249492378),
            (0.6957282196844236, 0.4886265968711871),
            (0.7467635441587711, 0.41592921623056583),
            (0.8015425781313238, 0.3610284866025051),
            (0.8552796299564281, 0.3103299238765224),
            (0.907251516345819, 0.2787309563208718),
            (0.9680755113305152, 0.24671012093939),
            (1.0576417726655822, 0.21206507489527632),
            (1.1623312492348703, 0.1849741851812048),
            (1.2887366178327917, 0.16533041022382658),
            (1.4121294439358183, 0.15365751315116555),
            (1.570325712417042, 0.14350756201601259),
            (1.7565759511837271, 0.13733948690390851),
            (1.9882364814647857, 0.1327259717562657),
        ]),
    },
    "Ni": {
        "low": _vf_pairs_to_arrays([
            (0.5032393950685659, 0.9972768990616631),
            (0.5242485900534208, 0.997574565310431),
            (0.5508576863032221, 0.9979350170134137),
            (0.5738548456151906, 0.9957116979149001),
            (0.5901405241571807, 0.9759693966328198),
            (0.608196194974006, 0.9351068995765335),
            (0.6295086628982126, 0.8847257351920426),
            (0.6543791822799688, 0.8286605382831914),
            (0.6816981481027392, 0.7664082498614023),
            (0.7040690450549468, 0.7159940985895562),
            (0.7334624589953334, 0.6538854147199998),
            (0.7542777120529427, 0.6139511276042457),
            (0.775683690313374, 0.5764557193066197),
            (0.7976971582264413, 0.542620709111555),
            (0.822103137329509, 0.5069192864333142),
            (0.8527450233777384, 0.47599046373679105),
            (0.8864351262811219, 0.443577722792266),
            (0.9254319145149474, 0.41338512498178454),
            (0.9829263867423963, 0.3872496710738965),
            (1.0305955447520094, 0.37014546264296416),
            (1.075934357510962, 0.35919453989592387),
            (1.1501829477348449, 0.3468690388043906),
            (1.2163923899480118, 0.3409220316414975),
            (1.3087583645599374, 0.3351190921356286),
            (1.448100259033774, 0.33031645911042357),
            (1.5817161082099007, 0.32886175758284614),
            (1.742600951514086, 0.3282631100397418),
            (1.9828528808183385, 0.32774276137797015),
        ]),
        "mean": _vf_pairs_to_arrays([
            (0.5000000000000001, 1.0022863526109045),
            (0.5322080036823518, 1.0027430033436047),
            (0.5813147032404314, 1.0059295889619992),
            (0.6042811839990586, 0.9590106017527097),
            (0.6308652223200123, 0.8982661800131735),
            (0.6614604066300086, 0.8266325533857602),
            (0.6831671732331872, 0.7742122470533044),
            (0.7071067811865476, 0.7232961114936503),
            (0.7350430336052292, 0.6672591853091693),
            (0.7624399669747326, 0.6139993463920287),
            (0.794270245143309, 0.562157976789442),
            (0.8309993505831439, 0.5134098872178667),
            (0.8769454486858558, 0.46891849728178836),
            (0.947606663365932, 0.41766004043098304),
            (1.0000000000000002, 0.3942152833797578),
            (1.0829051104146048, 0.3740437212650289),
            (1.1726834781620676, 0.36124272404836166),
            (1.2808866897642726, 0.35244891550768015),
            (1.4387787136939785, 0.3474361249938838),
            (1.5919637149315136, 0.3450649115282908),
            (1.811447328527813, 0.34364779941711765),
            (1.9785891210446984, 0.3438691765205209),
        ]),
        "high": _vf_pairs_to_arrays([
            (0.502157271472831, 1.0023178390873373),
            (0.502157271472831, 1.0023178390873373),
            (0.5276450866480641, 1.0026800046683297),
            (0.5276450866480641, 1.0026800046683297),
            (0.5556213389627563, 1.0030580560983287),
            (0.583822810492507, 1.0034204891405132),
            (0.6016851874181743, 0.9736420724322439),
            (0.6295086628982126, 0.9166094201918958),
            (0.6295086628982126, 0.9166094201918958),
            (0.6557893364167912, 0.8520485697191728),
            (0.6802322818401622, 0.8041189762676133),
            (0.7101576237611457, 0.7381011166965041),
            (0.7382144083406285, 0.6757709362202593),
            (0.7657295469557341, 0.6234062021083816),
            (0.7959818574657569, 0.5824261353102476),
            (0.8150547870918057, 0.551003232123506),
            (0.8527450233777384, 0.5070546622684374),
            (0.9037760724061947, 0.4631285558918763),
            (0.9455690098357188, 0.4360000549584965),
            (1.0151825179503484, 0.4053797779618978),
            (1.0946235364347188, 0.3865750950103935),
            (1.2085623679981172, 0.3724549436825264),
            (1.334361037127512, 0.3661842864350833),
            (1.4796104463234359, 0.3618560434530801),
            (1.6619987011662876, 0.359425932172945),
            (1.8468838873927491, 0.3587941884854407),
            (1.9828528808183385, 0.3598891640100933),
        ]),
    },
}

# ============================================================
# MATERIAL-DEPENDENT FIRSOV PREFACTOR f(v)
# ============================================================

def interpolate_f_log(material: str, v_cm_s: float) -> Tuple[float, float, float]:
    """
    Interpolate the material-dependent Firsov prefactor f(v).

    The interpolation is performed logarithmically in projectile velocity and
    linearly in f(v). The internal F_V_DB database stores three curves per
    material:

        low, mean, high

    Parameters
    ----------
    material:
        Target material key, e.g. "W", "Mo", "Au".
    v_cm_s:
        Projectile velocity [cm/s].

    Returns
    -------
    tuple[float, float, float]
        Interpolated (low, mean, high) f(v) values.
    """
    if material not in F_V_DB:
        valid_materials = ", ".join(sorted(F_V_DB.keys()))
        raise ValueError(
            f"Material {material!r} not found in F_V_DB. "
            f"Valid options are: {valid_materials}"
        )

    data = F_V_DB[material]

    def interp_curve(arr: np.ndarray) -> float:
        velocity_grid = arr[:, 0]
        f_values = arr[:, 1]

        # Preserve original behavior outside the tabulated range.
        if v_cm_s <= velocity_grid[0]:
            return 1.0

        if v_cm_s >= velocity_grid[-1]:
            return float(f_values[-1])

        return float(
            np.interp(
                np.log10(v_cm_s),
                np.log10(velocity_grid),
                f_values,
            )
        )

    return (
        interp_curve(data["low"]),
        interp_curve(data["mean"]),
        interp_curve(data["high"]),
    )


# ============================================================
# RECOIL SCATTERING-ANGLE RECONSTRUCTION
# ============================================================

def particle_speed_from_energy_eV(E_eV: float, mass_amu: float) -> float:
    """
    Compute particle speed from kinetic energy.

    Parameters
    ----------
    E_eV:
        Particle kinetic energy [eV].
    mass_amu:
        Particle mass [amu].

    Returns
    -------
    float
        Particle speed [m/s].
    """
    if E_eV <= 0.0 or mass_amu <= 0.0:
        return 0.0

    mass_kg = mass_amu * AMU_KG

    return math.sqrt(2.0 * E_eV * EV_TO_J / mass_kg)


def add_recoil_scattering_angles(
    recoil_segments: List[Dict[str, Any]],
    *,
    mass_A_amu: float,
    mass_B_amu: float,
) -> List[Dict[str, Any]]:
    """
    Reconstruct recoil scattering angles from consecutive recoil segments.

    The scattering angle is reconstructed by comparing the incoming direction
    of a recoil segment with the inferred outgoing direction after momentum
    transfer to the next recoil segment.

    Parameters
    ----------
    recoil_segments:
        Recoil distance segments generated by build_recoil_distance_segments.
    mass_A_amu:
        Mass of the incoming moving atom [amu].
    mass_B_amu:
        Mass of the struck target atom [amu].

    Returns
    -------
    list[dict]
        Copy of recoil_segments with an added ``theta_scatter_deg`` field.
    """
    grouped_segments: Dict[Tuple[int, int], List[Dict[str, Any]]] = {}

    for segment in recoil_segments:
        key = (
            int(segment["ion"]),
            int(segment.get("cascade", 0)),
        )
        grouped_segments.setdefault(key, []).append(segment)

    output_segments: List[Dict[str, Any]] = []

    for key in sorted(grouped_segments.keys()):
        segments = grouped_segments[key]
        segments.sort(key=lambda seg: int(seg.get("segment_index", 0)))

        for index, segment in enumerate(segments):
            current = dict(segment)
            current["theta_scatter_deg"] = float("nan")

            if index + 1 >= len(segments):
                output_segments.append(current)
                continue

            next_segment = segments[index + 1]

            u_A1 = unit_vec(
                float(segment["dx_A"]),
                float(segment["dy_A"]),
                float(segment["dz_A"]),
            )
            u_B2 = unit_vec(
                float(next_segment["dx_A"]),
                float(next_segment["dy_A"]),
                float(next_segment["dz_A"]),
            )

            E_A1_eV = float(segment.get("from_E_eV", 0.0))
            E_B2_eV = float(next_segment.get("to_E_eV", 0.0))

            v_A1 = particle_speed_from_energy_eV(E_A1_eV, mass_A_amu)
            v_B2 = particle_speed_from_energy_eV(E_B2_eV, mass_B_amu)

            v_A1_vec = (
                v_A1 * u_A1[0],
                v_A1 * u_A1[1],
                v_A1 * u_A1[2],
            )
            v_B2_vec = (
                v_B2 * u_B2[0],
                v_B2 * u_B2[1],
                v_B2 * u_B2[2],
            )

            mass_ratio = mass_B_amu / mass_A_amu if mass_A_amu > 0.0 else 1.0

            # Momentum-based reconstruction of the outgoing velocity of A.
            v_A2_vec = (
                v_A1_vec[0] - mass_ratio * v_B2_vec[0],
                v_A1_vec[1] - mass_ratio * v_B2_vec[1],
                v_A1_vec[2] - mass_ratio * v_B2_vec[2],
            )

            u_A2 = unit_vec(*v_A2_vec)

            cos_theta = clamp(dot(u_A1, u_A2), -1.0, 1.0)
            current["theta_scatter_deg"] = math.degrees(math.acos(cos_theta))

            output_segments.append(current)

    return output_segments


# ============================================================
# BCA EXCITATION: STREAMING ELECTRON GENERATION
# ============================================================

def cylinder_volume_A3(distance_A: float, radius_A: float) -> float:
    """
    Return the volume of a cylindrical interaction region.

    Parameters
    ----------
    distance_A:
        Segment length [Angstrom].
    radius_A:
        Cylinder radius [Angstrom].

    Returns
    -------
    float
        Cylinder volume [Angstrom^3].
    """
    if distance_A <= 0.0 or radius_A <= 0.0:
        return 0.0

    return math.pi * radius_A * radius_A * distance_A


def generate_energy_from_3d_dos_T(
    Ef_eV: float,
    T_K: float,
    rng: random.Random,
) -> float:
    """
    Sample an occupied electron energy from a free-electron-like 3D DOS.

    The returned energy is expressed relative to the Fermi level, so occupied
    states are negative or zero.

    Parameters
    ----------
    Ef_eV:
        Fermi energy [eV].
    T_K:
        Temperature [K].
    rng:
        Random-number generator.

    Returns
    -------
    float
        Electron energy relative to the Fermi level [eV].
    """
    if Ef_eV <= 0.0:
        return 0.0

    if T_K <= 0.0:
        uniform_sample = rng.random()
        kinetic_energy = Ef_eV * (uniform_sample ** (2.0 / 3.0))
        return -(Ef_eV - kinetic_energy)

    beta = 1.0 / (KB_EV * T_K)

    while True:
        uniform_sample = rng.random()
        kinetic_energy = Ef_eV * (uniform_sample ** (2.0 / 3.0))
        E_rel_eV = -(Ef_eV - kinetic_energy)

        fermi_dirac_probability = 1.0 / (1.0 + math.exp(E_rel_eV * beta))

        if rng.random() < fermi_dirac_probability:
            return E_rel_eV


def electron_velocity_from_E1(E_rel_eV: float, Ef_eV: float) -> float:
    """
    Compute electron speed from an energy sampled relative to the Fermi level.

    Parameters
    ----------
    E_rel_eV:
        Electron energy relative to the Fermi level [eV].
    Ef_eV:
        Fermi energy [eV].

    Returns
    -------
    float
        Electron speed [m/s].
    """
    kinetic_energy_eV = Ef_eV + float(E_rel_eV)

    if kinetic_energy_eV <= 0.0:
        return 0.0

    return math.sqrt(2.0 * kinetic_energy_eV * EV_TO_J / M_E)


def _segment_theta_p_deg(segment: Dict[str, Any], *, plane: str) -> float:
    """
    Return the projected segment angle in the selected plane.

    Parameters
    ----------
    segment:
        Track segment dictionary.
    plane:
        Either "xy" or "xz". For "xy", the perpendicular coordinate is y.
        For "xz", the perpendicular coordinate is z.
    """
    if plane not in {"xy", "xz"}:
        raise ValueError("plane must be either 'xy' or 'xz'.")

    d_perp_A = float(segment["dy_A"]) if plane == "xy" else float(segment["dz_A"])

    return angle_2d_deg(float(segment["dx_A"]), d_perp_A)


def iter_bca_excited_electrons_all(
    segments: List[Dict[str, Any]],
    *,
    Ef_eV: float,
    T_K: float,
    n_free_e_cm3: float,
    radius_A: float,
    plane: str,
    seed: int,
    m_projectile_amu: float,
    m_recoil_amu: float,
) -> Iterator[Dict[str, Any]]:
    """
    Stream BCA-excited electrons from primary and recoil track segments.

    For each track segment, the number of sampled electrons is obtained from
    the free-electron density and the cylindrical interaction volume. Each
    sampled electron is assigned an initial energy from the occupied DOS and an
    energy gain from a binary-collision approximation.

    Yields
    ------
    dict
        Excited-electron record with energy, angle, depth, and track metadata.
    """
    if plane not in {"xy", "xz"}:
        raise ValueError("plane must be either 'xy' or 'xz'.")

    rng = random.Random(seed)

    for segment in segments:
        volume_A3 = cylinder_volume_A3(
            float(segment["distance_A"]),
            float(radius_A),
        )

        expected_electron_count = n_free_e_cm3 * volume_A3 * 1.0e-24

        integer_count = int(expected_electron_count)
        fractional_count = expected_electron_count - integer_count

        sampled_count = integer_count
        if rng.random() < fractional_count:
            sampled_count += 1

        if sampled_count <= 0:
            continue

        theta_projectile_deg = _segment_theta_p_deg(segment, plane=plane)

        x_start_A = float(segment["from_x_A"])
        x_end_A = float(segment["to_x_A"])
        x_min_A, x_max_A = (
            (x_start_A, x_end_A)
            if x_start_A <= x_end_A
            else (x_end_A, x_start_A)
        )

        if segment["track_kind"] == "PRIMARY":
            projectile_energy_eV = float(segment["from_E_keV"]) * 1.0e3
            projectile_speed_m_s = particle_speed_from_energy_eV(
                projectile_energy_eV,
                m_projectile_amu,
            )
        else:
            projectile_energy_eV = float(segment["from_E_eV"])
            projectile_speed_m_s = particle_speed_from_energy_eV(
                projectile_energy_eV,
                m_recoil_amu,
            )

        for _ in range(sampled_count):
            theta_collision_deg = sample_isotropic_theta_deg(rng)

            # Convert collision angle into a final electron direction relative
            # to the projected projectile/recoil direction.
            delta_deg = 180.0 - theta_collision_deg
            sign = -1.0 if rng.random() < 0.5 else 1.0
            theta_final_deg = wrap_deg_180(theta_projectile_deg + sign * delta_deg)

            E1_eV = generate_energy_from_3d_dos_T(Ef_eV, T_K, rng)
            electron_speed_m_s = electron_velocity_from_E1(E1_eV, Ef_eV)

            # Maximum binary-collision energy transfer.
            Emax_J = (
                2.0
                * M_E
                * projectile_speed_m_s
                * (projectile_speed_m_s + electron_speed_m_s)
            )

            dE_eV = (
                Emax_J
                * (math.sin(math.radians(theta_collision_deg) / 2.0) ** 2)
                / EV_TO_J
            )

            E2_eV = dE_eV - abs(E1_eV)

            yield {
                "track_kind": segment["track_kind"],
                "E1_eV": float(E1_eV),
                "dE_eV": float(dE_eV),
                "E2_eV": float(E2_eV),
                "Efinal_eV": float(E2_eV),
                "theta_coll_deg": float(theta_collision_deg),
                "theta_final_deg": float(theta_final_deg),
                "x_A": float(rng.uniform(x_min_A, x_max_A)),
            }


# ============================================================
# FIRSOV MODEL: SCREENED POTENTIALS AND THRESHOLD SOLVE
# ============================================================

def a_tf_A(Z1: int, Z2: int) -> float:
    """Return the Thomas-Fermi-Moliere screening length [Angstrom]."""
    return 0.88534 * A0_A * (math.sqrt(Z1) + math.sqrt(Z2)) ** (-2.0 / 3.0)


def a_zbl_A(Z1: int, Z2: int) -> float:
    """Return the ZBL screening length [Angstrom]."""
    return 0.8854 * A0_A / (Z1 ** 0.23 + Z2 ** 0.23)


def phi_moliere(x: float) -> float:
    """Moliere screening function."""
    return (
        0.35 * math.exp(-0.3 * x)
        + 0.55 * math.exp(-1.2 * x)
        + 0.10 * math.exp(-6.0 * x)
    )


def phi_zbl(x: float) -> float:
    """ZBL universal screening function."""
    return (
        0.1818 * math.exp(-3.2 * x)
        + 0.5099 * math.exp(-0.9423 * x)
        + 0.2802 * math.exp(-0.4029 * x)
        + 0.02817 * math.exp(-0.2016 * x)
    )


def V_screened_eV(
    r_A: float,
    Z1: int,
    Z2: int,
    *,
    model: PotentialModel,
) -> float:
    """
    Return screened nuclear interaction potential energy.

    Parameters
    ----------
    r_A:
        Interatomic distance [Angstrom].
    Z1, Z2:
        Atomic numbers of the two collision partners.
    model:
        Screening model, either "TFM" or "ZBL".

    Returns
    -------
    float
        Screened potential energy [eV].
    """
    if r_A <= 0.0:
        raise ValueError("r_A must be positive.")

    if model == "TFM":
        screening_length_A = a_tf_A(Z1, Z2)
        screening_value = phi_moliere(r_A / screening_length_A)
    elif model == "ZBL":
        screening_length_A = a_zbl_A(Z1, Z2)
        screening_value = phi_zbl(r_A / screening_length_A)
    else:
        raise ValueError(f"Unknown screened-potential model: {model!r}")

    return (Z1 * Z2 * E2_EVA / r_A) * screening_value


def reduced_mass_kg(m1_amu: float, m2_amu: float) -> float:
    """Return the reduced mass of a two-body collision system [kg]."""
    m1_kg = m1_amu * AMU_KG
    m2_kg = m2_amu * AMU_KG

    if m1_kg <= 0.0 or m2_kg <= 0.0:
        raise ValueError("Masses must be positive.")

    return (m1_kg * m2_kg) / (m1_kg + m2_kg)


def v_from_Elab_mps(Elab_eV: float, m1_amu: float) -> float:
    """Return projectile speed from laboratory-frame kinetic energy [m/s]."""
    if Elab_eV <= 0.0 or m1_amu <= 0.0:
        return 0.0

    m1_kg = m1_amu * AMU_KG

    return math.sqrt(2.0 * Elab_eV * EV_TO_J / m1_kg)


def Ecm_from_v_eV(v_mps: float, mu_kg: float) -> float:
    """Return center-of-mass kinetic energy from relative speed [eV]."""
    if v_mps <= 0.0 or mu_kg <= 0.0:
        return 0.0

    return 0.5 * mu_kg * v_mps * v_mps / EV_TO_J


def solve_R0_b0_A(
    Ecm_eV: float,
    Z1: int,
    Z2: int,
    *,
    model: PotentialModel,
) -> float:
    """
    Solve the b = 0 distance of closest approach.

    For a head-on collision, R0 is obtained from

        V_screened(R0) = E_cm

    using a robust bisection solve.
    """
    if Ecm_eV <= 0.0:
        raise ValueError("Ecm_eV must be positive.")

    lower_A = 1.0e-6
    upper_A = 50.0

    # Ensure the lower bound lies in the repulsive/high-potential region.
    for _ in range(200):
        if V_screened_eV(lower_A, Z1, Z2, model=model) <= Ecm_eV:
            lower_A *= 0.5
        else:
            break

    # Ensure the upper bound lies in the low-potential region.
    for _ in range(200):
        if V_screened_eV(upper_A, Z1, Z2, model=model) >= Ecm_eV:
            upper_A *= 2.0
        else:
            break

    for _ in range(250):
        midpoint_A = 0.5 * (lower_A + upper_A)
        potential_mid_eV = V_screened_eV(midpoint_A, Z1, Z2, model=model)

        if potential_mid_eV > Ecm_eV:
            lower_A = midpoint_A
        else:
            upper_A = midpoint_A

    return 0.5 * (lower_A + upper_A)


def Efirsov_eV(v_mps: float, R0_A: float, Z1: int, Z2: int) -> float:
    """
    Return Firsov inelastic energy transfer for a binary atomic collision.

    Parameters
    ----------
    v_mps:
        Projectile speed [m/s].
    R0_A:
        Distance of closest approach [Angstrom].
    Z1, Z2:
        Atomic numbers of collision partners.

    Returns
    -------
    float
        Firsov inelastic energy [eV].
    """
    Zsum = Z1 + Z2
    v_cm_s = v_mps * 100.0
    R0_cm = R0_A * 1.0e-8

    numerator = (Zsum ** (5.0 / 3.0)) * 4.3e-8 * v_cm_s
    denominator = (
        1.0
        + 3.1 * (Zsum ** (1.0 / 3.0)) * 1.0e7 * R0_cm
    ) ** 5

    return numerator / denominator


@dataclass
class FirsovThresholdResult:
    """Output of the head-on Firsov threshold solve."""

    model: str
    Elab_eV: float
    Elab_keV: float
    v_mps: float
    Ecm_eV: float
    R0_A: float
    Efirsov_check_eV: float


def solve_firsov_threshold_b0(
    *,
    Ef_target_eV: float,
    Z1: int,
    Z2: int,
    m1_amu: float,
    m2_amu: float,
    model: PotentialModel,
) -> FirsovThresholdResult:
    """
    Solve for the laboratory energy at which Efirsov reaches a target value.

    The solve assumes a head-on collision, b = 0.
    """
    if Ef_target_eV <= 0.0:
        raise ValueError("Ef_target_eV must be positive.")

    reduced_mass = reduced_mass_kg(m1_amu, m2_amu)

    def firsov_at_energy(Elab_eV: float) -> float:
        velocity_m_s = v_from_Elab_mps(Elab_eV, m1_amu)
        Ecm_eV = Ecm_from_v_eV(velocity_m_s, reduced_mass)
        R0_A = solve_R0_b0_A(Ecm_eV, Z1, Z2, model=model)

        return Efirsov_eV(velocity_m_s, R0_A, Z1, Z2)

    lower_eV = 1.0
    upper_eV = 2.0e6

    f_lower = firsov_at_energy(lower_eV)
    f_upper = firsov_at_energy(upper_eV)

    expansion_count = 0
    while f_upper < Ef_target_eV and expansion_count < 60:
        upper_eV *= 2.0
        f_upper = firsov_at_energy(upper_eV)
        expansion_count += 1

    if f_lower > Ef_target_eV:
        raise RuntimeError("Lower threshold bracket is too high; decrease lower_eV.")

    if f_upper < Ef_target_eV:
        raise RuntimeError("Upper threshold bracket is too low; increase upper_eV.")

    for _ in range(100):
        midpoint_eV = 0.5 * (lower_eV + upper_eV)

        if firsov_at_energy(midpoint_eV) < Ef_target_eV:
            lower_eV = midpoint_eV
        else:
            upper_eV = midpoint_eV

    Elab_eV = 0.5 * (lower_eV + upper_eV)
    velocity_m_s = v_from_Elab_mps(Elab_eV, m1_amu)
    Ecm_eV = Ecm_from_v_eV(velocity_m_s, reduced_mass)
    R0_A = solve_R0_b0_A(Ecm_eV, Z1, Z2, model=model)
    Efirsov_check_eV = Efirsov_eV(velocity_m_s, R0_A, Z1, Z2)

    return FirsovThresholdResult(
        model=model,
        Elab_eV=Elab_eV,
        Elab_keV=Elab_eV / 1.0e3,
        v_mps=velocity_m_s,
        Ecm_eV=Ecm_eV,
        R0_A=R0_A,
        Efirsov_check_eV=Efirsov_check_eV,
    )


def collision_energy_eV_for_firsov(segment: Dict[str, Any]) -> Optional[float]:
    """
    Return the collision energy used for Firsov excitation.

    Primary exit segments are ignored because they do not correspond to a new
    atomic collision inside the target.
    """
    track_kind = segment.get("track_kind")

    if track_kind == "PRIMARY":
        if segment.get("to_event_kind") == "EXIT":
            return None

        return float(segment["to_E_keV"]) * 1.0e3

    if track_kind == "RECOIL":
        return float(segment.get("to_E_eV", 0.0))

    return None


def collision_depth_A_for_firsov(segment: Dict[str, Any]) -> float:
    """Return the collision depth used for Firsov electron generation [Angstrom]."""
    return float(segment["to_x_A"])


def collision_theta_p_deg_for_firsov(
    segment: Dict[str, Any],
    *,
    plane: str,
) -> float:
    """Return the projected collision direction angle used by the Firsov model."""
    return _segment_theta_p_deg(segment, plane=plane)


def iter_firsov_excited_electrons_above_wf(
    segments: List[Dict[str, Any]],
    *,
    plane: str,
    model: PotentialModel,
    threshold_Elab_eV: float,
    Z1: int,
    Z2: int,
    m1_amu: float,
    m2_amu: float,
    Ef_eV: float,
    T_K: float,
    seed: int,
    f_absorb: float,
    wf_eV: float,
) -> Iterator[Dict[str, Any]]:
    """
    Stream Firsov-excited electrons whose final energy exceeds the work function.

    For each eligible collision segment, the head-on distance of closest
    approach is computed, the Firsov energy is evaluated, and a fraction
    f_absorb is assigned to the excited electron. The electron is yielded only
    if its final energy lies above the work-function threshold.

    Yields
    ------
    dict
        Firsov-excited electron record.
    """
    if plane not in {"xy", "xz"}:
        raise ValueError("plane must be either 'xy' or 'xz'.")

    rng = random.Random(seed)
    reduced_mass = reduced_mass_kg(m1_amu, m2_amu)
    f_absorb = clamp(float(f_absorb), 0.0, 1.0)

    for segment in segments:
        Elab_eV = collision_energy_eV_for_firsov(segment)

        if Elab_eV is None or Elab_eV <= 0.0:
            continue

        if Elab_eV < threshold_Elab_eV:
            continue

        velocity_m_s = v_from_Elab_mps(Elab_eV, m1_amu)
        Ecm_eV = Ecm_from_v_eV(velocity_m_s, reduced_mass)

        R0_A = solve_R0_b0_A(Ecm_eV, Z1, Z2, model=model)

        Efirsov_raw_eV = Efirsov_eV(velocity_m_s, R0_A, Z1, Z2)
        Efirsov_eff_eV = f_absorb * Efirsov_raw_eV

        E1_eV = generate_energy_from_3d_dos_T(Ef_eV, T_K, rng)

        theta_collision_deg = sample_isotropic_theta_deg(rng)
        theta_projectile_deg = collision_theta_p_deg_for_firsov(
            segment,
            plane=plane,
        )

        delta_deg = 180.0 - theta_collision_deg
        sign = -1.0 if rng.random() < 0.5 else 1.0
        theta_final_deg = wrap_deg_180(theta_projectile_deg + sign * delta_deg)

        E_final_eV = Efirsov_eff_eV - abs(E1_eV)

        if E_final_eV >= wf_eV:
            yield {
                "track_kind": segment["track_kind"],
                "Efinal_eV": float(E_final_eV),
                "theta_final_deg": float(theta_final_deg),
                "x_A": float(collision_depth_A_for_firsov(segment)),
                "Efirsov_raw_eV": float(Efirsov_raw_eV),
                "Efirsov_eff_eV": float(Efirsov_eff_eV),
            }

# ============================================================
# TRANSPORT / RAYTRACING
# ============================================================

LARGE_MFP_A = 1.0e30


def _rt_clamp(x: float, lo: float, hi: float) -> float:
    """Clamp x to the closed interval [lo, hi]."""
    return lo if x < lo else hi if x > hi else x


def _rt_safe_asin(x: float) -> float:
    """Return asin(x), clipping x to [-1, 1] first."""
    return math.asin(_rt_clamp(x, -1.0, 1.0))


def _rt_safe_acos(x: float) -> float:
    """Return acos(x), clipping x to [-1, 1] first."""
    return math.acos(_rt_clamp(x, -1.0, 1.0))


def _rt_safe_sqrt(x: float) -> float:
    """Return sqrt(x), using zero for non-positive x."""
    return math.sqrt(x) if x > 0.0 else 0.0


@dataclass
class Node:
    """
    Electron transport node.

    Parameters
    ----------
    E:
        Electron kinetic energy inside the target [keV].
    x, y, z:
        Electron position [Angstrom]. The surface is at z = 0, and emission
        occurs when the electron crosses into z < 0.
    theta:
        Polar angle [rad].
    psi:
        Azimuthal angle [rad].
    steplength:
        Previous sampled transport step length [Angstrom].
    """

    E: float
    x: float
    y: float
    z: float
    theta: float
    psi: float
    steplength: float
    left: Optional["Node"] = None
    right: Optional["Node"] = None

    def __post_init__(self) -> None:
        self.E = float(self.E)
        self.x = float(self.x)
        self.y = float(self.y)
        self.z = float(self.z)
        self.theta = float(self.theta)
        self.psi = float(self.psi)
        self.steplength = float(self.steplength)


@dataclass
class RaytraceStats:
    """Diagnostics accumulated during electron ray tracing."""

    mfp_el_sum: float = 0.0
    mfp_p_sum: float = 0.0
    mfp_res_sum: float = 0.0
    mfp_totinel_sum: float = 0.0
    mfp_T_sum: float = 0.0
    mfp_samples: int = 0

    n_nodes_visited: int = 0
    n_terminated_low_energy: int = 0
    n_terminated_barrier: int = 0

    n_emitted: int = 0
    n_reflected_thermalized: int = 0

    n_height_stop: int = 0

    n_elastic_events: int = 0
    n_plasmon_events: int = 0
    n_plasmon_decay_generated: int = 0
    n_residual_events: int = 0
    n_residual_branches: int = 0


@dataclass
class RaytraceMFP:
    """Mean-free-path components used by the transport model."""

    elastic_A: float
    plasmon_A: float
    residual_A: float
    total_inelastic_A: float
    total_A: float


def _imfp_log_interp_A(
    E_minus_EF_eV: float,
    table: List[Tuple[float, float]],
) -> float:
    """
    Log-log interpolation of the tabulated total inelastic mean free path.

    Parameters
    ----------
    E_minus_EF_eV:
        Electron energy coordinate used by the IMFP table [eV].
    table:
        Sequence of ``(energy_eV, lambda_A)`` values.

    Returns
    -------
    float
        Interpolated IMFP [Angstrom].
    """
    if E_minus_EF_eV <= 0.0:
        return LARGE_MFP_A

    arr = np.asarray(table, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] == 0:
        return LARGE_MFP_A

    x = arr[:, 0]
    y = arr[:, 1]

    if E_minus_EF_eV <= x[0]:
        return float(y[0])

    if E_minus_EF_eV >= x[-1]:
        return float(y[-1])

    return float(
        np.exp(
            np.interp(
                np.log(E_minus_EF_eV),
                np.log(x),
                np.log(y),
            )
        )
    )


def _rt_mfp_total_experimental(
    E_keV: float,
    *,
    Ef_imfp_eV: float,
    imfp_table: List[Tuple[float, float]],
) -> float:
    """
    Return total experimental/digitized inelastic MFP [Angstrom].

    The ``Ef_imfp_eV`` parameter is kept in the signature for compatibility
    with the rest of the code and to document the IMFP energy reference.
    """
    del Ef_imfp_eV

    E_minus_EF_eV = max(float(E_keV), RAYTRACE_EPS_KEV) * 1000.0

    return _imfp_log_interp_A(E_minus_EF_eV, imfp_table)


def _rt_mfp_elastic(
    E_keV: float,
    *,
    Z: float,
    rho: float,
    AW: float,
    Na: float,
) -> float:
    """Return elastic mean free path [Angstrom]."""
    E = max(float(E_keV), RAYTRACE_EPS_KEV)
    sqrt_E = _rt_safe_sqrt(E)

    denominator = (
        E
        + 0.005 * (Z ** 1.7) * sqrt_E
        + 0.0007 * (Z ** 2) / max(sqrt_E, 1.0e-30)
    )

    sigma_el = 3.0e-18 * (Z ** 1.7) / denominator

    if sigma_el <= 0.0 or not math.isfinite(sigma_el):
        return LARGE_MFP_A

    return AW / (Na * rho * sigma_el) * 1.0e8


def _rt_mfp_plasmon(
    E_keV: float,
    *,
    rho: float,
    AW: float,
    Na: float,
    r_Bohr_cm: float,
    E_plasmon_eV: float,
    z_factor: float,
) -> float:
    """Return plasmon mean free path [Angstrom]."""
    E_keV_safe = max(float(E_keV), RAYTRACE_EPS_KEV)
    E_eV = 1000.0 * E_keV_safe

    if E_plasmon_eV <= 0.0 or z_factor <= 0.0:
        return LARGE_MFP_A

    if E_eV <= E_plasmon_eV:
        return LARGE_MFP_A

    theta_p = E_plasmon_eV / (2.0 * E_eV)
    if theta_p <= 0.0 or not math.isfinite(theta_p):
        return LARGE_MFP_A

    arg_den = theta_p * theta_p
    arg_num = arg_den + 0.175 * 0.175

    try:
        log_term = math.log(arg_num) - math.log(arg_den)
    except ValueError:
        return LARGE_MFP_A

    sigma_p = (
        z_factor
        * AW
        * theta_p
        / (2.0 * Na * rho * r_Bohr_cm)
        * log_term
    )

    if sigma_p <= 0.0 or not math.isfinite(sigma_p):
        return LARGE_MFP_A

    return AW / (Na * rho * sigma_p) * 1.0e8


def _rt_mfp_residual_from_total_plasmon(
    E_keV: float,
    *,
    Ef_imfp_eV: float,
    imfp_table: List[Tuple[float, float]],
    rho: float,
    AW: float,
    Na: float,
    r_Bohr_cm: float,
    E_plasmon_eV: float,
    z_factor: float,
) -> float:
    """
    Return residual inelastic MFP after subtracting the plasmon channel.

    The total inelastic scattering rate is interpreted as

        1/lambda_total = 1/lambda_plasmon + 1/lambda_residual.
    """
    lambda_total_A = _rt_mfp_total_experimental(
        E_keV,
        Ef_imfp_eV=Ef_imfp_eV,
        imfp_table=imfp_table,
    )

    lambda_plasmon_A = _rt_mfp_plasmon(
        E_keV,
        rho=rho,
        AW=AW,
        Na=Na,
        r_Bohr_cm=r_Bohr_cm,
        E_plasmon_eV=E_plasmon_eV,
        z_factor=z_factor,
    )

    if lambda_total_A <= 0.0 or not math.isfinite(lambda_total_A):
        return LARGE_MFP_A

    if lambda_plasmon_A <= 0.0 or not math.isfinite(lambda_plasmon_A):
        return LARGE_MFP_A

    rate_total = 1.0 / lambda_total_A
    rate_plasmon = 1.0 / lambda_plasmon_A

    if rate_total <= rate_plasmon:
        return LARGE_MFP_A

    return 1.0 / (rate_total - rate_plasmon)


def _rt_mfp_components(
    E_keV: float,
    *,
    Z: float,
    rho: float,
    AW: float,
    Na: float,
    Ef_imfp_eV: float,
    imfp_table: List[Tuple[float, float]],
    r_Bohr_cm: float,
    E_plasmon_eV: float,
    z_factor: float,
) -> Optional[RaytraceMFP]:
    """
    Compute all mean-free-path components and the combined transport MFP.

    Returns None when the combined scattering rate is invalid.
    """
    E_safe = max(float(E_keV), RAYTRACE_EPS_KEV)

    lambda_elastic_A = _rt_mfp_elastic(
        E_safe,
        Z=Z,
        rho=rho,
        AW=AW,
        Na=Na,
    )

    lambda_plasmon_A = _rt_mfp_plasmon(
        E_safe,
        rho=rho,
        AW=AW,
        Na=Na,
        r_Bohr_cm=r_Bohr_cm,
        E_plasmon_eV=E_plasmon_eV,
        z_factor=z_factor,
    )

    lambda_residual_A = _rt_mfp_residual_from_total_plasmon(
        E_safe,
        Ef_imfp_eV=Ef_imfp_eV,
        imfp_table=imfp_table,
        rho=rho,
        AW=AW,
        Na=Na,
        r_Bohr_cm=r_Bohr_cm,
        E_plasmon_eV=E_plasmon_eV,
        z_factor=z_factor,
    )

    lambda_total_inelastic_A = _rt_mfp_total_experimental(
        E_safe,
        Ef_imfp_eV=Ef_imfp_eV,
        imfp_table=imfp_table,
    )

    inverse_total_A = (
        (1.0 / lambda_elastic_A)
        + (1.0 / lambda_plasmon_A)
        + (1.0 / lambda_residual_A)
    )

    if inverse_total_A <= 0.0 or not math.isfinite(inverse_total_A):
        return None

    lambda_total_A = 1.0 / inverse_total_A

    return RaytraceMFP(
        elastic_A=lambda_elastic_A,
        plasmon_A=lambda_plasmon_A,
        residual_A=lambda_residual_A,
        total_inelastic_A=lambda_total_inelastic_A,
        total_A=lambda_total_A,
    )


def _rt_accumulate_mfp_stats(stats: RaytraceStats, mfp: RaytraceMFP) -> None:
    """Accumulate MFP diagnostics."""
    stats.mfp_el_sum += mfp.elastic_A
    stats.mfp_p_sum += mfp.plasmon_A
    stats.mfp_res_sum += mfp.residual_A
    stats.mfp_totinel_sum += mfp.total_inelastic_A
    stats.mfp_T_sum += mfp.total_A
    stats.mfp_samples += 1


def _rt_sample_step_length_A(
    mean_free_path_A: float,
    rng: np.random.Generator,
) -> float:
    """Sample an exponentially distributed transport step length [Angstrom]."""
    random_number = max(float(rng.uniform(0.0, 1.0)), 1.0e-15)

    return -mean_free_path_A * math.log(random_number)


def _rt_advance_position(
    x: float,
    y: float,
    z: float,
    theta: float,
    psi: float,
    step_A: float,
) -> Tuple[float, float, float]:
    """Advance position by step_A along the direction given by theta and psi."""
    x_new = x + step_A * math.sin(theta) * math.cos(psi)
    y_new = y + step_A * math.sin(theta) * math.sin(psi)
    z_new = z + step_A * math.cos(theta)

    return x_new, y_new, z_new


def _rt_rotate_direction(
    theta: float,
    psi: float,
    theta_local: float,
    psi_local: float,
) -> Tuple[float, float]:
    """
    Rotate a local scattering direction into the global angular frame.

    This preserves the angular transformation used by the original ray tracer.
    """
    theta_new = _rt_safe_acos(
        math.cos(theta) * math.cos(theta_local)
        + math.sin(theta) * math.sin(theta_local) * math.cos(psi_local)
    )

    sin_theta_new = math.sin(theta_new)

    if abs(sin_theta_new) < 1.0e-15:
        psi_new = psi
    else:
        arg_psi = (
            math.sin(theta_local)
            * math.sin(psi_local)
            / sin_theta_new
        )
        psi_new = _rt_safe_asin(arg_psi) + psi

    return theta_new, psi_new


def _rt_surface_barrier_decision_new(
    *,
    E_inside_keV: float,
    theta: float,
    phi_eV: float,
    rng: np.random.Generator,
) -> Tuple[bool, float]:
    """
    Decide whether an electron transmits through the surface barrier.

    This newer surface model uses the normal component of the kinetic energy
    and a simple quantum-mechanical reflection coefficient.
    """
    E_inside_eV = 1000.0 * float(E_inside_keV)

    if E_inside_eV <= phi_eV:
        return False, 0.0

    # Outward surface normal is -z. Thus mu_out > 0 means motion toward vacuum.
    mu_out = -math.cos(theta)
    if mu_out <= 0.0:
        return False, 0.0

    E_perp_in_eV = E_inside_eV * (mu_out ** 2)
    if E_perp_in_eV <= phi_eV:
        return False, 0.0

    E_perp_out_eV = E_perp_in_eV - phi_eV
    if E_perp_out_eV <= 0.0:
        return False, 0.0

    k_perp = math.sqrt(E_perp_in_eV)
    q_perp = math.sqrt(E_perp_out_eV)

    denominator = k_perp + q_perp
    if denominator <= 0.0:
        return False, 0.0

    reflection_probability = ((k_perp - q_perp) / denominator) ** 2
    reflection_probability = clamp(reflection_probability, 0.0, 1.0)

    if float(rng.uniform(0.0, 1.0)) < reflection_probability:
        return False, 0.0

    E_vacuum_eV = E_inside_eV - phi_eV

    if E_vacuum_eV <= 0.0:
        return False, 0.0

    return True, E_vacuum_eV


def _rt_sample_isotropic_direction(
    rng: np.random.Generator,
) -> Tuple[float, float]:
    """Sample an isotropic 3D direction as polar and azimuthal angles [rad]."""
    mu = float(rng.uniform(-1.0, 1.0))
    theta = math.acos(clamp(mu, -1.0, 1.0))
    psi = 2.0 * math.pi * float(rng.uniform(0.0, 1.0))

    return theta, psi


def _rt_sample_plasmon_loss_eV(
    E_available_keV: float,
    *,
    E_plasmon_eV: float,
    sigma_eV: float,
    use_broadening: bool,
    rng: np.random.Generator,
) -> float:
    """
    Sample plasmon energy loss.

    The sampled loss is truncated to the physical interval

        0 < dE < E_available.
    """
    E_available_eV = max(float(E_available_keV) * 1000.0, 0.0)

    if E_available_eV <= 0.0:
        return 0.0

    if (not use_broadening) or sigma_eV <= 0.0:
        return min(E_plasmon_eV, E_available_eV)

    for _ in range(200):
        dE_eV = float(rng.normal(loc=E_plasmon_eV, scale=sigma_eV))

        if 0.0 < dE_eV < E_available_eV:
            return dE_eV

    return min(E_plasmon_eV, E_available_eV)


def _rt_elastic_scatter(
    E_keV: float,
    x: float,
    y: float,
    zpos: float,
    theta: float,
    psi: float,
    *,
    Z: float,
    rho: float,
    AW: float,
    Na: float,
    Ef_imfp_eV: float,
    imfp_table: List[Tuple[float, float]],
    r_Bohr_cm: float,
    E_plasmon_eV: float,
    z_factor: float,
    a1: float,
    b1: float,
    c1: float,
    d1: float,
    e_param: float,
    a2: float,
    b2: float,
    c2: float,
    d2: float,
    rng: np.random.Generator,
) -> Node:
    """Perform one elastic scattering step and return the resulting node."""
    E_safe = max(float(E_keV), RAYTRACE_EPS_KEV)

    mfp = _rt_mfp_components(
        E_safe,
        Z=Z,
        rho=rho,
        AW=AW,
        Na=Na,
        Ef_imfp_eV=Ef_imfp_eV,
        imfp_table=imfp_table,
        r_Bohr_cm=r_Bohr_cm,
        E_plasmon_eV=E_plasmon_eV,
        z_factor=z_factor,
    )

    if mfp is None:
        return Node(E_safe, x, y, zpos, theta, psi, 0.0)

    steplength_A = _rt_sample_step_length_A(mfp.total_A, rng)

    logE = math.log10(max(E_safe, 1.0e-30))
    logE = clamp(logE, -30.0, 30.0)

    denom_pow = e_param ** logE
    if (not math.isfinite(denom_pow)) or denom_pow <= 1.0e-300:
        denom_pow = 1.0e-300

    exponent = a1 + b1 * logE + c1 * (logE ** 2) + d1 / denom_pow
    exponent = clamp(exponent, -300.0, 300.0)
    alpha = 10.0 ** exponent

    E_for_logs = max(E_safe, 1.0e-30)
    beta_star = (
        a2
        + b2 * _rt_safe_sqrt(E_for_logs) * math.log(E_for_logs)
        + c2 * math.log(E_for_logs) / E_for_logs
        + d2 / E_for_logs
    )

    beta = 1.0 if beta_star > 1.0 else beta_star
    beta = max(beta, 1.0e-6)

    R2 = float(rng.uniform(0.0, 1.0))

    c180b = math.cos(math.radians(180.0 ** beta))
    denominator = c180b - 1.0 - 2.0 * alpha

    if abs(denominator) < 1.0e-15:
        denominator = -1.0e-15

    R_max = (c180b + alpha * c180b - 1.0 - alpha) / denominator
    R_max = max(R_max, 0.0)

    R_star = R2 * R_max

    arg = 1.0 - (2.0 * alpha * R_star) / max(
        1.0 + alpha - R_star,
        1.0e-15,
    )

    theta_tmp = _rt_safe_acos(arg)
    theta_PE = math.radians(math.degrees(theta_tmp) ** (1.0 / beta))

    R3 = float(rng.uniform(0.0, 1.0))
    psi_PE = 2.0 * math.pi * R3

    theta_new, psi_new = _rt_rotate_direction(theta, psi, theta_PE, psi_PE)

    x_new, y_new, z_new = _rt_advance_position(
        x,
        y,
        zpos,
        theta_new,
        psi_new,
        steplength_A,
    )

    return Node(E_safe, x_new, y_new, z_new, theta_new, psi_new, steplength_A)


def _rt_plasmon_excitation(
    E_keV: float,
    x: float,
    y: float,
    zpos: float,
    theta: float,
    psi: float,
    *,
    Z: float,
    rho: float,
    AW: float,
    Na: float,
    Ef_imfp_eV: float,
    imfp_table: List[Tuple[float, float]],
    r_Bohr_cm: float,
    E_plasmon_eV: float,
    z_factor: float,
    rng: np.random.Generator,
) -> Tuple[Node, float]:
    """
    Propagate the primary electron after a plasmon excitation.

    Returns
    -------
    tuple[Node, float]
        The propagated primary electron and the sampled plasmon loss [eV].
    """
    dE_plasmon_eV = _rt_sample_plasmon_loss_eV(
        E_available_keV=E_keV,
        E_plasmon_eV=E_plasmon_eV,
        sigma_eV=PLASMON_SIGMA_EV,
        use_broadening=USE_BROADENED_PLASMON_LOSS,
        rng=rng,
    )

    E_new_keV = float(E_keV) - dE_plasmon_eV / 1000.0
    ENERGY_LOSSES_eV.append(dE_plasmon_eV)

    if E_new_keV <= RAYTRACE_EPS_KEV:
        return (
            Node(max(E_new_keV, 0.0), x, y, zpos, theta, psi, 0.0),
            dE_plasmon_eV,
        )

    mfp = _rt_mfp_components(
        E_new_keV,
        Z=Z,
        rho=rho,
        AW=AW,
        Na=Na,
        Ef_imfp_eV=Ef_imfp_eV,
        imfp_table=imfp_table,
        r_Bohr_cm=r_Bohr_cm,
        E_plasmon_eV=E_plasmon_eV,
        z_factor=z_factor,
    )

    if mfp is None:
        return Node(E_new_keV, x, y, zpos, theta, psi, 0.0), dE_plasmon_eV

    steplength_A = _rt_sample_step_length_A(mfp.total_A, rng)

    x_new, y_new, z_new = _rt_advance_position(
        x,
        y,
        zpos,
        theta,
        psi,
        steplength_A,
    )

    return (
        Node(E_new_keV, x_new, y_new, z_new, theta, psi, steplength_A),
        dE_plasmon_eV,
    )


def _rt_sample_occupied_metal_electron_eV(
    Ef_eV: float,
    T_K: float,
    rng: np.random.Generator,
) -> float:
    """
    Sample an occupied electron energy relative to the Fermi level [eV].
    """
    if Ef_eV <= 0.0:
        return 0.0

    if T_K <= 0.0:
        u = float(rng.uniform(0.0, 1.0))
        energy_abs_eV = Ef_eV * (u ** (2.0 / 3.0))
        return -(Ef_eV - energy_abs_eV)

    beta = 1.0 / (KB_EV * T_K)

    for _ in range(10000):
        u = float(rng.uniform(0.0, 1.0))
        energy_abs_eV = Ef_eV * (u ** (2.0 / 3.0))
        Ei_eV = -(Ef_eV - energy_abs_eV)

        f_occ = 1.0 / (1.0 + math.exp(Ei_eV * beta))

        if float(rng.uniform(0.0, 1.0)) < f_occ:
            return Ei_eV

    return -0.5 * Ef_eV


def _rt_sample_residual_dE_bridge_eV(
    E_primary_eV: float,
    Ef_eV: float,
    phi_eV: float,
    rng: np.random.Generator,
) -> float:
    """
    Sample residual inelastic energy loss using the bridge distribution.
    """
    E_primary_eV = max(float(E_primary_eV), 0.0)

    if E_primary_eV <= 0.0:
        return 0.0

    R_s = float(rng.uniform(0.0, 1.0))

    denominator_A = E_primary_eV - Ef_eV - phi_eV
    if abs(denominator_A) < 1.0e-18:
        A = 0.0
    else:
        A = (E_primary_eV - Ef_eV) / denominator_A

    denominator = R_s - A
    if abs(denominator) < 1.0e-18:
        dE_eV = min(0.5 * E_primary_eV, E_primary_eV)
    else:
        dE_eV = (R_s * Ef_eV - A * (Ef_eV + phi_eV)) / denominator

    if not math.isfinite(dE_eV):
        return 0.0

    return clamp(dE_eV, 0.0, E_primary_eV)


def _rt_propagate_child_after_event(
    E_after_keV: float,
    x: float,
    y: float,
    zpos: float,
    theta_new: float,
    psi_new: float,
    *,
    Z: float,
    rho: float,
    AW: float,
    Na: float,
    Ef_imfp_eV: float,
    imfp_table: List[Tuple[float, float]],
    r_Bohr_cm: float,
    E_plasmon_eV: float,
    z_factor: float,
    rng: np.random.Generator,
) -> Node:
    """
    Propagate a newly generated electron to its next scattering event.
    """
    if E_after_keV <= RAYTRACE_EPS_KEV:
        return Node(max(E_after_keV, 0.0), x, y, zpos, theta_new, psi_new, 0.0)

    mfp = _rt_mfp_components(
        E_after_keV,
        Z=Z,
        rho=rho,
        AW=AW,
        Na=Na,
        Ef_imfp_eV=Ef_imfp_eV,
        imfp_table=imfp_table,
        r_Bohr_cm=r_Bohr_cm,
        E_plasmon_eV=E_plasmon_eV,
        z_factor=z_factor,
    )

    if mfp is None:
        return Node(E_after_keV, x, y, zpos, theta_new, psi_new, 0.0)

    steplength_A = _rt_sample_step_length_A(mfp.total_A, rng)

    x_new, y_new, z_new = _rt_advance_position(
        x,
        y,
        zpos,
        theta_new,
        psi_new,
        steplength_A,
    )

    return Node(E_after_keV, x_new, y_new, z_new, theta_new, psi_new, steplength_A)


def _rt_generate_plasmon_decay_secondary(
    x: float,
    y: float,
    zpos: float,
    *,
    Ef_eV: float,
    T_K: float,
    plasmon_loss_eV: float,
    Z: float,
    rho: float,
    AW: float,
    Na: float,
    Ef_imfp_eV: float,
    imfp_table: List[Tuple[float, float]],
    r_Bohr_cm: float,
    E_plasmon_eV: float,
    z_factor: float,
    rng: np.random.Generator,
) -> Optional[Node]:
    """
    Generate and propagate a plasmon-decay secondary electron.

    The secondary energy is

        E_secondary = dE_plasmon - |E_initial|

    where E_initial is sampled from the occupied electron distribution.
    """
    Ei_eV = _rt_sample_occupied_metal_electron_eV(
        Ef_eV=float(Ef_eV),
        T_K=float(T_K),
        rng=rng,
    )

    E_secondary_eV = float(plasmon_loss_eV) - abs(Ei_eV)

    if E_secondary_eV <= 0.0 or not math.isfinite(E_secondary_eV):
        return None

    theta_new, psi_new = _rt_sample_isotropic_direction(rng)
    E_after_keV = E_secondary_eV / 1000.0

    return _rt_propagate_child_after_event(
        E_after_keV,
        x,
        y,
        zpos,
        theta_new,
        psi_new,
        Z=Z,
        rho=rho,
        AW=AW,
        Na=Na,
        Ef_imfp_eV=Ef_imfp_eV,
        imfp_table=imfp_table,
        r_Bohr_cm=r_Bohr_cm,
        E_plasmon_eV=E_plasmon_eV,
        z_factor=z_factor,
        rng=rng,
    )


def _rt_generateSE_residual(
    E_keV: float,
    x: float,
    y: float,
    zpos: float,
    theta: float,
    psi: float,
    *,
    Ef_eV: float,
    T_K: float,
    phi_eV: float,
    Z: float,
    rho: float,
    AW: float,
    Na: float,
    Ef_imfp_eV: float,
    imfp_table: List[Tuple[float, float]],
    r_Bohr_cm: float,
    E_plasmon_eV: float,
    z_factor: float,
    isGenerateLeft: bool,
    rng: np.random.Generator,
) -> Node:
    """
    Generate one branch of a residual inelastic event.

    ``isGenerateLeft=True`` returns the scattered primary branch.
    ``isGenerateLeft=False`` returns the secondary-electron branch.
    """
    E_primary_eV = max(float(E_keV) * 1000.0, 0.0)

    if E_primary_eV <= 0.0:
        return Node(0.0, x, y, zpos, theta, psi, 0.0)

    Ei_eV = 0.0
    dE_eV = 0.0
    E_secondary_eV = -1.0
    E_primary_after_eV = -1.0

    accepted = False

    for _ in range(200):
        Ei_eV = _rt_sample_occupied_metal_electron_eV(
            Ef_eV=float(Ef_eV),
            T_K=float(T_K),
            rng=rng,
        )

        dE_eV = _rt_sample_residual_dE_bridge_eV(
            E_primary_eV=E_primary_eV,
            Ef_eV=float(Ef_eV),
            phi_eV=float(phi_eV),
            rng=rng,
        )

        if dE_eV <= abs(Ei_eV):
            continue

        E_secondary_eV = dE_eV - abs(Ei_eV)
        E_primary_after_eV = E_primary_eV - dE_eV

        if E_secondary_eV < 0.0:
            continue

        if E_primary_after_eV < 0.0:
            continue

        accepted = True
        break

    if not accepted:
        return Node(0.0, x, y, zpos, theta, psi, 0.0)

    ENERGY_LOSSES_eV.append(float(dE_eV))

    frac = dE_eV / max(E_primary_eV, 1.0e-15)
    frac = _rt_clamp(frac, 0.0, 1.0)

    val = _rt_safe_sqrt(frac)
    val = _rt_clamp(val, 0.0, 1.0)

    if float(rng.uniform(-1.0, 1.0)) >= 0.0:
        theta_PE = _rt_safe_asin(val)
    else:
        theta_PE = math.pi - _rt_safe_asin(val)

    psi_PE = 2.0 * math.pi * float(rng.uniform(0.0, 1.0))

    if isGenerateLeft:
        E_after_keV = E_primary_after_eV / 1000.0

        theta_new, psi_new = _rt_rotate_direction(
            theta,
            psi,
            theta_PE,
            psi_PE,
        )

        return _rt_propagate_child_after_event(
            E_after_keV,
            x,
            y,
            zpos,
            theta_new,
            psi_new,
            Z=Z,
            rho=rho,
            AW=AW,
            Na=Na,
            Ef_imfp_eV=Ef_imfp_eV,
            imfp_table=imfp_table,
            r_Bohr_cm=r_Bohr_cm,
            E_plasmon_eV=E_plasmon_eV,
            z_factor=z_factor,
            rng=rng,
        )

    E_after_keV = E_secondary_eV / 1000.0

    theta_SE = _rt_safe_asin(_rt_clamp(math.cos(theta_PE), -1.0, 1.0))
    psi_SE = math.pi + psi_PE

    theta_new, psi_new = _rt_rotate_direction(
        theta,
        psi,
        theta_SE,
        psi_SE,
    )

    return _rt_propagate_child_after_event(
        E_after_keV,
        x,
        y,
        zpos,
        theta_new,
        psi_new,
        Z=Z,
        rho=rho,
        AW=AW,
        Na=Na,
        Ef_imfp_eV=Ef_imfp_eV,
        imfp_table=imfp_table,
        r_Bohr_cm=r_Bohr_cm,
        E_plasmon_eV=E_plasmon_eV,
        z_factor=z_factor,
        rng=rng,
    )


def _rt_buildTree(
    root: Node,
    height: int,
    *,
    stats: RaytraceStats,
    emitted_energies_eV: List[float],
    emitted_angles_deg: List[float],
    Z: float,
    rho: float,
    AW: float,
    Na: float,
    Ef_imfp_eV: float,
    imfp_table: List[Tuple[float, float]],
    phi_eV: float,
    E_plasmon_eV: float,
    z_factor: float,
    transport_T_K: float,
    rng: np.random.Generator,
    a1: float,
    b1: float,
    c1: float,
    d1: float,
    e_param: float,
    a2: float,
    b2: float,
    c2: float,
    d2: float,
    barrier_keV: float,
) -> None:
    """
    Recursively propagate an electron through elastic and inelastic events.

    The recursion terminates when the electron is emitted, thermalized, below
    threshold, or the maximum tree height is reached.
    """
    stats.n_nodes_visited += 1

    if root.E <= phi_eV / 1000.0:
        stats.n_terminated_low_energy += 1
        return

    if height <= 0:
        stats.n_height_stop += 1
        return

    # Surface crossing / emission check.
    if USE_OLD_SURFACE_CRITERION:
        if root.E <= barrier_keV:
            stats.n_terminated_barrier += 1
            return

        if root.z < 0.0:
            stats.n_emitted += 1
            emitted_energies_eV.append(max(float(root.E * 1000.0 - phi_eV), 0.0))
            emitted_angles_deg.append(signed_emission_angle_deg(root.theta, root.psi))
            return

    else:
        if root.z < 0.0:
            emitted, E_vac_eV = _rt_surface_barrier_decision_new(
                E_inside_keV=root.E,
                theta=root.theta,
                phi_eV=phi_eV,
                rng=rng,
            )

            if emitted:
                stats.n_emitted += 1
                emitted_energies_eV.append(float(E_vac_eV))
                emitted_angles_deg.append(signed_emission_angle_deg(root.theta, root.psi))
                return

            if THERMALIZE_ON_SURFACE_REFLECTION:
                stats.n_reflected_thermalized += 1
                return

            # Specular reflection at the surface.
            root.z = 0.0
            root.theta = math.pi - root.theta

    if root.E <= RAYTRACE_EPS_KEV:
        stats.n_terminated_low_energy += 1
        return

    mfp = _rt_mfp_components(
        root.E,
        Z=Z,
        rho=rho,
        AW=AW,
        Na=Na,
        Ef_imfp_eV=Ef_imfp_eV,
        imfp_table=imfp_table,
        r_Bohr_cm=R_BOHR_CM,
        E_plasmon_eV=E_plasmon_eV,
        z_factor=z_factor,
    )

    if mfp is None:
        return

    _rt_accumulate_mfp_stats(stats, mfp)

    total_rate = 1.0 / mfp.total_A
    elastic_probability = mfp.total_A / mfp.elastic_A if mfp.elastic_A > 0.0 else 0.0
    plasmon_probability_limit = (
        (1.0 / mfp.elastic_A + 1.0 / mfp.plasmon_A) / total_rate
        if total_rate > 0.0
        else 0.0
    )

    scatter_sample = float(rng.uniform(0.0, 1.0))

    # Elastic event.
    if scatter_sample <= elastic_probability:
        stats.n_elastic_events += 1

        next_node = _rt_elastic_scatter(
            root.E,
            root.x,
            root.y,
            root.z,
            root.theta,
            root.psi,
            Z=Z,
            rho=rho,
            AW=AW,
            Na=Na,
            Ef_imfp_eV=Ef_imfp_eV,
            imfp_table=imfp_table,
            r_Bohr_cm=R_BOHR_CM,
            E_plasmon_eV=E_plasmon_eV,
            z_factor=z_factor,
            a1=a1,
            b1=b1,
            c1=c1,
            d1=d1,
            e_param=e_param,
            a2=a2,
            b2=b2,
            c2=c2,
            d2=d2,
            rng=rng,
        )

        _rt_buildTree(
            next_node,
            height - 1,
            stats=stats,
            emitted_energies_eV=emitted_energies_eV,
            emitted_angles_deg=emitted_angles_deg,
            Z=Z,
            rho=rho,
            AW=AW,
            Na=Na,
            Ef_imfp_eV=Ef_imfp_eV,
            imfp_table=imfp_table,
            phi_eV=phi_eV,
            E_plasmon_eV=E_plasmon_eV,
            z_factor=z_factor,
            transport_T_K=transport_T_K,
            rng=rng,
            a1=a1,
            b1=b1,
            c1=c1,
            d1=d1,
            e_param=e_param,
            a2=a2,
            b2=b2,
            c2=c2,
            d2=d2,
            barrier_keV=barrier_keV,
        )
        return

    # Plasmon event.
    if scatter_sample < plasmon_probability_limit:
        stats.n_plasmon_events += 1

        primary_after_plasmon, dE_plasmon_eV = _rt_plasmon_excitation(
            root.E,
            root.x,
            root.y,
            root.z,
            root.theta,
            root.psi,
            Z=Z,
            rho=rho,
            AW=AW,
            Na=Na,
            Ef_imfp_eV=Ef_imfp_eV,
            imfp_table=imfp_table,
            r_Bohr_cm=R_BOHR_CM,
            E_plasmon_eV=E_plasmon_eV,
            z_factor=z_factor,
            rng=rng,
        )

        decay_secondary = None

        if ENABLE_PLASMON_DECAY_SECONDARY:
            decay_secondary = _rt_generate_plasmon_decay_secondary(
                primary_after_plasmon.x,
                primary_after_plasmon.y,
                primary_after_plasmon.z,
                Ef_eV=Ef_imfp_eV,
                T_K=transport_T_K,
                plasmon_loss_eV=dE_plasmon_eV,
                Z=Z,
                rho=rho,
                AW=AW,
                Na=Na,
                Ef_imfp_eV=Ef_imfp_eV,
                imfp_table=imfp_table,
                r_Bohr_cm=R_BOHR_CM,
                E_plasmon_eV=E_plasmon_eV,
                z_factor=z_factor,
                rng=rng,
            )

            if decay_secondary is not None:
                stats.n_plasmon_decay_generated += 1

        _rt_buildTree(
            primary_after_plasmon,
            height - 1,
            stats=stats,
            emitted_energies_eV=emitted_energies_eV,
            emitted_angles_deg=emitted_angles_deg,
            Z=Z,
            rho=rho,
            AW=AW,
            Na=Na,
            Ef_imfp_eV=Ef_imfp_eV,
            imfp_table=imfp_table,
            phi_eV=phi_eV,
            E_plasmon_eV=E_plasmon_eV,
            z_factor=z_factor,
            transport_T_K=transport_T_K,
            rng=rng,
            a1=a1,
            b1=b1,
            c1=c1,
            d1=d1,
            e_param=e_param,
            a2=a2,
            b2=b2,
            c2=c2,
            d2=d2,
            barrier_keV=barrier_keV,
        )

        if decay_secondary is not None:
            _rt_buildTree(
                decay_secondary,
                height - 1,
                stats=stats,
                emitted_energies_eV=emitted_energies_eV,
                emitted_angles_deg=emitted_angles_deg,
                Z=Z,
                rho=rho,
                AW=AW,
                Na=Na,
                Ef_imfp_eV=Ef_imfp_eV,
                imfp_table=imfp_table,
                phi_eV=phi_eV,
                E_plasmon_eV=E_plasmon_eV,
                z_factor=z_factor,
                transport_T_K=transport_T_K,
                rng=rng,
                a1=a1,
                b1=b1,
                c1=c1,
                d1=d1,
                e_param=e_param,
                a2=a2,
                b2=b2,
                c2=c2,
                d2=d2,
                barrier_keV=barrier_keV,
            )

        return

    # Residual inelastic event.
    stats.n_residual_events += 1
    stats.n_residual_branches += 2

    left = _rt_generateSE_residual(
        root.E,
        root.x,
        root.y,
        root.z,
        root.theta,
        root.psi,
        Ef_eV=Ef_imfp_eV,
        T_K=transport_T_K,
        phi_eV=phi_eV,
        Z=Z,
        rho=rho,
        AW=AW,
        Na=Na,
        Ef_imfp_eV=Ef_imfp_eV,
        imfp_table=imfp_table,
        r_Bohr_cm=R_BOHR_CM,
        E_plasmon_eV=E_plasmon_eV,
        z_factor=z_factor,
        isGenerateLeft=True,
        rng=rng,
    )

    right = _rt_generateSE_residual(
        root.E,
        root.x,
        root.y,
        root.z,
        root.theta,
        root.psi,
        Ef_eV=Ef_imfp_eV,
        T_K=transport_T_K,
        phi_eV=phi_eV,
        Z=Z,
        rho=rho,
        AW=AW,
        Na=Na,
        Ef_imfp_eV=Ef_imfp_eV,
        imfp_table=imfp_table,
        r_Bohr_cm=R_BOHR_CM,
        E_plasmon_eV=E_plasmon_eV,
        z_factor=z_factor,
        isGenerateLeft=False,
        rng=rng,
    )

    for child in (left, right):
        _rt_buildTree(
            child,
            height - 1,
            stats=stats,
            emitted_energies_eV=emitted_energies_eV,
            emitted_angles_deg=emitted_angles_deg,
            Z=Z,
            rho=rho,
            AW=AW,
            Na=Na,
            Ef_imfp_eV=Ef_imfp_eV,
            imfp_table=imfp_table,
            phi_eV=phi_eV,
            E_plasmon_eV=E_plasmon_eV,
            z_factor=z_factor,
            transport_T_K=transport_T_K,
            rng=rng,
            a1=a1,
            b1=b1,
            c1=c1,
            d1=d1,
            e_param=e_param,
            a2=a2,
            b2=b2,
            c2=c2,
            d2=d2,
            barrier_keV=barrier_keV,
        )


def raytrace_emission_yield(
    electrons: Iterable[Dict[str, Any]],
    *,
    n_incident_ions: int,
    rng_seed: int,
    max_tree_height: int,
    Z: float,
    rho_g_cm3: float,
    AW_g_mol: float,
    n_atoms_cm3: float,
    Ef_imfp_eV: float,
    imfp_table: List[Tuple[float, float]],
    phi_eV: float,
    E_plasmon_eV: float,
    z_factor: float,
    transport_T_K: float,
    a1: float,
    b1: float,
    c1: float,
    d1: float,
    e_param: float,
    a2: float,
    b2: float,
    c2: float,
    d2: float,
) -> Tuple[float, int, RaytraceStats, List[float], List[float], float, float, float]:
    """
    Transport excited electrons and compute the emitted-electron yield.

    Parameters
    ----------
    electrons:
        Iterable of excited-electron dictionaries. Each dictionary must contain
        at least ``Efinal_eV`` and ``x_A``.
    n_incident_ions:
        Number of incident ions used to normalize the emission yield.
    rng_seed:
        Seed for the NumPy random-number generator.
    max_tree_height:
        Maximum recursive scattering tree depth.
    Z, rho_g_cm3, AW_g_mol, n_atoms_cm3:
        Target material parameters. ``n_atoms_cm3`` is retained for API
        compatibility but the raytracer currently uses ``NA``, ``rho_g_cm3``,
        and ``AW_g_mol`` in the MFP expressions.
    Ef_imfp_eV:
        Fermi energy / IMFP reference energy [eV].
    imfp_table:
        Tabulated total inelastic MFP.
    phi_eV:
        Work function / surface barrier [eV].
    E_plasmon_eV:
        Plasmon energy [eV].
    z_factor:
        Plasmon cross-section prefactor.
    transport_T_K:
        Target temperature used in transport secondary sampling [K].
    a1, b1, c1, d1, e_param, a2, b2, c2, d2:
        Elastic angular-scattering fit parameters.

    Returns
    -------
    tuple
        ``(yield_per_ion, emitted_total, stats, emitted_energies_eV,
        emitted_angles_deg, Ef_imfp_eV, E_plasmon_eV, barrier_keV)``.
    """
    del n_atoms_cm3

    rng = np.random.default_rng(int(rng_seed))

    barrier_keV = float(phi_eV) / 1000.0

    stats = RaytraceStats()
    emitted_energies_eV: List[float] = []
    emitted_angles_deg: List[float] = []
    emitted_total = 0

    for electron in electrons:
        try:
            Efinal_eV = float(electron["Efinal_eV"])
            theta_deg = float(electron.get("theta_final_deg", 0.0))
            depth_A = float(electron["x_A"])
        except (KeyError, TypeError, ValueError):
            continue

        E_keV = Efinal_eV / 1000.0

        if (not math.isfinite(E_keV)) or E_keV <= 0.0:
            continue

        if not math.isfinite(depth_A):
            continue

        if not math.isfinite(theta_deg):
            theta_deg = 0.0

        theta = math.radians(theta_deg)
        psi = 2.0 * math.pi * float(rng.uniform(0.0, 1.0))

        x0 = 0.0
        y0 = 0.0
        z0 = float(depth_A)

        mfp = _rt_mfp_components(
            E_keV,
            Z=Z,
            rho=rho_g_cm3,
            AW=AW_g_mol,
            Na=NA,
            Ef_imfp_eV=Ef_imfp_eV,
            imfp_table=imfp_table,
            r_Bohr_cm=R_BOHR_CM,
            E_plasmon_eV=E_plasmon_eV,
            z_factor=z_factor,
        )

        if mfp is None:
            continue

        _rt_accumulate_mfp_stats(stats, mfp)

        steplength_A = _rt_sample_step_length_A(mfp.total_A, rng)

        x, y, z = _rt_advance_position(
            x0,
            y0,
            z0,
            theta,
            psi,
            steplength_A,
        )

        root = Node(E_keV, x, y, z, theta, psi, steplength_A)

        emitted_before = stats.n_emitted

        _rt_buildTree(
            root,
            int(max_tree_height),
            stats=stats,
            emitted_energies_eV=emitted_energies_eV,
            emitted_angles_deg=emitted_angles_deg,
            Z=float(Z),
            rho=float(rho_g_cm3),
            AW=float(AW_g_mol),
            Na=float(NA),
            Ef_imfp_eV=float(Ef_imfp_eV),
            imfp_table=imfp_table,
            phi_eV=float(phi_eV),
            E_plasmon_eV=float(E_plasmon_eV),
            z_factor=float(z_factor),
            transport_T_K=float(transport_T_K),
            rng=rng,
            a1=a1,
            b1=b1,
            c1=c1,
            d1=d1,
            e_param=e_param,
            a2=a2,
            b2=b2,
            c2=c2,
            d2=d2,
            barrier_keV=float(barrier_keV),
        )

        emitted_after = stats.n_emitted
        emitted_total += emitted_after - emitted_before

    n_incident = max(int(n_incident_ions), 1)
    yield_per_ion = float(emitted_total) / float(n_incident)

    return (
        yield_per_ion,
        int(emitted_total),
        stats,
        emitted_energies_eV,
        emitted_angles_deg,
        float(Ef_imfp_eV),
        float(E_plasmon_eV),
        float(barrier_keV),
    )

# ============================================================
# POTENTIAL EMISSION
# ============================================================
# This section implements a simple Auger-neutralization potential-emission
# model. Energies are expressed in eV unless otherwise stated.

HBAR_EV_S = 6.582e-16
M_E_KG = 9.1093e-31


def pe_generate_energy(Ef_eV: float, rng: Optional[random.Random] = None) -> float:
    """
    Sample an occupied electron energy measured downward from the Fermi level.

    The sampling assumes a free-electron-like 3D density of states. The returned
    value is positive and lies between 0 and Ef_eV.

    Parameters
    ----------
    Ef_eV:
        Fermi energy [eV].
    rng:
        Optional Python random-number generator. If omitted, the global
        ``random`` module is used to preserve the original behavior.

    Returns
    -------
    float
        Sampled binding-like energy below the Fermi level [eV].
    """
    if Ef_eV <= 0.0:
        return 0.0

    rng = rng or random
    u = rng.random()

    energy_from_band_bottom_eV = Ef_eV * (u ** (2.0 / 3.0))
    energy_below_fermi_eV = Ef_eV - energy_from_band_bottom_eV

    return energy_below_fermi_eV


def _surface_reflection_probability(
    emitted_energy_eV: float,
    wf_eV: float,
) -> float:
    """
    Return the surface reflection probability for a step-like barrier.

    The expression is equivalent to the original k-vector form, but written in
    terms of energy because the common constants cancel in the ratio.
    """
    if emitted_energy_eV <= 0.0 or wf_eV <= 0.0:
        return 1.0

    k_inside = math.sqrt(emitted_energy_eV + wf_eV)
    k_outside = math.sqrt(emitted_energy_eV)

    denominator = k_inside + k_outside
    if denominator <= 0.0:
        return 1.0

    reflection_probability = ((k_inside - k_outside) / denominator) ** 2

    return clamp(reflection_probability, 0.0, 1.0)


def _maximum_escape_angle_deg(
    emitted_energy_eV: float,
    wf_eV: float,
) -> float:
    """
    Return the maximum allowed escape angle relative to the surface normal.

    The criterion is based on the normal component of the electron kinetic
    energy overcoming the surface barrier.
    """
    total_energy_eV = emitted_energy_eV + wf_eV

    if total_energy_eV <= 0.0 or wf_eV <= 0.0:
        return 0.0

    ratio = clamp(wf_eV / total_energy_eV, 0.0, 1.0)
    theta_max_rad = math.acos(math.sqrt(ratio))

    return math.degrees(theta_max_rad)


def Auger_neutralization(
    N: int,
    U_corrected_ion: float,
    *,
    Ef_eV: float,
    wf_eV: float,
    rng: Optional[random.Random] = None,
) -> Tuple[int, List[float], List[float]]:
    """
    Simulate potential electron emission by Auger neutralization.

    Parameters
    ----------
    N:
        Number of ion neutralization events to sample.
    U_corrected_ion:
        Available ion potential energy after work-function correction [eV].
    Ef_eV:
        Fermi energy [eV].
    wf_eV:
        Work function / surface barrier [eV].
    rng:
        Optional Python random-number generator.

    Returns
    -------
    tuple
        ``(N_emitted, emitted_energies_eV, emitted_angles_deg)``.
    """
    rng = rng or random

    N_emitted = 0
    emitted_energies_eV: List[float] = []
    emitted_angles_deg: List[float] = []

    if N <= 0 or U_corrected_ion <= 0.0 or Ef_eV <= 0.0 or wf_eV <= 0.0:
        return N_emitted, emitted_energies_eV, emitted_angles_deg

    for _ in range(int(N)):
        # First occupied electron participating in neutralization.
        # Preserve original behavior: resample until E1 < U_corrected_ion.
        while True:
            E1_eV = pe_generate_energy(Ef_eV, rng=rng)
            if E1_eV < U_corrected_ion:
                break

        # Second occupied electron that receives the Auger energy.
        E2_eV = pe_generate_energy(Ef_eV, rng=rng)

        E_transfer_eV = U_corrected_ion - E1_eV

        if E_transfer_eV < E2_eV + wf_eV:
            continue

        emitted_energy_eV = E_transfer_eV - (E2_eV + wf_eV)
        if emitted_energy_eV <= 0.0:
            continue

        # Signed emission angle relative to the outward surface normal.
        # 0 deg = normal emission.
        # negative/positive values correspond to opposite lateral directions.
        random_angle_deg = rng.uniform(-180.0, 180.0)

        # Keep only trajectories initially directed toward vacuum.
        if random_angle_deg >= 90.0 or random_angle_deg <= -90.0:
            continue

        reflection_probability = _surface_reflection_probability(
            emitted_energy_eV,
            wf_eV,
        )

        theta_max_deg = _maximum_escape_angle_deg(
            emitted_energy_eV,
            wf_eV,
        )

        transmits_surface = rng.random() >= reflection_probability
        angle_can_escape = -theta_max_deg <= random_angle_deg <= theta_max_deg

        if transmits_surface and angle_can_escape:
            N_emitted += 1
            emitted_energies_eV.append(float(emitted_energy_eV))
            emitted_angles_deg.append(float(random_angle_deg))

    return N_emitted, emitted_energies_eV, emitted_angles_deg


def run_potential_emission_yield() -> Tuple[float, List[float], List[float]]:
    """
    Run the potential-emission model for the selected projectile/target case.

    Uses the global configuration values:

        U_ION_EV, WF_EV, EF_EV, POTENTIAL_EMISSION_N

    Returns
    -------
    tuple
        ``(yield_per_ion, emitted_energies_eV, emitted_angles_deg)``.
    """
    U_corrected_ion_eV = float(U_ION_EV) - float(WF_EV)
    N = int(POTENTIAL_EMISSION_N)

    if N <= 0 or U_corrected_ion_eV <= 0.0:
        return 0.0, [], []

    n_emitted, emitted_energies_eV, emitted_angles_deg = Auger_neutralization(
        N,
        U_corrected_ion_eV,
        Ef_eV=float(EF_EV),
        wf_eV=float(WF_EV),
    )

    potential_yield = float(n_emitted) / float(N)

    return potential_yield, emitted_energies_eV, emitted_angles_deg


# ============================================================
# ORCHESTRATION / REPORTING HELPERS
# ============================================================

def collect_electrons(
    stream: Iterable[Dict[str, Any]],
    *,
    max_count: Optional[int],
) -> List[Dict[str, Any]]:
    """
    Collect a finite or unlimited number of electron records from a stream.

    Parameters
    ----------
    stream:
        Iterable of electron dictionaries.
    max_count:
        Maximum number of records to collect. Use None for no cap.

    Returns
    -------
    list[dict]
        Collected electron records.
    """
    electrons: List[Dict[str, Any]] = []

    for electron in stream:
        electrons.append(electron)

        if max_count is not None and len(electrons) >= int(max_count):
            break

    return electrons


def fmt_float(x: float, width: int = 10, prec: int = 6) -> str:
    """
    Format a floating-point value for aligned terminal output.
    """
    if not math.isfinite(x):
        return f"{'nan':>{width}}"

    return f"{x:>{width}.{prec}g}"


def print_yield_table(rows: List[Tuple[str, int, float]]) -> None:
    """
    Print a compact emission-yield summary table.

    Parameters
    ----------
    rows:
        List of ``(process_label, N_excited, yield_per_ion)`` tuples.
    """
    label_width = max(len(row[0]) for row in rows) if rows else 10

    print("\n=== Emission yields by contribution (per incident ion) ===")
    print(f"{'Process':<{label_width}}  {'N_excited':>10}  {'Yield':>12}")
    print(f"{'-' * label_width}  {'-' * 10}  {'-' * 12}")

    for label, n_excited, yield_per_ion in rows:
        print(
            f"{label:<{label_width}}  "
            f"{int(n_excited):>10d}  "
            f"{fmt_float(float(yield_per_ion), width=12, prec=6)}"
        )


def _quick_bca_stats(
    label: str,
    events: List[Dict[str, Any]],
    wf_eV: float,
) -> None:
    """
    Print quick diagnostic statistics for BCA-excited electrons.
    """
    n_events = len(events)

    if n_events == 0:
        print(f"{label}: N=0")
        return

    E2_values = np.array(
        [float(event.get("E2_eV", float("nan"))) for event in events],
        dtype=float,
    )
    E2_values = E2_values[np.isfinite(E2_values)]

    if E2_values.size == 0:
        print(f"{label}: N={n_events} (no finite E2)")
        return

    fraction_above_work_function = float(np.mean(E2_values >= float(wf_eV)))

    print(
        f"{label}: N={n_events}, "
        f"E2[min/mean/max]="
        f"{float(np.min(E2_values)):.6g}/"
        f"{float(np.mean(E2_values)):.6g}/"
        f"{float(np.max(E2_values)):.6g} eV, "
        f"frac(E2>=WF)={fraction_above_work_function:.6g}"
    )


def summarize_firsov_excitation_stats(
    label: str,
    events: List[Dict[str, Any]],
) -> None:
    """
    Print quick diagnostic statistics for Firsov-excited electrons.
    """
    if not events:
        print(f"{label}: N=0")
        return

    depths_A = np.array(
        [float(event.get("x_A", np.nan)) for event in events],
        dtype=float,
    )
    raw_transfers_eV = np.array(
        [float(event.get("Efirsov_raw_eV", np.nan)) for event in events],
        dtype=float,
    )
    effective_transfers_eV = np.array(
        [float(event.get("Efirsov_eff_eV", np.nan)) for event in events],
        dtype=float,
    )

    depths_A = depths_A[np.isfinite(depths_A)]
    raw_transfers_eV = raw_transfers_eV[np.isfinite(raw_transfers_eV)]
    effective_transfers_eV = effective_transfers_eV[
        np.isfinite(effective_transfers_eV)
    ]

    mean_depth_A = float(np.mean(depths_A)) if depths_A.size else float("nan")
    mean_raw_transfer_eV = (
        float(np.mean(raw_transfers_eV))
        if raw_transfers_eV.size
        else float("nan")
    )
    mean_effective_transfer_eV = (
        float(np.mean(effective_transfers_eV))
        if effective_transfers_eV.size
        else float("nan")
    )

    print(
        f"{label}: "
        f"mean depth = {mean_depth_A:.6g} Å, "
        f"mean raw Firsov transfer = {mean_raw_transfer_eV:.6g} eV, "
        f"mean effective Firsov transfer = {mean_effective_transfer_eV:.6g} eV"
    )


def save_firsov_zbl_E2_depth_raw(
    events: List[Dict[str, Any]],
    out_path: Path,
    *,
    label: str,
) -> None:
    """
    Save raw ZBL/Firsov excited-electron energy-depth data.

    Columns
    -------
    E2_eV:
        Excited-electron final energy. For Firsov events in this code,
        E2_eV = Efinal_eV.
    depth_A:
        Excitation depth [Angstrom].
    depth_nm:
        Excitation depth [nm].
    Efirsov_raw_eV:
        Raw Firsov inelastic energy transfer [eV].
    Efirsov_eff_eV:
        Effective absorbed Firsov energy [eV].
    theta_final_deg:
        Final projected electron angle [deg].
    """
    rows: List[List[float]] = []

    for event in events:
        E2_eV = float(event.get("Efinal_eV", float("nan")))
        depth_A = float(event.get("x_A", float("nan")))
        Efirsov_raw_eV = float(event.get("Efirsov_raw_eV", float("nan")))
        Efirsov_eff_eV = float(event.get("Efirsov_eff_eV", float("nan")))
        theta_final_deg = float(event.get("theta_final_deg", float("nan")))

        if not (math.isfinite(E2_eV) and math.isfinite(depth_A)):
            continue

        rows.append(
            [
                E2_eV,
                depth_A,
                depth_A / 10.0,
                Efirsov_raw_eV,
                Efirsov_eff_eV,
                theta_final_deg,
            ]
        )

    output_array = np.asarray(rows, dtype=float)

    if output_array.size == 0:
        output_array = np.empty((0, 6), dtype=float)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    np.savetxt(
        out_path,
        output_array,
        header=(
            "E2_eV depth_A depth_nm "
            "Efirsov_raw_eV Efirsov_eff_eV theta_final_deg"
        ),
        comments="",
    )

    print(f"Saved {label} ZBL/Firsov E2-depth raw data to: {out_path}")
    print(f"Saved N = {output_array.shape[0]} {label} ZBL/Firsov excited electrons")


# ============================================================
# MAIN / ORCHESTRATION
# ============================================================

@dataclass
class RaytraceCaseResult:
    """Compact container for one raytraced electron-emission contribution."""

    yield_per_ion: float
    emitted_count: int
    stats: RaytraceStats
    emitted_energies_eV: List[float]
    emitted_angles_deg: List[float]


def _firsov_seed(seed_base: int, model: str, level: str) -> int:
    """
    Return the deterministic seed used for a Firsov event stream.

    Preserves the original seed pattern:
        TFM LOW/MEAN/HIGH : base + 0, 10, 20
        ZBL LOW/MEAN/HIGH : base + 1, 11, 21
    """
    level_offsets = {
        "LOW": 0,
        "MEAN": 10,
        "HIGH": 20,
    }

    model_offsets = {
        "TFM": 0,
        "ZBL": 1,
    }

    return seed_base + level_offsets[level.upper()] + model_offsets[model.upper()]


def _raytrace_seed_offset(model: str, source: str, level: str) -> int:
    """
    Return the deterministic raytrace seed offset for one contribution.

    Preserves the original offsets:
        BCA projectile : +1
        BCA recoil     : +2
        TFM projectile : +3, +13, +23
        TFM recoil     : +4, +14, +24
        ZBL projectile : +5, +15, +25
        ZBL recoil     : +6, +16, +26
    """
    level_offsets = {
        "LOW": 0,
        "MEAN": 10,
        "HIGH": 20,
    }

    base_offsets = {
        ("TFM", "projectile"): 3,
        ("TFM", "recoil"): 4,
        ("ZBL", "projectile"): 5,
        ("ZBL", "recoil"): 6,
    }

    return base_offsets[(model.upper(), source.lower())] + level_offsets[level.upper()]


def _compute_firsov_absorption_factors(v_proj_cm_s: float) -> Dict[str, float]:
    """
    Compute LOW/MEAN/HIGH Firsov absorption factors for the selected case.
    """
    if USE_MATERIAL_F_DATABASE:
        f_low, f_mean, f_high = interpolate_f_log(TARGET_MATERIAL, v_proj_cm_s)

        return {
            "LOW": float(f_low),
            "MEAN": float(f_mean),
            "HIGH": float(f_high),
        }

    return {
        "LOW": float(F_FIRSOV_ABSORB),
        "MEAN": float(F_FIRSOV_ABSORB),
        "HIGH": float(F_FIRSOV_ABSORB),
    }


def _solve_firsov_thresholds() -> Dict[str, Dict[str, FirsovThresholdResult]]:
    """
    Solve head-on Firsov thresholds for projectile and recoil collisions.
    """
    return {
        "projectile": {
            "TFM": solve_firsov_threshold_b0(
                Ef_target_eV=WF_EV,
                Z1=Z_PROJECTILE,
                Z2=Z_TARGET,
                m1_amu=M_PROJECTILE_AMU,
                m2_amu=M_TARGET_AMU,
                model="TFM",
            ),
            "ZBL": solve_firsov_threshold_b0(
                Ef_target_eV=WF_EV,
                Z1=Z_PROJECTILE,
                Z2=Z_TARGET,
                m1_amu=M_PROJECTILE_AMU,
                m2_amu=M_TARGET_AMU,
                model="ZBL",
            ),
        },
        "recoil": {
            "TFM": solve_firsov_threshold_b0(
                Ef_target_eV=WF_EV,
                Z1=Z_RECOIL,
                Z2=Z_TARGET,
                m1_amu=M_RECOIL_AMU,
                m2_amu=M_TARGET_AMU,
                model="TFM",
            ),
            "ZBL": solve_firsov_threshold_b0(
                Ef_target_eV=WF_EV,
                Z1=Z_RECOIL,
                Z2=Z_TARGET,
                m1_amu=M_RECOIL_AMU,
                m2_amu=M_TARGET_AMU,
                model="ZBL",
            ),
        },
    }


def _print_firsov_thresholds(
    thresholds: Dict[str, Dict[str, FirsovThresholdResult]],
) -> None:
    """
    Print only the Firsov threshold lines requested for normal output.
    """
    print(
        "Firsov threshold projectile TFM Elab (keV): "
        f"{thresholds['projectile']['TFM'].Elab_keV:.6g}"
    )
    print(
        "Firsov threshold projectile ZBL Elab (keV): "
        f"{thresholds['projectile']['ZBL'].Elab_keV:.6g}"
    )
    print(
        "Firsov threshold recoil TFM Elab (keV): "
        f"{thresholds['recoil']['TFM'].Elab_keV:.6g}"
    )
    print(
        "Firsov threshold recoil ZBL Elab (keV): "
        f"{thresholds['recoil']['ZBL'].Elab_keV:.6g}"
    )


def _print_recoil_threshold_summary(
    res: CollisionParseResult,
    *,
    threshold_eV: float,
    n_ions: int,
) -> None:
    """
    Optional diagnostic: print summary statistics for recoils above threshold.
    """
    recoils_above_threshold = [
        float(recoil["E_recoil_eV"])
        for recoil in res.recoils
        if float(recoil["E_recoil_eV"]) > threshold_eV
    ]

    n_recoils = len(recoils_above_threshold)

    if n_recoils == 0:
        print("No recoils above ZBL threshold.")
        return

    min_energy_eV = min(recoils_above_threshold)
    max_energy_eV = max(recoils_above_threshold)
    mean_energy_eV = sum(recoils_above_threshold) / n_recoils

    print(f"\nRecoils above ZBL threshold ({threshold_eV:.6f} eV):")
    print(f"Count total           : {n_recoils}")
    print(f"Recoils per ion       : {n_recoils / max(int(n_ions), 1):.6f}")
    print(f"Min energy (eV)       : {min_energy_eV:.6f}")
    print(f"Mean energy (eV)      : {mean_energy_eV:.6f}")
    print(f"Max energy (eV)       : {max_energy_eV:.6f}")


def _run_raytrace_case(
    events: List[Dict[str, Any]],
    *,
    n_ions: int,
    seed_offset: int,
) -> RaytraceCaseResult:
    """
    Raytrace a list of excited electrons using the global transport settings.
    """
    (
        yield_per_ion,
        emitted_count,
        stats,
        emitted_energies_eV,
        emitted_angles_deg,
        _,
        _,
        _,
    ) = raytrace_emission_yield(
        events,
        n_incident_ions=n_ions,
        rng_seed=RAYTRACE_SEED_BASE + int(seed_offset),
        max_tree_height=RAYTRACE_MAX_TREE_HEIGHT,
        Z=TRANSPORT_Z,
        rho_g_cm3=TRANSPORT_RHO_G_CM3,
        AW_g_mol=TRANSPORT_AW_G_MOL,
        n_atoms_cm3=TRANSPORT_N_ATOMS_CM3,
        Ef_imfp_eV=TRANSPORT_EF_IMFP_EV,
        imfp_table=TRANSPORT_IMFP_TABLE,
        phi_eV=WF_EV,
        E_plasmon_eV=TRANSPORT_E_PLASMON_EV,
        z_factor=TRANSPORT_PLASMON_Z,
        transport_T_K=T_K,
        a1=EL_A1,
        b1=EL_B1,
        c1=EL_C1,
        d1=EL_D1,
        e_param=EL_EPARAM,
        a2=EL_A2,
        b2=EL_B2,
        c2=EL_C2,
        d2=EL_D2,
    )

    return RaytraceCaseResult(
        yield_per_ion=float(yield_per_ion),
        emitted_count=int(emitted_count),
        stats=stats,
        emitted_energies_eV=emitted_energies_eV,
        emitted_angles_deg=emitted_angles_deg,
    )


def _save_bca_projectile_above_wf(
    electrons: List[Dict[str, Any]],
    out_path: Path,
) -> None:
    """
    Save BCA projectile electrons whose excitation energy exceeds the work function.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8") as file:
        file.write("# BCA projectile excited electrons (ONLY E2 >= WF)\n")
        file.write(f"# WF_EV = {WF_EV:.6f} eV\n")
        file.write("# Columns: idx  E1_eV  E2_eV  depth_A  theta_final_deg\n")
        file.write("#\n")

        for index, electron in enumerate(electrons, start=1):
            E1_eV = float(electron.get("E1_eV", float("nan")))
            E2_eV = float(electron.get("E2_eV", float("nan")))
            depth_A = float(electron.get("x_A", float("nan")))
            theta_deg = float(electron.get("theta_final_deg", float("nan")))

            file.write(
                f"{index:8d}  "
                f"{E1_eV:12.6f}  "
                f"{E2_eV:12.6f}  "
                f"{depth_A:12.6f}  "
                f"{theta_deg:12.6f}\n"
            )

    if PRINT_FILE_SAVE_MESSAGES:
        print(f"Wrote BCA projectile (E2>=WF) electron list to: {out_path.resolve()}")
        print(f"Saved N = {len(electrons)} electrons (projectile BCA, E2>=WF)")


def _save_zbl_firsov_mean_electrons(
    electrons: List[Dict[str, Any]],
    out_path: Path,
) -> None:
    """
    Save the mean-case ZBL/Firsov excited-electron list.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8") as file:
        file.write("# ZBL Firsov excited electrons (ONLY E_final >= WF)\n")
        file.write(f"# WF_EV = {WF_EV:.6f} eV\n")
        file.write(
            "# Columns: idx  track_kind  depth_A  Efirsov_raw_eV  "
            "Efirsov_eff_eV  Efinal_eV  theta_final_deg\n"
        )
        file.write("#\n")

        for index, electron in enumerate(electrons, start=1):
            track_kind = str(electron.get("track_kind", "UNKNOWN"))
            depth_A = float(electron.get("x_A", float("nan")))
            raw_E_eV = float(electron.get("Efirsov_raw_eV", float("nan")))
            eff_E_eV = float(electron.get("Efirsov_eff_eV", float("nan")))
            Efinal_eV = float(electron.get("Efinal_eV", float("nan")))
            theta_deg = float(electron.get("theta_final_deg", float("nan")))

            file.write(
                f"{index:8d}  "
                f"{track_kind:<8s}  "
                f"{depth_A:12.6f}  "
                f"{raw_E_eV:16.6f}  "
                f"{eff_E_eV:16.6f}  "
                f"{Efinal_eV:12.6f}  "
                f"{theta_deg:12.6f}\n"
            )

    if PRINT_FILE_SAVE_MESSAGES:
        print(f"Wrote ZBL Firsov excitation list to: {out_path.resolve()}")
        print(f"Saved N = {len(electrons)} electrons (ZBL Firsov mean case, E_final>=WF)")


def _save_firsov_zbl_E2_depth_raw_silent(
    events: List[Dict[str, Any]],
    out_path: Path,
    *,
    label: str,
) -> None:
    """
    Save raw ZBL/Firsov excited-electron energy-depth data without printing
    unless PRINT_FILE_SAVE_MESSAGES is True.
    """
    rows: List[List[float]] = []

    for event in events:
        E2_eV = float(event.get("Efinal_eV", float("nan")))
        depth_A = float(event.get("x_A", float("nan")))
        Efirsov_raw_eV = float(event.get("Efirsov_raw_eV", float("nan")))
        Efirsov_eff_eV = float(event.get("Efirsov_eff_eV", float("nan")))
        theta_final_deg = float(event.get("theta_final_deg", float("nan")))

        if not (math.isfinite(E2_eV) and math.isfinite(depth_A)):
            continue

        rows.append(
            [
                E2_eV,
                depth_A,
                depth_A / 10.0,
                Efirsov_raw_eV,
                Efirsov_eff_eV,
                theta_final_deg,
            ]
        )

    output_array = np.asarray(rows, dtype=float)

    if output_array.size == 0:
        output_array = np.empty((0, 6), dtype=float)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    np.savetxt(
        out_path,
        output_array,
        header=(
            "E2_eV depth_A depth_nm "
            "Efirsov_raw_eV Efirsov_eff_eV theta_final_deg"
        ),
        comments="",
    )

    if PRINT_FILE_SAVE_MESSAGES:
        print(f"Saved {label} ZBL/Firsov E2-depth raw data to: {out_path}")
        print(f"Saved N = {output_array.shape[0]} {label} ZBL/Firsov excited electrons")


def _print_totals(
    *,
    y_bca_total: float,
    y_zbl_total: Dict[str, float],
    y_potential: float,
    y_all_total: Dict[str, float],
) -> None:
    """
    Print only the requested total-yield summary.
    """
    print("\n=== Totals ===")
    print(f"Total BCA yield: {y_bca_total:.6g}")
    print(f"Total Firsov ZBL yield LOW : {y_zbl_total['LOW']:.6g}")
    print(f"Total Firsov ZBL yield MEAN: {y_zbl_total['MEAN']:.6g}")
    print(f"Total Firsov ZBL yield HIGH: {y_zbl_total['HIGH']:.6g}")
    print(f"Potential emission yield: {y_potential:.6g}")
    print(f"Total IIEE yield LOW : {y_all_total['LOW']:.6g}")
    print(f"Total IIEE yield MEAN: {y_all_total['MEAN']:.6g}")
    print(f"Total IIEE yield HIGH: {y_all_total['HIGH']:.6g}")


def _print_stats_block(name: str, stats: RaytraceStats) -> None:
    """
    Optional low-level raytrace diagnostic printout.
    """
    print(f"\n--- Raytrace stats: {name} ---")
    print(f"nodes visited               : {stats.n_nodes_visited}")
    print(f"elastic events              : {stats.n_elastic_events}")
    print(f"plasmon events              : {stats.n_plasmon_events}")
    print(f"plasmon decay generated     : {stats.n_plasmon_decay_generated}")
    print(f"residual events             : {stats.n_residual_events}")
    print(f"residual branches           : {stats.n_residual_branches}")
    print(f"emitted                     : {stats.n_emitted}")
    print(f"terminated low energy       : {stats.n_terminated_low_energy}")
    print(f"terminated barrier          : {stats.n_terminated_barrier}")
    print(f"height stop                 : {stats.n_height_stop}")
    print(f"surface reflected therm.    : {stats.n_reflected_thermalized}")

    if stats.mfp_samples > 0:
        print(f"<lambda_el> [A]             : {stats.mfp_el_sum / stats.mfp_samples:.6g}")
        print(f"<lambda_p> [A]              : {stats.mfp_p_sum / stats.mfp_samples:.6g}")
        print(f"<lambda_res> [A]            : {stats.mfp_res_sum / stats.mfp_samples:.6g}")
        print(f"<lambda_tot_inel> [A]       : {stats.mfp_totinel_sum / stats.mfp_samples:.6g}")
        print(f"<lambda_transport> [A]      : {stats.mfp_T_sum / stats.mfp_samples:.6g}")


def _normalized_smoothed_spectrum(
    data: Iterable[float],
    *,
    xmin: float,
    xmax: float,
    bins: int,
    sigma: float,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """
    Build a normalized, Gaussian-smoothed 1D spectrum.
    """
    values = np.asarray(list(data), dtype=float)
    values = values[np.isfinite(values)]
    values = values[(values >= xmin) & (values <= xmax)]

    if values.size == 0:
        return None

    hist, edges = np.histogram(values, bins=bins, range=(xmin, xmax))
    centers = 0.5 * (edges[:-1] + edges[1:])

    max_hist = np.max(hist)
    if max_hist <= 0:
        return None

    hist = hist / max_hist

    kernel_size = int(6 * sigma) + 1
    x = np.arange(kernel_size) - kernel_size // 2
    kernel = np.exp(-(x ** 2) / (2.0 * sigma ** 2))
    kernel /= np.sum(kernel)

    smooth = np.convolve(hist, kernel, mode="same")
    smooth = np.clip(smooth, 1.0e-12, None)

    return centers, smooth


def _plot_and_save_spectrum(
    data: Iterable[float],
    *,
    xmin: float,
    xmax: float,
    bins: int,
    sigma: float,
    xlabel: str,
    ylabel: str,
    title: str,
    spectrum_filename: str,
    raw_filename: str,
    spectrum_header: str,
    raw_header: str,
) -> None:
    """
    Plot and optionally save a normalized smoothed spectrum and raw data.
    """
    values = np.asarray(list(data), dtype=float)
    values = values[np.isfinite(values)]
    values = values[(values >= xmin) & (values <= xmax)]

    if values.size == 0:
        return

    spectrum = _normalized_smoothed_spectrum(
        values,
        xmin=xmin,
        xmax=xmax,
        bins=bins,
        sigma=sigma,
    )

    if spectrum is None:
        return

    x_spectrum, y_spectrum = spectrum

    if SAVE_TIKZ_DATA:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)

        spectrum_path = RESULTS_DIR / spectrum_filename
        np.savetxt(
            spectrum_path,
            np.column_stack([x_spectrum, y_spectrum]),
            header=spectrum_header,
            comments="",
        )

        raw_path = RESULTS_DIR / raw_filename
        np.savetxt(
            raw_path,
            values,
            header=raw_header,
            comments="",
        )

        if PRINT_FILE_SAVE_MESSAGES:
            print(f"Saved spectrum to: {spectrum_path}")
            print(f"Saved raw data to: {raw_path}")

    if not SHOW_PLOTS:
        return

    import matplotlib.pyplot as plt

    plt.figure(figsize=(7, 5))
    plt.plot(x_spectrum, y_spectrum, linewidth=2, label="Simulation")
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.xlim(xmin, xmax)
    plt.yscale("linear")
    plt.grid(True)
    plt.legend()
    plt.show()


def _plot_recoil_energy_distribution(recoil_energies_eV: np.ndarray) -> None:
    """
    Optional recoil energy plot. Disabled by default through SHOW_RECOIL_PLOT.
    """
    if recoil_energies_eV.size == 0:
        return

    if not SHOW_PLOTS or not SHOW_RECOIL_PLOT:
        return

    import matplotlib.pyplot as plt

    hist, bins = np.histogram(recoil_energies_eV, bins=100)
    centers = 0.5 * (bins[:-1] + bins[1:])

    if np.max(hist) <= 0:
        return

    hist = hist / np.max(hist)

    plt.figure(figsize=(7, 5))
    plt.plot(centers, hist, linewidth=2, label="Recoils > ZBL threshold")
    plt.xlabel("Recoil energy (eV)")
    plt.ylabel("Normalized counts")
    plt.title("Recoil Energy Distribution (Above ZBL Threshold)")
    plt.grid(True)
    plt.legend()
    plt.show()


def _save_paired_emitted_energy_angle_data(
    emitted_energies_eV: List[float],
    emitted_angles_deg: List[float],
) -> None:
    """
    Save paired raw emitted electron energy-angle data.
    """
    if not SAVE_TIKZ_DATA:
        return

    if len(emitted_energies_eV) == 0 or len(emitted_angles_deg) == 0:
        return

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    energies = np.asarray(emitted_energies_eV, dtype=float)
    angles = np.asarray(emitted_angles_deg, dtype=float)

    n_pair = min(energies.size, angles.size)

    if n_pair <= 0:
        return

    energies = energies[:n_pair]
    angles = angles[:n_pair]

    valid = (
        np.isfinite(energies)
        & np.isfinite(angles)
        & (energies >= 0.0)
        & (angles >= -90.0)
        & (angles <= 90.0)
    )

    paired_out_path = RESULTS_DIR / EMITTED_ENERGY_ANGLE_RAW_FILENAME

    np.savetxt(
        paired_out_path,
        np.column_stack([energies[valid], angles[valid]]),
        header="electron_energy_above_vacuum_eV signed_emission_angle_deg",
        comments="",
    )

    if PRINT_FILE_SAVE_MESSAGES:
        print(f"Saved paired emitted energy-angle data to: {paired_out_path}")


def main() -> None:
    """
    Run the full ion-induced electron-emission workflow.

    Default terminal output:
        - Firsov threshold lines
        - emission-yield contribution table
        - total-yield summary

    Default plots:
        - energy-loss spectrum
        - emitted-electron energy spectrum
        - emitted-electron angular spectrum

    The recoil-energy plot is disabled by default.
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    n_ions = int(ION_MAX)

    # ------------------------------------------------------------
    # Parse SRIM/TRIM files
    # ------------------------------------------------------------
    collision_result = parse_collision_txt_cascades(
        COLLISON_PATH,
        ion_max=n_ions,
        backscat_path=BACKSCAT_PATH,
    )

    xyz_result = parse_xyz_txt(
        XYZ_PATH,
        ion_max=n_ions,
    )

    # ------------------------------------------------------------
    # Build primary and recoil track segments
    # ------------------------------------------------------------
    collision_segments = build_all_distance_segments(
        collision_result,
        E0_keV=E0_KEV,
        ion_max=n_ions,
        include_exit=INCLUDE_EXIT_IN_PRIMARY,
    )

    primary_collision_segments = collision_segments["primary"]

    recoil_segments = add_recoil_scattering_angles(
        collision_segments["recoil"],
        mass_A_amu=M_RECOIL_AMU,
        mass_B_amu=M_TARGET_AMU,
    )

    primary_xyz_segments = build_projectile_distance_segments_from_xyz(
        xyz_result,
        ion_max=n_ions,
        include_exit=INCLUDE_EXIT_IN_PRIMARY,
        backscat_path=BACKSCAT_PATH,
    )

    # ------------------------------------------------------------
    # Derived physical quantities
    # ------------------------------------------------------------
    vF_cm_s = fermi_velocity_cm_s(EF_EV)
    v_proj_cm_s = projectile_velocity_cm_s(E0_KEV, M_PROJECTILE_AMU)

    R_projectile_eff_A = compute_Reff_A(
        R_VDW_PROJECTILE_A,
        v_proj_cm_s,
        vF_cm_s,
    )

    f_absorb_by_level = _compute_firsov_absorption_factors(v_proj_cm_s)
    thresholds = _solve_firsov_thresholds()

    if PRINT_FIRSOV_THRESHOLDS:
        _print_firsov_thresholds(thresholds)

    if PRINT_RECOIL_SUMMARY:
        _print_recoil_threshold_summary(
            collision_result,
            threshold_eV=thresholds["recoil"]["ZBL"].Elab_eV,
            n_ions=n_ions,
        )

    # ------------------------------------------------------------
    # Generate BCA excited electrons
    # ------------------------------------------------------------
    bca_primary_stream = iter_bca_excited_electrons_all(
        primary_xyz_segments,
        Ef_eV=EF_EV,
        T_K=T_K,
        n_free_e_cm3=N_FREE_E_CM3,
        radius_A=R_projectile_eff_A,
        plane="xy",
        seed=SEED_BCA_STREAM_PRIMARY,
        m_projectile_amu=M_PROJECTILE_AMU,
        m_recoil_amu=M_RECOIL_AMU,
    )

    bca_recoil_stream = iter_bca_excited_electrons_all(
        recoil_segments,
        Ef_eV=EF_EV,
        T_K=T_K,
        n_free_e_cm3=N_FREE_E_CM3,
        radius_A=R_VDW_RECOIL_A,
        plane="xy",
        seed=SEED_BCA_STREAM_RECOIL,
        m_projectile_amu=M_PROJECTILE_AMU,
        m_recoil_amu=M_RECOIL_AMU,
    )

    e_bca_primary_all = collect_electrons(
        bca_primary_stream,
        max_count=MAX_ELECTRONS_PER_STREAM,
    )

    e_bca_recoil_all = collect_electrons(
        bca_recoil_stream,
        max_count=MAX_ELECTRONS_PER_STREAM,
    )

    e_bca_primary_emit = [
        electron
        for electron in e_bca_primary_all
        if float(electron.get("E2_eV", -1.0e99)) >= float(WF_EV)
    ]

    e_bca_recoil_emit = [
        electron
        for electron in e_bca_recoil_all
        if float(electron.get("E2_eV", -1.0e99)) >= float(WF_EV)
    ]

    _save_bca_projectile_above_wf(
        e_bca_primary_emit,
        RESULTS_DIR / "bca_projectile_electrons_E2_ge_WF.txt",
    )

    # ------------------------------------------------------------
    # Generate Firsov excited electrons
    # ------------------------------------------------------------
    source_specs = {
        "projectile": {
            "segments": primary_collision_segments,
            "Z1": Z_PROJECTILE,
            "Z2": Z_TARGET,
            "m1_amu": M_PROJECTILE_AMU,
            "m2_amu": M_TARGET_AMU,
            "seed_base": SEED_FIRSOV_PRIMARY,
        },
        "recoil": {
            "segments": recoil_segments,
            "Z1": Z_RECOIL,
            "Z2": Z_TARGET,
            "m1_amu": M_RECOIL_AMU,
            "m2_amu": M_TARGET_AMU,
            "seed_base": SEED_FIRSOV_RECOIL,
        },
    }

    firsov_events: Dict[str, Dict[str, Dict[str, List[Dict[str, Any]]]]] = {
        "TFM": {"projectile": {}, "recoil": {}},
        "ZBL": {"projectile": {}, "recoil": {}},
    }

    for model in ("TFM", "ZBL"):
        for source_name, spec in source_specs.items():
            for level, f_absorb in f_absorb_by_level.items():
                stream = iter_firsov_excited_electrons_above_wf(
                    spec["segments"],
                    plane="xy",
                    model=model,
                    threshold_Elab_eV=thresholds[source_name][model].Elab_eV,
                    Z1=spec["Z1"],
                    Z2=spec["Z2"],
                    m1_amu=spec["m1_amu"],
                    m2_amu=spec["m2_amu"],
                    Ef_eV=EF_EV,
                    T_K=T_K,
                    seed=_firsov_seed(spec["seed_base"], model, level),
                    f_absorb=f_absorb,
                    wf_eV=WF_EV,
                )

                firsov_events[model][source_name][level] = collect_electrons(
                    stream,
                    max_count=MAX_ELECTRONS_PER_STREAM,
                )

    zbl_firsov_all_mean = (
        firsov_events["ZBL"]["projectile"]["MEAN"]
        + firsov_events["ZBL"]["recoil"]["MEAN"]
    )

    if SAVE_TIKZ_DATA:
        _save_firsov_zbl_E2_depth_raw_silent(
            firsov_events["ZBL"]["projectile"]["MEAN"],
            RESULTS_DIR / FIRSOV_ZBL_PRIMARY_E2_DEPTH_RAW_FILENAME,
            label="primary-projectile MEAN",
        )

        _save_firsov_zbl_E2_depth_raw_silent(
            firsov_events["ZBL"]["recoil"]["MEAN"],
            RESULTS_DIR / FIRSOV_ZBL_RECOIL_E2_DEPTH_RAW_FILENAME,
            label="recoil MEAN",
        )

    _save_zbl_firsov_mean_electrons(
        zbl_firsov_all_mean,
        RESULTS_DIR / "zbl_firsov_excited_electrons.txt",
    )

    # ------------------------------------------------------------
    # Raytrace all emission contributions
    # ------------------------------------------------------------
    rt_bca_primary = _run_raytrace_case(
        e_bca_primary_emit,
        n_ions=n_ions,
        seed_offset=1,
    )

    rt_bca_recoil = _run_raytrace_case(
        e_bca_recoil_emit,
        n_ions=n_ions,
        seed_offset=2,
    )

    rt_firsov: Dict[str, Dict[str, Dict[str, RaytraceCaseResult]]] = {
        "TFM": {"projectile": {}, "recoil": {}},
        "ZBL": {"projectile": {}, "recoil": {}},
    }

    for model in ("TFM", "ZBL"):
        for source_name in ("projectile", "recoil"):
            for level in ("LOW", "MEAN", "HIGH"):
                rt_firsov[model][source_name][level] = _run_raytrace_case(
                    firsov_events[model][source_name][level],
                    n_ions=n_ions,
                    seed_offset=_raytrace_seed_offset(model, source_name, level),
                )

    # ------------------------------------------------------------
    # Potential emission
    # ------------------------------------------------------------
    y_potential, emitted_E_potential, emitted_ang_potential = (
        run_potential_emission_yield()
    )

    # ------------------------------------------------------------
    # Yields and totals
    # ------------------------------------------------------------
    y_bca_total = rt_bca_primary.yield_per_ion + rt_bca_recoil.yield_per_ion

    y_tfm_total = {
        level: (
            rt_firsov["TFM"]["projectile"][level].yield_per_ion
            + rt_firsov["TFM"]["recoil"][level].yield_per_ion
        )
        for level in ("LOW", "MEAN", "HIGH")
    }

    y_zbl_total = {
        level: (
            rt_firsov["ZBL"]["projectile"][level].yield_per_ion
            + rt_firsov["ZBL"]["recoil"][level].yield_per_ion
        )
        for level in ("LOW", "MEAN", "HIGH")
    }

    y_all_total = {
        level: y_bca_total + y_zbl_total[level] + y_potential
        for level in ("LOW", "MEAN", "HIGH")
    }

    rows = [
        ("BCA projectile (XYZ)", len(e_bca_primary_emit), rt_bca_primary.yield_per_ion),
        ("BCA recoil (COLLISON)", len(e_bca_recoil_emit), rt_bca_recoil.yield_per_ion),
    ]

    for level in ("LOW", "MEAN", "HIGH"):
        rows.extend(
            [
                (
                    f"Firsov(TFM) projectile {level}",
                    len(firsov_events["TFM"]["projectile"][level]),
                    rt_firsov["TFM"]["projectile"][level].yield_per_ion,
                ),
                (
                    f"Firsov(TFM) recoil {level}",
                    len(firsov_events["TFM"]["recoil"][level]),
                    rt_firsov["TFM"]["recoil"][level].yield_per_ion,
                ),
                (
                    f"Firsov(ZBL) projectile {level}",
                    len(firsov_events["ZBL"]["projectile"][level]),
                    rt_firsov["ZBL"]["projectile"][level].yield_per_ion,
                ),
                (
                    f"Firsov(ZBL) recoil {level}",
                    len(firsov_events["ZBL"]["recoil"][level]),
                    rt_firsov["ZBL"]["recoil"][level].yield_per_ion,
                ),
            ]
        )

    rows.append(("Potential emission", POTENTIAL_EMISSION_N, y_potential))

    if PRINT_YIELD_TABLE:
        print_yield_table(rows)

    if PRINT_TOTALS:
        _print_totals(
            y_bca_total=y_bca_total,
            y_zbl_total=y_zbl_total,
            y_potential=y_potential,
            y_all_total=y_all_total,
        )

    # ------------------------------------------------------------
    # Optional diagnostics
    # ------------------------------------------------------------
    if PRINT_QUICK_STATS:
        print("\n=== BCA (ALL events, including below WF) quick stats ===")
        _quick_bca_stats("BCA projectile ALL (XYZ)", e_bca_primary_all, WF_EV)
        _quick_bca_stats("BCA recoil ALL (COLLISON)", e_bca_recoil_all, WF_EV)

        print("\n=== ZBL Firsov excitation stats (emitted-at-generation electrons) ===")
        for level in ("LOW", "MEAN", "HIGH"):
            summarize_firsov_excitation_stats(
                f"ZBL Firsov projectile {level}",
                firsov_events["ZBL"]["projectile"][level],
            )
            summarize_firsov_excitation_stats(
                f"ZBL Firsov recoil {level}",
                firsov_events["ZBL"]["recoil"][level],
            )

    if PRINT_RAYTRACE_STATS:
        print(
            "\nRecorded BCA events (ALL): primary=%d, recoil=%d, total=%d"
            % (
                len(e_bca_primary_all),
                len(e_bca_recoil_all),
                len(e_bca_primary_all) + len(e_bca_recoil_all),
            )
        )

        _print_stats_block("BCA projectile", rt_bca_primary.stats)
        _print_stats_block("BCA recoil", rt_bca_recoil.stats)

        for level in ("LOW", "MEAN", "HIGH"):
            _print_stats_block(
                f"Firsov TFM projectile {level}",
                rt_firsov["TFM"]["projectile"][level].stats,
            )
            _print_stats_block(
                f"Firsov TFM recoil {level}",
                rt_firsov["TFM"]["recoil"][level].stats,
            )
            _print_stats_block(
                f"Firsov ZBL projectile {level}",
                rt_firsov["ZBL"]["projectile"][level].stats,
            )
            _print_stats_block(
                f"Firsov ZBL recoil {level}",
                rt_firsov["ZBL"]["recoil"][level].stats,
            )

    # ------------------------------------------------------------
    # Collect mean-case emitted spectra
    # ------------------------------------------------------------
    emitted_E_all = (
        rt_bca_primary.emitted_energies_eV
        + rt_bca_recoil.emitted_energies_eV
        + rt_firsov["TFM"]["projectile"]["MEAN"].emitted_energies_eV
        + rt_firsov["TFM"]["recoil"]["MEAN"].emitted_energies_eV
        + rt_firsov["ZBL"]["projectile"]["MEAN"].emitted_energies_eV
        + rt_firsov["ZBL"]["recoil"]["MEAN"].emitted_energies_eV
        + emitted_E_potential
    )

    emitted_ang_all = (
        rt_bca_primary.emitted_angles_deg
        + rt_bca_recoil.emitted_angles_deg
        + rt_firsov["TFM"]["projectile"]["MEAN"].emitted_angles_deg
        + rt_firsov["TFM"]["recoil"]["MEAN"].emitted_angles_deg
        + rt_firsov["ZBL"]["projectile"]["MEAN"].emitted_angles_deg
        + rt_firsov["ZBL"]["recoil"]["MEAN"].emitted_angles_deg
        + emitted_ang_potential
    )

    # ------------------------------------------------------------
    # Optional recoil plot
    # ------------------------------------------------------------
    recoil_E_above_zbl = np.array(
        [
            float(recoil["E_recoil_eV"])
            for recoil in collision_result.recoils
            if float(recoil["E_recoil_eV"]) > thresholds["recoil"]["ZBL"].Elab_eV
        ],
        dtype=float,
    )

    _plot_recoil_energy_distribution(recoil_E_above_zbl)

    # ------------------------------------------------------------
    # Energy-loss spectrum
    # ------------------------------------------------------------
    losses = np.asarray(ENERGY_LOSSES_eV, dtype=float)
    losses = losses[np.isfinite(losses)]
    losses = losses[losses >= 0.0]

    if losses.size > 0:
        loss_xmax = float(np.max(losses))
        if loss_xmax <= 0.0:
            loss_xmax = 1.0

        _plot_and_save_spectrum(
            losses,
            xmin=0.0,
            xmax=loss_xmax,
            bins=300,
            sigma=2,
            xlabel="Energy loss (eV)",
            ylabel="Normalized intensity",
            title="Inelastic Energy Loss Spectrum",
            spectrum_filename=ENERGY_LOSS_SPECTRUM_FILENAME,
            raw_filename=ENERGY_LOSS_RAW_FILENAME,
            spectrum_header="energy_loss_eV normalized_intensity",
            raw_header="raw_energy_loss_eV",
        )

    # ------------------------------------------------------------
    # Emitted-electron energy spectrum
    # ------------------------------------------------------------
    emitted_E_arr = np.asarray(emitted_E_all, dtype=float)
    emitted_E_arr = emitted_E_arr[np.isfinite(emitted_E_arr)]
    emitted_E_arr = emitted_E_arr[emitted_E_arr >= 0.0]

    if emitted_E_arr.size > 0:
        emitted_xmax = float(np.max(emitted_E_arr))
        if emitted_xmax <= 0.0:
            emitted_xmax = 1.0

        _plot_and_save_spectrum(
            emitted_E_arr,
            xmin=0.0,
            xmax=emitted_xmax,
            bins=300,
            sigma=2,
            xlabel="Electron energy above vacuum (eV)",
            ylabel="Normalized intensity",
            title="Electron Energy Distribution",
            spectrum_filename=EMITTED_ENERGY_SPECTRUM_FILENAME,
            raw_filename=EMITTED_ENERGY_RAW_FILENAME,
            spectrum_header="electron_energy_above_vacuum_eV normalized_intensity",
            raw_header="electron_energy_above_vacuum_eV",
        )

    # ------------------------------------------------------------
    # Emitted-electron angular spectrum
    # ------------------------------------------------------------
    emitted_ang_arr = np.asarray(emitted_ang_all, dtype=float)
    emitted_ang_arr = emitted_ang_arr[np.isfinite(emitted_ang_arr)]
    emitted_ang_arr = emitted_ang_arr[
        (emitted_ang_arr >= -90.0) & (emitted_ang_arr <= 90.0)
    ]

    if emitted_ang_arr.size > 0:
        _plot_and_save_spectrum(
            emitted_ang_arr,
            xmin=-90.0,
            xmax=90.0,
            bins=180,
            sigma=2,
            xlabel="Signed emission angle from surface normal (deg)",
            ylabel="Normalized intensity",
            title="Angular Distribution",
            spectrum_filename=EMITTED_ANGLE_SPECTRUM_FILENAME,
            raw_filename=EMITTED_ANGLE_RAW_FILENAME,
            spectrum_header="signed_emission_angle_deg normalized_intensity",
            raw_header="signed_emission_angle_deg",
        )

    _save_paired_emitted_energy_angle_data(
        emitted_E_all,
        emitted_ang_all,
    )


if __name__ == "__main__":
    main()