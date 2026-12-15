"""
This python file computes the unsteady aerodynamic matrices of the uCRM-9 wing with PanelAero and projects them on the
structural modes computed with TACS. 

In order to work extract_K_M_matrices.py must have been run before.

This python files does the following things:
    1. Read the CAERO1 cards. Then, mirror the semi-span to obtain the complete wing.
    2. For each Mach number: calculate the steady-state component using the VLM (once per Mach number);
       for each $k > 0$, add the unsteady component using the DLM;
       apply symmetry to obtain a complex matrix for each $k$.
       With 11 Mach numbers and 15 values of k, this results in 165 DLM calculations.

    3. Construct the matrix $H$ that maps structural node displacements onto the panels. Calculate $H$ at two points on each panel:
            at 25% of the chord (point $l$), where the force acts;
            at 75% of the chord (point $j$), where the downwash is prescribed.
    4. Extract the (x, y, z) translations of the nodes used by the spline from the TACS eigenvectors.
    5. For each mode, calculate the displacement, slope, and downwash. Perform this for every Mach number and every k.


The files are saved in the folder results/aero. The AIC depend only on the external geometry: if Qjj has already been
saved with the same Mach, k and c_ref it is read instead of being recomputed.
"""

import os
import time
import numpy as np

import ucrm_aero_package as ua

# Paths -------------------------------------------------------------------
FOLDER = os.path.dirname(os.path.abspath(__file__))                         # this line identifies the path where this code is saved
CAERO1_FILE = os.path.join(FOLDER, "Aero", "ucrm9_wing.CAERO1")             # path of the CAERO1 file
WINGBOX_BDF = os.path.join(FOLDER, "FEM", "uCRM-9_wingbox_coarse.bdf")      # path of the wingbox bdf
RESULTS = os.path.join(FOLDER, "results")                                   # path of the results folder
AERO_RESULTS = os.path.join(RESULTS, "aero")                                # creates in results folder another folder called aero_results

# Settings -------------------------------------------------------------------
MACH = [0.15, 0.25, 0.35, 0.45, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85]                       # Ma at which the AIC matrices are computed
K_RED = [0.0, 0.01, 0.03, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0, 1.3, 1.6]       # values of reduced frequency (k = omega c_ref / 2V ) at which the AIC matrices are computed
C_REF = 8.30                                                                                    # mean aerodynamic chord
DLM_KERNEL = "quartic"                                                                          # "quartic" or "parabolic"

SPLINE = dict(method="rbf", basis="wendland_c2", support_radius=200.0, bias=(1.0, 100.0, 1.0),  
              skins=("WING_L_SKIN", "WING_U_SKIN"), frame=("WING_RIBS", "WING_SPARS"))          

# method: "rbf" or "tps2d_rigid_chord"
# type of basis: "wendland_c2", "tps", "gaussian", "wendland_c0", "wendland_c4"

# set of structural nodes for the splining:
# both skins, only at the rib and spar nodes: skins=("WING_L_SKIN", "WING_U_SKIN"), frame=("WING_RIBS", "WING_SPARS")
# lower skin only, at rib and spar nodes only: skins=("WING_L_SKIN",), frame=("WING_RIBS", "WING_SPARS")
# all the nodes of the lower skin: skins=("WING_L_SKIN",), frame=None
# all the nodes of both the skins: skins=("WING_L_SKIN", "WING_U_SKIN"), frame=None

TAG = f"{SPLINE['method']}_{SPLINE['basis']}"
N_MODES = 30                                                                                    # number of structural modes in GAF
# -------------------------------------------------------------------

os.makedirs(AERO_RESULTS, exist_ok=True)

# 1) Aerodynamic mesh -------------------------------------------------------------------
corners, ids = ua.read_caero1(CAERO1_FILE)                                                          # the CAERO1 file is read. output: corners of the panels and IDs of each panel
ag = ua.build_aerogrid(corners, ids)                                                                # for each panel computes: area, chord, norma, i, k and j points
ag_full = ua.full_span_aerogrid(corners)                                                            # the full wing is buildt (necessary to compute the AIC matrices)
np.savez(os.path.join(AERO_RESULTS, "aerogrid.npz"), **{k: v for k, v in ag.items() if k != "n"})   # all these infos are saved in aerogrid.npz

print(f"1) {ag['n']} panels on the half wing, total area is {ag['A'].sum():.2f} m^2 + there are also {ag['n']} mirrored panels for the symmetry)")

# 2) AIC Matrix (one file for every Mach number) -------------------------------------------
Qjj = np.zeros((len(MACH), len(K_RED), ag["n"], ag["n"]), dtype=complex)                        # empty array of complex numbers. dimension = (n mach numbers, n of k, n panels, n panels)
for im, Ma in enumerate(MACH):
    fname = os.path.join(AERO_RESULTS, f"Qjj_Ma{Ma:.3f}_{DLM_KERNEL}.npz")                      # name of the saved AIC matrix 

    if os.path.exists(fname):                                                                   # checks if the AIC of a certain Ma have amready been computed
        old = np.load(fname)                                                                    # if this happened it opens the old AICs
        if np.array_equal(old["k_red"], K_RED) and float(old["c_ref"]) == C_REF:                # checks that c_ref and k_red didnt change
            Qjj[im] = old["Qjj"]
            print(f"2) Qjj for Ma = {Ma} read from {fname}")
            continue
    t0 = time.time()
    print(f"2) Qjj for Ma = {Ma}, {len(K_RED)} reduced frequencies ...")
    Qjj[im] = ua.aic_symmetric(ag_full, [Ma], K_RED, C_REF, method=DLM_KERNEL)[0]               # for each k panel_aero computes VLM + DLM
    np.savez(fname, Qjj=Qjj[im], k_red=K_RED, c_ref=C_REF, Mach=Ma, kernel=DLM_KERNEL, panel_ids=ag["ID"])
    print(f"   computed in {time.time() - t0:.0f} s and saved in {fname}")

# 3) Spline -------------------------------------------------------------------
t0 = time.time()
wb = ua.read_wingbox(WINGBOX_BDF)                                                               # reads the bdf file
spl = ua.aero_spline(wb, ag, **SPLINE)                                                          # the spline is buildt

np.savez(os.path.join(AERO_RESULTS, f"spline_{TAG}.npz"), 
         H_l=spl["H_l"],                                            # Hl is the matrix that relates the structural nodes displacements to the l aerodynamic points
         H_j=spl["H_j"],                                            # Hj is the same but for the j aerodynamic points
         grid_ids=spl["grid_ids"],                                  # IDs of the nodes used
         xyz=spl["xyz"],                                            # cooridnates of the nodes used
         dx_lj=spl["dx_lj"])                                        # distance along x between j and l of each panel

print(f"3) Spline '{spl['method']}' on {len(spl['grid_ids'])} structural nodes in {time.time() - t0:.1f} s ")

# 4) Modes -------------------------------------------------------------------
Phi = np.load(os.path.join(RESULTS, "eigenvectors.npy"))[:, :N_MODES]                           # reads the structural eigenvectors obtained from TACS
labels = np.load(os.path.join(RESULTS, "etichette_f.npy"))
lam = np.load(os.path.join(RESULTS, "eigenvalue.npy"))[:N_MODES]                                # reads the eigevalues
U = ua.modal_translations(Phi, labels, spl["grid_ids"], wb["spc"])                              # for each node of each spline and for each mode computes the displacement. U = (ux, uy, uz, struct. nodes for splining, N_MODES)
print(f"4) {Phi.shape[1]} structural modes (from TACS) read. The frequencies in [Hz] are:", np.round(np.sqrt(lam) / (2 * np.pi), 4))

# 5) Generalized aerodynamic forces -------------------------------------------
Qhh = ua.generalized_aero_forces(Qjj, K_RED, C_REF, spl, ag, U)                                 # Qhh = (mach, k, N_MODES, N_MODES)
out = os.path.join(AERO_RESULTS, f"Qhh_{TAG}.npz")                                              # save
np.savez(out, Qhh=Qhh, k_red=K_RED, Mach=MACH, c_ref=C_REF, Mhh=np.eye(len(lam)), Khh=np.diag(lam),
         freq_hz=np.sqrt(lam) / (2 * np.pi), spline=spl["method"], kernel=DLM_KERNEL)

print(f"5) Qhh {Qhh.shape} (Mach, k, mode, mode) saved in {out}")