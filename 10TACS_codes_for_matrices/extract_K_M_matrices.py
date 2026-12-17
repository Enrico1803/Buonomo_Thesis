"""
This python file extracts M and K matrices of the structural model.

  K, M      : complete set of TACS (= to G set + the nodes related to the multipliers that represent the RBE)
  Kff, Mff  : F set matrices. These are the "normal" matrices.

Type of sets:
    G = all  the dofs of the structure
    M = dofs that depend on the RB constraints (RBE2 and RBE3)
    N = G-M
    S = dofs that depend on the SPC
    F = what remains = G - M - S
"""

import os
import time
import numpy as np
import scipy.sparse as sp
import ucrm_tacs_package as ut

MODEL = "exact"       # "exact" is the model with 3 layers; "automatic" is TACS standard 
N_MODES = 100

# ----------------------------------------
FOLDER = os.path.dirname(os.path.abspath(__file__))                             # this line identifies the path where this code is saved
RESULTS = os.path.join(FOLDER, "results/reduced")                               # eigenvectors.npy, etichette_f.npy
TACS_RESULTS = os.path.join(RESULTS, f"tacs_{MODEL}_{N_MODES}modes")            # results of this file
os.makedirs(TACS_RESULTS, exist_ok=True)
print("Results will be saved in:", TACS_RESULTS)
# ----------------------------------------


# 1) Model creation ---------------------------------------------------------------------------------
t0 = time.time()
fea = ut.model_creation(ut.MODEL_BDF, model=MODEL)
print(f"The {MODEL} model has been buildt in {time.time() - t0:.1f} s")

# 2) K and M assembly ---------------------------------------------------------------------------------
t0 = time.time()
K, M = ut.KM_ASSEMBLY(fea)
print(f"K and M assembled in {time.time() - t0:.1f} s")
print("The matrices dimension is:", K.shape, ". There are ", K.nnz, " non null terms of K.")

# 3) From g set to f set (RBE and SPC removed) --------------------------------------------------------
t0 = time.time()
Kff, Mff = ut.DOF(fea, K).reduce(K, M)
print(f"The reduction from g to f set happens in {time.time() - t0:.1f} s")
print("The dofs of the multipliers are:", len(ut.DOF(fea, K).dof_multipliers))
print("The dofs related to RBE constraints are:", len(ut.DOF(fea, K).dependant_dofs))
print("The constrained dofs (related to SPC constraints) are:", len(ut.DOF(fea, K).dof_spc))
print("The f set matrix is of dimension:", Kff.shape)

# 4) Eigenvalue problem - first N_MODES modes ----------------------------------------------------------
t0 = time.time()
lam, Phi = ut.natural_modes(Kff, Mff, n_modes=N_MODES)
freq = ut.hz_frequencies(lam)
print(f"{N_MODES} modes computed in {time.time() - t0:.1f} s")

# 5) Save in .npz --------------------------------------------------------------------------------------
sp.save_npz(os.path.join(TACS_RESULTS, "Kff.npz"), Kff)
sp.save_npz(os.path.join(TACS_RESULTS, "Mff.npz"), Mff)
np.save(os.path.join(TACS_RESULTS, "etichette_f.npy"), ut.DOF(fea, K).etichette_f)               
# etichette_f.npy states every row of K and M to which node is related. It is composed by 2 columns: if the first element is [3310, 1], for example, this means that row 0 of Kff is the u displacement of node 3310
np.save(os.path.join(TACS_RESULTS, "x0_thicknesses.npy"), fea.getOrigDesignVars())
np.save(os.path.join(TACS_RESULTS, "eigenvalue.npy"), lam)          # lambda = omega^2 [rad^2/s^2]
np.save(os.path.join(TACS_RESULTS, "hz_frequencies.npy"), freq)     # f = sqrt(lambda) / (2 pi)
np.save(os.path.join(TACS_RESULTS, "eigenvectors.npy"), Phi)        # 137218 x 30, 1 column per mode
print("Kff, Mff, etichette_f, x0_thicknesses and the first modes have been saved in the folder ", TACS_RESULTS)