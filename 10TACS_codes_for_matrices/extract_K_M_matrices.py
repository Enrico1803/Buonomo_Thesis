"""
This python file extracts M and K matrices of the structural model.

  K, M      : complete set of TACS (equal to the G set + the nodes related to the multipliers that represent the RBE)
  Kff, Mff  : F set (without multipliers, no RBE and no SPC). These are the "normal" matrices that we use.

The files are saved in the folder MK_results
"""

import os
import time
import numpy as np
import scipy.sparse as sp
import ucrm_tacs_package as ut

# ----------------------------------------
os.makedirs(ut.RESULTS, exist_ok=True)
# ----------------------------------------

# 1) Standard Model
t0 = time.time()
fea = ut.model_creation(ut.MODEL_BDF, model="exact")
print(f"The standard model has been buildt in {time.time() - t0:.1f} s")

# 2) K and M assembly
t0 = time.time()
K, M = ut.KM_ASSEMBLY(fea)
print(f"K and M assembled in {time.time() - t0:.1f} s")
print("The matrices dimension is:", K.shape, ". There are ", K.nnz, " non null terms of K.")

# 3) From g set to f set (RBE and SPC removed)
t0 = time.time()
gdl = ut.DOF(fea, K)
Kff, Mff = gdl.reduce(K, M)
print(f"The reduction from g to f set happens in {time.time() - t0:.1f} s")
print("The dofs of the multipliers are:", len(gdl.dof_multipliers))
print("The dofs related to RBE constraints are:", len(gdl.dependant_dofs))
print("The constrained dofs (related to SPC constraints) are:", len(gdl.dof_spc))
print("The f set matrix is of dimension:", Kff.shape)

# 4) Save in .npz
sp.save_npz(os.path.join(ut.RESULTS, "Kff.npz"), Kff)
sp.save_npz(os.path.join(ut.RESULTS, "Mff.npz"), Mff)
np.save(os.path.join(ut.RESULTS, "etichette_f.npy"), gdl.etichette_f)               
# etichette_f.npy states every row of K and M to which node is related. It is composed by 2 columns: if the first element is [3310, 1], for example, this means that row 0 of Kff is the u displacement of node 3310
np.save(os.path.join(ut.RESULTS, "x0_thicknesses.npy"), fea.getOrigDesignVars())
print("Saved in the folder ", ut.RESULTS)