"""
This python files checks M and K matrices to understand if these could be wrong.

5 checks are performed:
    1. Simmetry
    2. Total mass of the structure
    3. Rigid Modes (for a rigid mode K must give 0)
    4. Frequencies
    5. Same computation but with the eigenvalue analysis solver of TACS
"""

import numpy as np

import ucrm_tacs_package as ut

NASTRAN_HZ = [1.6293, 2.6318, 3.8160, 4.6838, 6.3150, 8.1121, 10.5942, 12.8429, 13.9746]      
N_MODES = 10

fea = ut.model_creation(ut.MODEL_BDF, model="exact")
K, M = ut.KM_ASSEMBLY(fea)
gdl = ut.DOF(fea, K)
Kff, Mff = gdl.reduce(K, M)

# ------------------------------------------------------------------------------------------------------
# 1) Simmetry check: |A - A^T| / |A| deve essere ~1e-16
print(f" Simmetry ( |A - A^T| / |A| ) should be ~1e-16")
for nome, A in (("Kff", Kff), ("Mff", Mff)):
    print(f"1) Simmetry of {nome} matrix : {abs(A - A.T).max() / abs(A).max():.1e}")

# ------------------------------------------------------------------------------------------------------
# 2) Mass
n_tot = 6 * gdl.n_nodes
r = np.zeros(n_tot)
r[0::6] = 1.0
r[gdl.dof_multipliers] = 0.0
print(f"2) The total mass of the structure is: {r @ (M @ r):.1f} kg")

# ------------------------------------------------------------------------------------------------------
# 3) RB modes: 3 translations and a rotation around z axis
X = fea.getOrigNodes().reshape(-1, 3)      
f = gdl.fisici
Kgg = K[f][:, f]
moti = {}
for i, name in enumerate(("tx", "ty", "tz")):
    v = np.zeros(n_tot)
    v[i::6] = 1.0
    moti[name] = v
v = np.zeros(n_tot)                         # rotazione rz: u=-y, v=x, rotz=1
v[0::6], v[1::6], v[5::6] = -X[:, 1], X[:, 0], 1.0
moti["rz"] = v
norma_K = abs(Kgg).max()
for name, v in moti.items():
    v = v[f]
    print(f"3) moto rigido {name}: |K r| / (|K| |r|) = "
          f"{np.abs(Kgg @ v).max() / (norma_K * np.abs(v).max()):.1e}")

# ------------------------------------------------------------------------------------------------------
# 4) Frequencies of the standard approach and of the 3 layers approach
lam, Phi = ut.natural_modes(Kff, Mff, N_MODES)
f_esatto = ut.hz_frequencies(lam)

fea_a = ut.model_creation(ut.MODEL_BDF, model="automatic")
Ka, Ma = ut.KM_ASSEMBLY(fea_a)
gdl_a = ut.DOF(fea_a, Ka)
lam_a, Phi_a = ut.natural_modes(*gdl_a.reduce(Ka, Ma), N_MODES)
f_auto = ut.hz_frequencies(lam_a)

position = {tuple(e): i for i, e in enumerate(gdl.etichette_f)}
indexes = np.array([position[tuple(e)] for e in gdl_a.etichette_f])
Phi_a_allineati = np.zeros_like(Phi)
Phi_a_allineati[indexes] = Phi_a
trasl = np.isin(gdl.etichette_f[:, 1], [1, 2, 3])
A, B = Phi[trasl], Phi_a_allineati[trasl]
mac = (A.T @ B) ** 2 / np.outer((A * A).sum(0), (B * B).sum(0))

print("\n4) mode | Nastran | 3 layers | automatic | best mac between auto/3layers")
for k in range(N_MODES):
    nas = f"{NASTRAN_HZ[k]:7.4f}" if k < len(NASTRAN_HZ) else "   -   "
    print(f"   {k + 1:4d} | {nas} | {f_esatto[k]:7.4f} | {f_auto[k]:7.4f}"
          f"    | {mac[k].max():.3f}")
for k in range(len(NASTRAN_HZ)):
    print(f"   gap of the mode {k + 1}: layers {100 * (f_esatto[k] / NASTRAN_HZ[k] - 1):+.3f} %,"
          f" automatic {100 * (f_auto[k] / NASTRAN_HZ[k] - 1):+.3f} %")

# ------------------------------------------------------------------------------------------------------
# 5) TACS modal analysis on the same model
for c2 in (1e-3, 1e-6):
    prob = fea.createModalProblem(f"modale_{c2:g}", sigma=10.0, numEigs=N_MODES,
                                  options={"RBEArtificialStiffness": c2,
                                           "writeSolution": False})
    prob.solve()
    ris = {}
    prob.evalFunctions(ris)
    lam_t = np.array([ris[f"modale_{c2:g}_eigsm.{i}"] for i in range(N_MODES)])
    gap = np.abs(ut.hz_frequencies(lam_t) / f_esatto - 1).max()
    print(f"5) TACS ModalProblem, RBEArtificialStiffness={c2:g}: "
          f"max gap between the frequencies (compared to the 3 layers approach) is {100 * gap:.3f} %")
