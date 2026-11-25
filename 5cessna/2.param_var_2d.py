"""
Parametric variation of the 2D Cessna wing model.

Same structural model of main_2d_cessna.py: 11-node EB beams with lumped masses, Guyan condensation, 2% modal damping on elastic modes and FRF at node 4.

Wrt main_2d_cessna.py this script, beside the reference configuration, creates also random configurations with the following range of parameters:
     - element length l    : ±15 %
     - Young's modulus E   : 68 - 73 GPa
     - moment of inertia I : ±15 %
     - tip mass m1         : 15 - 45 kg (tip tank empty / full)
     - masses m2, m3, m4   : ±20 %
   
The same values are applied to both wings, so every configuration remains symmetric and the modes remain symmetric / antisymmetric.
"""


import os                               
import csv                             
import numpy as np
import scipy.linalg as sl
import matplotlib.pyplot as plt

import jax
jax.config.update("jax_enable_x64", True)    
from mac import compute_mac, mac_matrix


np.set_printoptions(precision=3, suppress=True, linewidth=140)
plt.rcParams.update({
    "figure.dpi": 110, "axes.grid": True, "font.size": 13, "axes.titlesize": 15,
    "axes.labelsize": 14, "xtick.labelsize": 12, "ytick.labelsize": 12,
    "legend.fontsize": 12, "lines.linewidth": 2.0, "grid.linewidth": 0.6,
})

# =============================================================================
# Reference configuration
# =============================================================================
RIF = dict(l=1.8, E=70e9, I=8.0e-5, m1=45.0, m2=60.0, m3=120.0, m4=420.0)

n_nodes    = 11
ZETA_EL   = 0.02            # modal damping regarding the elastic modes
FOLDER  = "results"       # output folder
N_CASUALS = 10              # number of random simulations
SEED = 0               # seed of the random generator


# =============================================================================
# Constraints of the random variation
# =============================================================================
L_VAR       = 0.15              # l  : ±15 %
E_MIN, E_MAX = 68e9,73e9        # E  : 68e9, 73e9
I_VAR       = 0.15              # I  : ±15 %
M1_MIN, M1_MAX = 15.0, 45.0     # m1 : tip tank empty / full
M2_VAR      = 0.20              # m2 : ±20 %
M3_VAR      = 0.20              # m3 : ±20 %
M4_VAR      = 0.20              # m4 : ±20 %


def param_generator(rng):
    """
    Random but symmetric configurations
    """
    l  = RIF["l"] * rng.uniform(1 - L_VAR, 1 + L_VAR)
    E  = rng.uniform(E_MIN, E_MAX)
    I  = RIF["I"] * rng.uniform(1 - I_VAR, 1 + I_VAR)
    m1 = rng.uniform(M1_MIN, M1_MAX)
    m2 = RIF["m2"] * rng.uniform(1 - M2_VAR, 1 + M2_VAR)
    m3 = RIF["m3"] * rng.uniform(1 - M3_VAR, 1 + M3_VAR)
    m4 = RIF["m4"] * rng.uniform(1 - M4_VAR, 1 + M4_VAR)

    return dict(l=l, E=E, I=I, m1=m1, m2=m2, m3=m3, m4=m4)

# ---------------------------------------------------------------
# Model functions
# ---------------------------------------------------------------
def assemble_K(n_nodes, E, I, l):
    N = 2 * n_nodes
    K = np.zeros((N, N))
    ke = E*I/l**3 * np.array([[ 12,    6*l,  -12,    6*l ],
                              [ 6*l, 4*l**2, -6*l, 2*l**2],
                              [-12,   -6*l,   12,   -6*l ],
                              [ 6*l, 2*l**2, -6*l, 4*l**2]])
    for e in range(n_nodes - 1):
        dofs = slice(2*e, 2*e + 4)          # w_e, θ_e, w_e+1, θ_e+1
        K[dofs, dofs] += ke
    return K

def classify(v, tol=1e-6):
    """This function classifies the modes in symmetric and antisymmetric."""
    if np.allclose(v, v[::-1], atol=tol):  return "symmetric"
    if np.allclose(v, -v[::-1], atol=tol): return "antisymmetric"
    return "?"

def frf(W, omega, zeta, i, j, Om):
    """Displacement w at node i for harmonic unit force at node j."""
    num = W[i, :] * W[j, :]
    den = omega**2 - Om[:, None]**2 + 2j * zeta * omega * Om[:, None]
    return (num / den).sum(axis=1)

# ---------------------------------------------------------------
# Simulation of a configuration
# ---------------------------------------------------------------
def simulation(p, k, W_rif=None, folder=FOLDER, verbose=True):
    """
    Modal analysis + damping + FRF of the p-configuration

    W_rif: reference elastic modes (only w) for the MAC; if None the reference configuration is used
    p: Parameter dictionary
    k: Number of the simulation
    W_rif: Reference modes
    """
    os.makedirs(folder, exist_ok=True)    # This row creates the folder for the results

    # Values of the variables for the current simulation
    l, E, I = p["l"], p["E"], p["I"]
    m1, m2, m3, m4 = p["m1"], p["m2"], p["m3"], p["m4"]

    masses = np.array([m1, m2, m2, m3, m2, m4, m2, m3, m2, m2, m1])
    m = np.zeros(2 * n_nodes); m[0::2] = masses      
    M = np.diag(m)                                 # M matrix
    K = assemble_K(n_nodes, E, I, l)                # K matrix

    # Guyan condensation
    iw = np.arange(0, 2*n_nodes, 2); it = iw + 1
    K_ww = K[np.ix_(iw, iw)] 
    K_wt = K[np.ix_(iw, it)]
    K_tw = K[np.ix_(it, iw)]
    K_tt = K[np.ix_(it, it)]
    M_ww = M[np.ix_(iw, iw)]
    K_red = K_ww - K_wt @ np.linalg.solve(K_tt, K_tw)   # Reduced stiffness matrix of Guyan condensation

    # Generalized eigenvalue problem
    lam, W = sl.eigh(K_red, M_ww)
    lam = np.clip(lam, 0, None)
    omega = np.sqrt(lam)                # Angular frequency w
    f = omega / (2*np.pi)               # Frequency f
    Theta = -np.linalg.solve(K_tt, K_tw @ W)
    Phi = np.zeros((2*n_nodes, n_nodes)); Phi[iw, :] = W; Phi[it, :] = Theta
    types = [classify(W[:, r]) for r in range(n_nodes)]

    # Modal damping
    rigid = omega < 1e-3 * omega.max()
    elastic = np.where(~rigid)[0]
    zeta = np.where(rigid, 0.0, ZETA_EL)                        # 0% damping on the rigid modes and 2% on the elastic ones
    C_red = M_ww @ W @ np.diag(2 * zeta * omega) @ W.T @ M_ww   # Damping matrix

    if verbose:
        print(f"\n=== Simulation {k} ===  " + "  ".join(f"{c}={v:.4g}" for c, v in p.items()))
        for r in range(n_nodes):
            print(f"mode {r+1:2d}:  f = {f[r]:7.2f} Hz   {types[r]}")

    W_el = W[:, elastic]
    if W_rif is None:
        W_rif = W_el
    mac_mat = np.asarray(mac_matrix(W_rif, W_el))           # Computes the MAC matrix
    mac_tr, idx = compute_mac(W_rif, W_el)                  # Output: MAC of the mode paired and index of the pairing
    mac_tr, idx = np.asarray(mac_tr), np.asarray(idx)
    inversion = bool(np.any(idx != np.arange(len(idx))))
    if verbose:
        print("MAC:", np.round(mac_tr, 4))
        print("Inversion of the modes!" if inversion else "No inversion of the modes")

    # Notice that a lot of plots are generated. Therefore these are not shown but a folder renamed "results" is created.
    # All the plots are in this folder
    # Plot of the first 5 modes
    nodes = np.arange(1, n_nodes + 1)
    fig, ax = plt.subplots(figsize=(9, 4))
    markers = ["o", "s", "D", "v", "^"]
    for j, r in enumerate(elastic[:5]):
        phi = W[:, r] / np.max(np.abs(W[:, r]))
        phi = phi * np.sign(phi[-1]) if phi[-1] != 0 else phi
        ax.plot(nodes, phi, marker=markers[j], label=f"mode {r+1} ({f[r]:.2f} Hz)")
    ax.axvline(6, color="grey", ls=":", lw=1)
    ax.set_xticks(nodes)
    ax.set_xlabel("node index (1 = left tip, 6 = fuselage, 11 = right tip)")
    ax.set_ylabel("normalised displacement")
    ax.set_title(f"Modes – simulation {k}")
    ax.legend(ncol=3, fontsize=8, loc="lower center")
    plt.tight_layout()
    plt.savefig(os.path.join(folder, f"modes_{k}.png"), dpi=150)
    plt.close(fig)

    # FRF
    Om = 2 * np.pi * np.linspace(0.5, 130, 6000)
    H_left = frf(W, omega, zeta, 3, 3, Om)
    H_both = H_left + frf(W, omega, zeta, 3, 7, Om)

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.semilogy(Om / (2*np.pi), np.abs(H_left), label="Vertical force only on node 4")
    ax.semilogy(Om / (2*np.pi), np.abs(H_both), "--", label="Vertical force on both the engines (forces in phase)")
    for r in elastic:
        ax.axvline(f[r], color="grey", ls=":", lw=0.8)
    ax.set_xlabel("Frequency [Hz]")
    ax.set_ylabel("|w₄ / F₀|  [m/N]")
    ax.set_title(f"FRF at node 4 – simulation {k}, ζ = {ZETA_EL:.0%}")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(folder, f"FRF_{k}.png"), dpi=150)
    plt.close(fig)

    # Save results
    np.savez(os.path.join(folder, f"results_cessna_{k}.npz"),
             **p, f=f, omega=omega, W=W, Theta=Theta, Phi=Phi, type=np.array(types),
             zeta=zeta, elastics=elastic, mac_matrix=mac_mat, mac_traced=mac_tr,
             idx=idx, inversion=inversion, Om=Om, H_left=H_left, H_both=H_both)

    return dict(k=k, parameters=p, f=f, W=W, W_el=W_el, Phi=Phi, type=types, elastics=elastic,
                mac_matrix=mac_mat, mac_traced=mac_tr, idx=idx, inversion=inversion)

# ---------------------------------------------------------------
# REFERENCE CONFIGURATION + RANDOM VARIABLES
# ---------------------------------------------------------------
def param_var(n_casuals=N_CASUALS, seed=SEED, folder=FOLDER):
    rif = simulation(RIF, 1, folder=folder)             # simulation 1 = reference
    results = [rif]
    rng = np.random.default_rng(seed)
    for k in range(2, n_casuals + 2):                       # these are the other simulations
        p = param_generator(rng)
        results.append(simulation(p, k, W_rif=rif["W_el"], folder=folder))

    # CSV
    el = rif["elastics"]
    with open(os.path.join(folder, "summary.csv"), "w", newline="") as fcsv:
        wr = csv.writer(fcsv, delimiter=";")
        wr.writerow(["sim"] + list(RIF.keys()) + [f"f{r+1}_Hz" for r in el]
                    + ["MAC_min", "inversion", "pairing (modes ref -> currents)"])
        for r in results:
            abb = " ".join(f"{el[i]+1}->{r['elastics'][j]+1}" for i, j in enumerate(r["idx"]))
            wr.writerow([r["k"]] + [f"{r['parameters'][c]:.6g}" for c in RIF]
                        + [f"{r['f'][i]:.3f}" for i in r["elastics"]]
                        + [f"{r['mac_traced'].min():.4f}", r["inversion"], abb])


if __name__ == "__main__":
    param_var()