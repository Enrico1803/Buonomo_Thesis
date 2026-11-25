""""
This is the final version of this exercise. 

2D model: 11-node Euler-Bernoulli beam with lumped masses. D.o.f's per node: vertical displacement w and bending rotation θ

3D model: A torsional d.o.f is added to each node (so 3 in total). There are now 3 rigid-body modes: plunge, roll and pitch.
        Each elastic mode is labelled symmetric/antisymmetric with respect to the fuselage
        A parametric study necessary to identify mode crossing and mode veering is also performed.
        GJ is varied from 20% to 200% of its nominal value, for two cases: e =0 (bending and torsion are uncoupled) and e = 0.10c (bending and torsion are coupled)

"""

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
# DATAS
# =============================================================================
l, E, I = 1.8, 70e9, 8.0e-5
m1, m2, m3, m4 = 45.0, 60.0, 120.0, 420.0
masses = np.array([m1, m2, m2, m3, m2, m4, m2, m3, m2, m2, m1])   # 11 masses, from left tip to right tip
n_nodes = 11

nu = 0.33                          # Poisson coefficient
G  = E / (2 * (1 + nu))            # Shear modulus  [Pa]

# The wingbox has a rectangular shape (b x h). From the exercise I know the moment of inertia. 
# Given a certain h, then, I can find b such that: b = 12 * I / h**3
h = 0.15                                                    # wingbox height [m]
b = 12 * I / h**3                                           # wingbox width [m]
J = b * h**3 * (1/3 - 0.21 * (h/b) * (1 - (h/b)**4 / 12))   
GJ = G * J                                                  # torsional stiffness [N m^2]

# Section geometry
c     = 1                          # chord [m]
x_ea  = 0.35 * c                   # EA position. Measured from the LE
x_cg  = 0.45 * c                   # CG position. Measured from the LE 
e_nom = x_cg - x_ea                # CG - EA distanza. Positive if the CG is behind
r_a   = 0.25 * c                   # Inertia radius around the EA 
I_a   = masses * r_a**2            # Torsional moment of inertia [kg m^2]

zeta_el = 0.02                     # 2% Modal Damping

print(f"G = {G/1e9:.1f} GPa, wingbox dimensions: {b:.3f} x {h:.3f} m, J = {J:.3e} m^4")
print(f"EI = {E*I:.3e} N m^2, GJ = {GJ:.3e} N m^2, chord = {c} m, e (distance CG - EA)= {e_nom:.3f} m")

# =============================================================================
# MATRICES
# =============================================================================
def assemble_Kb(n_nodi, E, I, l):
    """
    Bending. D.o.f's: w and θ for each node.
    """
    N = 2 * n_nodes
    K = np.zeros((N, N))
    ke = E*I/l**3 * np.array([[ 12,    6*l,  -12,    6*l ],
                              [ 6*l, 4*l**2, -6*l, 2*l**2],
                              [-12,   -6*l,   12,   -6*l ],
                              [ 6*l, 2*l**2, -6*l, 4*l**2]])    # Element bending stiffness matrix
    for el in range(n_nodi - 1):
        dofs = slice(2*el, 2*el + 4)            # w_e, θ_e, w_e+1, θ_e+1
        K[dofs, dofs] += ke
    return K

def assemble_Kt(n_nodi, GJ, l):
    """
    Torsion. D.o.f: phi for each node.
    """
    K = np.zeros((n_nodi, n_nodi))
    ke = GJ / l * np.array([[ 1, -1],
                            [-1,  1]])  # Element torsion stiffness matrix
    for el in range(n_nodi - 1):
        K[el:el+2, el:el+2] += ke
    return K


# Guyan condensation of the bending behavior .
# Necessary because in the mass matrix all the rows related to theta are =0. M is therefore singular
# w: Vertical Displacement;     theta: Bending rotation;     phi: Torsional rotation
Kb = assemble_Kb(n_nodes, E, I, l)              # Kb is a [22x22]
iw = np.arange(0, 2*n_nodes, 2)                 # d.o.f's associated to vertical displacements
it = np.arange(1, 2*n_nodes, 2)                 # d.o.f's associared to bending rotations

Kb_red = Kb[np.ix_(iw, iw)] - Kb[np.ix_(iw, it)] @ np.linalg.solve(Kb[np.ix_(it, it)], Kb[np.ix_(it, iw)])  # Reduced stiffness matrix derived from Guyan condensation


def assemble_M(e):
    """
    Condensed mass matrix 22x22 rather than 33x33.
    Necessary because as already said the maxx matrix is singular and it's necessary to reduce the stiffness matrix of the bending with Guyan condensation
    """
    return np.block([[np.diag(masses),       np.diag(-masses * e)],
                     [np.diag(-masses * e),  np.diag(I_a)]])

def model(GJ_factor=1.0, e=e_nom):
    """
    This function solves the eigenvalue generalized problem. 
    GJ_factor multiplies the torsional stiffness. it is necessary to reduce the torsional stiffness of the current simulation.
    """
    Kt = assemble_Kt(n_nodes, GJ_factor * GJ, l)
    K  = sl.block_diag(Kb_red, Kt)                  # K is a diagonal matrix with Kb_red and Kt on its diagonal. diagonal because there is no coupling between bending and torsion
    M  = assemble_M(e)                              # Mass matrix
    lam, Q = sl.eigh(K, M)                          # Q: are the 22x22 modes normalized wrt the mass
    lam = np.clip(lam, 0, None)
    omega = np.sqrt(lam)                            # Angular Frequency of each mode

    U_t = np.einsum("ir,ij,jr->r", Q[n_nodes:], Kt, Q[n_nodes:])          # Torsional strain energy fraction for each mode (0 = pure bending, 1 = pure torsion)
    tors = np.divide(U_t, lam, out=np.zeros_like(lam), where=lam > 1e-6 * lam.max())
    return dict(K=K, M=M, Kt=Kt, omega=omega, f=omega/(2*np.pi), Q=Q, tors=tors)

def classify(q, tol=1e-6):
    """
    This function classifies the modes in symmetric and anti-symmetric ones.
    This function receives in inpu a modal shape and a tollerance. 
    The mode is symmetric if w and phi are simmetric wrt the fuselaege, antisimmetric if the modes change sign.
    """
    q = q / np.max(np.abs(q))                     # We normalize the modal shape by dividing it by the maximum value of its components.
    w, ph = q[:n_nodes], q[n_nodes:]              # The modal vector is divided into 2 parts (the first 11 components are associated with w; the last 11 with torsional rotations).
    if np.allclose(w, w[::-1], atol=tol) and np.allclose(ph, ph[::-1], atol=tol):    return "symmetric"
    if np.allclose(w, -w[::-1], atol=tol) and np.allclose(ph, -ph[::-1], atol=tol):  return "antisymmetric"
    return "?"

def displacement_points(Q):
    """
    Vertical displacement both at the LE and TE of each node.
    Q containts both vertical displacements and torsional rotations (radiants).
    """
    w, ph = Q[:n_nodes], Q[n_nodes:]
    w_LE = w + x_ea * ph               # Vertical displacement at LE 
    w_TE = w - (c - x_ea) * ph         # Vertical displacement at TE
    return np.vstack([w_LE, w_TE])     # (22 x n_modes)

# =============================================================================
# 1) NOMINAL CONFIGURATION
# =============================================================================
nom = model()
f, omega, Q, M, K = nom["f"], nom["omega"], nom["Q"], nom["M"], nom["K"]
n = len(f)

rigid = omega < 1e-3 * omega.max()              # 3 RB modes
elastic = np.where(~rigid)[0]

print(f"\nThere are {rigid.sum()} RB modes. ")          # Prints the number of RB modes

for r in range(n):
    tipo = "T" if nom["tors"][r] > 0.5 else "F"
    print(f" The mode {r+1:2d} has a frequency of  f = {f[r]:7.2f} Hz   {classify(Q[:, r])}   "
          f"{'rigid' if rigid[r] else tipo}   (torsional energy {100*nom['tors'][r]:3.0f} %)")

print("K is symmetric if the following word is True: ", np.allclose(K, K.T))
print("M is positive defined if the following word is True: ", np.all(np.linalg.eigvalsh(M) > 0))
print("The modes are normalized with respect to the mass (QᵀMQ = I) if the following word is True: ", np.allclose(Q.T @ M @ Q, np.eye(n), atol=1e-8))
print("QᵀKQ = diag(ω²) works if the following word is True: ", np.allclose(Q.T @ K @ Q, np.diag(omega**2), atol=1e-6*omega.max()**2))

zeta = np.where(rigid, 0.0, zeta_el)                        # 2% modal damping on the elastic modes. 0% modal damping on the rigid ones
C = M @ Q @ np.diag(2 * zeta * omega) @ Q.T @ M             # Damping matrix



# Plot of the first 6 modes: bending w (on top) and torsion phi (bottom) -----------------------------------------------
nodes = np.arange(1, n_nodes + 1)
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
for r in elastic[:6]:
    q = Q[:, r] / np.max(np.abs(Q[:, r]))
    tipo = "T" if nom["tors"][r] > 0.5 else "F"
    lab = f"mode {r+1} ({f[r]:.1f} Hz, {classify(Q[:, r])}-{tipo})"
    ax1.plot(nodes, q[:n_nodes], marker="o", label=lab)
    ax2.plot(nodes, q[n_nodes:], marker="o", label=lab)
for ax in (ax1, ax2):
    ax.axvline(6, color="grey", ls=":", lw=1)
ax1.set_ylabel("w (normalized)")
ax2.set_ylabel("φ (normalized)")
ax2.set_xticks(nodes)
ax2.set_xlabel("node index (1 = left tip, 6 = fuselage, 11 = right tip)")
ax1.legend(ncol=2, fontsize=9)
plt.tight_layout()
plt.show(block=False) 

def frf(Q, omega, zeta, i, j, Om):
    """"
    FRF: Displacement at node 4 due to a vertical force at the same node
    
    Q: Modal shapes matrix; 
    omega: angular frequency vector; 
    zeta: damping vector;
    i: d.o.f index at which the response is computed;
    j: d.o.f index at which the force is applied;
    om: excitation pulse vector
    """
    return (Q[i, :] * Q[j, :] / (omega**2 - Om[:, None]**2 + 2j * zeta * omega * Om[:, None])).sum(axis=1)

Om = 2 * np.pi * np.linspace(0.5, 130, 6000)        # 6000 pulse values between 0.5 and 130 
H = frf(Q, omega, zeta, 3, 3, Om)                   # H for all these values

#Plot --------------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9, 4))
ax.semilogy(Om / (2*np.pi), np.abs(H))
for r in elastic:
    ax.axvline(f[r], color="grey", ls=":", lw=0.8)
ax.set_xlabel("Frequency [Hz]"); ax.set_ylabel("|w_4 / F_0|  [m/N]")
ax.set_title(f"FRF at node 4, ζ = {zeta_el:.0%}")
ax.set_xlim(0, 150)
plt.tight_layout()
plt.show(block=False)

# =============================================================================
# 2) PARAMETRIC STUDY: GJ spans from 20% to 200%
# =============================================================================
from matplotlib.collections import LineCollection

fattori = np.linspace(0.2, 2.0, 1001)     # GJ spans from 20% to 200% of the nominal value
f_max   = 200

def simmetry(q):
    """
    Input: q is a modal shap
    The output function is 1 if the mode is symmetric and -1 if the mode is antisymmetric.
    """
    q_rifl = np.concatenate([q[:n_nodes][::-1], q[n_nodes:][::-1]])
    return 1 if np.linalg.norm(q + q_rifl) > np.linalg.norm(q - q_rifl) else -1

# The following cycle performs the parametric study 2 times (it changes the eccentricity value e)
for e, nome_file in [(0.0, "sweep_GJ_e0.png"), (e_nom, "sweep_GJ_e010.png")]:
    F, T, MAC = [], [], []                  # 3 lists: frequencies, torsional values and MAC of the modes followed
    for p, fg in enumerate(fattori):
        res = model(GJ_factor=fg, e=e)                                          # Output: K, M, Kt, omega, f=omega/(2*np.pi), Q, tors
        el  = np.where(res["omega"] > 1e-3 * res["omega"].max())[0]             # only elastic mdoes
        phi = displacement_points(res["Q"][:, el])                              

        if p == 0:
            ordine = np.arange(len(el))
            mac_ok = np.ones(len(el))
            fam    = [simmetry(res["Q"][:, r]) for r in el]
        else:
            # I match each mode (the form from the previous step) to the most similar current mode.
            mac_ok, ordine = compute_mac(phi_prec, phi, unique_pairing=True)
            mac_ok, ordine = np.asarray(mac_ok), np.asarray(ordine)

        phi_prec = phi[:, ordine]            # reordered forms
        F.append(res["f"][el][ordine]); T.append(res["tors"][el][ordine]); MAC.append(mac_ok)

        # Crossing: Two consecutive modes have swapped places
        if p > 0:
            before, later = np.argsort(F[-2]), np.argsort(F[-1])
            for k in np.where(before != later)[0]:
                a, b = before[k], later[k]
                if a < b and F[-1][a] < f_max:
                    print(f"e = {e/c:.2f} c | GJ = {fg:.3f}: crossing between the modes {a} and {b} "
                          f"({F[-1][a]:.2f} / {F[-1][b]:.2f} Hz)")

    F, T, MAC = np.array(F), np.array(T), np.array(MAC)
    p_min, k_min = np.unravel_index(np.argmin(MAC), MAC.shape)
    print(f"e = {e/c:.2f} c | min value of the MAC during the tracking = {MAC.min():.3f} "
          f"(mode followed {k_min}, GJ = {fattori[p_min]:.3f}, {F[p_min, k_min]:.2f} Hz)\n")


    # Plot
    fig, ax = plt.subplots(figsize=(11, 6.5), constrained_layout=True)
    for k in range(F.shape[1]):
        if F[:, k].min() > f_max:
            continue
        punti = np.column_stack([fattori, F[:, k]]).reshape(-1, 1, 2)
        seg = LineCollection(np.concatenate([punti[:-1], punti[1:]], axis=1),
                            cmap="coolwarm", norm=plt.Normalize(0, 1), linewidths=4)
        seg.set_array(0.5 * (T[:-1, k] + T[1:, k]))
        ax.add_collection(seg)
        ax.plot(fattori, F[:, k], "-" if fam[k] == 1 else "--", color="k", lw=1.0)

    ax.set_title(f"Frequency value with respect to GJ  (e = {e/c:.2f} c)")
    ax.set_xlabel("GJ / GJ nominal")
    ax.set_ylabel("Frequency [Hz]")
    ax.set_xlim(fattori[0], fattori[-1]); ax.set_ylim(0, f_max)
    ax.plot([], [], "k-", label="symmetric");  ax.plot([], [], "k--", label="antisymmetric")
    ax.legend(loc="upper left")
    fig.colorbar(seg, ax=ax, label="torsional energy  (0 = bending, 1 = torsion)")
    plt.savefig(nome_file, dpi=150)

plt.show()