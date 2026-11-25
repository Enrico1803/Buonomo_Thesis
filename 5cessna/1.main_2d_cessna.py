"""
With respect to the exercise given, in this script a second d.o.f regarding the bending of each beam in its plane is added.

Previously the stiffness of the system was given by a series of springs. Now this stiffness is substituted by the one of the EB beams.

A modal damping has also been added
"""

import numpy as np
import scipy.linalg as sl
import matplotlib.pyplot as plt

np.set_printoptions(precision=3, suppress=True, linewidth=140) 
# Precision states how many decimal digits should be used when NumPy writes the number
# Suppress is necessary for very small or big numbers 
# Linewidth is necesssary for the max width of the each row

plt.rcParams.update({
    "figure.dpi": 110,
    "axes.grid": True,
    "font.size": 13,
    "axes.titlesize": 15,
    "axes.labelsize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12,
    "lines.linewidth": 2.0,
    "grid.linewidth": 0.6,    
}) # Graphical options for Matplotlib

# -------------------------------------------------------------
# Datas and Lumped Diagonal Mass Matrix
# -------------------------------------------------------------
l, E, I = 1.8, 70e9, 8.0e-5
m1, m2, m3, m4 = 45.0, 60.0, 120.0, 420.0

m = np.array([m1, 0, m2, 0, m2, 0, m3, 0, m2, 0, m4, 0, m2, 0, m3, 0, m2, 0, m2, 0, m1, 0])  # lumped masses, from left tip to right tip (11 values)

n_nodes = 11
M = np.diag(m)              # Mass matrix



# -------------------------------------------------------------
# Stiffness matrix K
# -------------------------------------------------------------
def assemble_K(n_nodes, E, I, l):
    N = len(m)                          # d.o.f's of the problem
    K = np.zeros((N, N))                # Global stiffness matrix

    ke = E*I/l**3 * np.array([[ 12,    6*l,  -12,    6*l ],
                              [ 6*l, 4*l**2, -6*l, 2*l**2],
                              [-12,   -6*l,   12,   -6*l ],
                              [ 6*l, 2*l**2, -6*l, 4*l**2]])    # EB element stiffness matrix
    
    for e in range(n_nodes - 1):         # Assembly
        dofs = slice(2*e, 2*e + 4)       # w_e, θ_e, w_e+1, θ_e+1
        K[dofs, dofs] += ke
    return K

K = assemble_K(n_nodes, E, I, l)
# print (K)                              
print(f"The system has {len(m)} DOF. Its total mass is = {m.sum():.0f} kg")
print("The rank of K matrix is =", np.linalg.matrix_rank(K), " (n =", len(m), ")")

print ("K is symmetric if the following word is True. If it states False something might be wrong: ", np.allclose(K, K.T))    # allclose: Returns True if two arrays are element-wise equal within a tolerance.


# ---------------------------------------------------------
# Guyan condensation 
# ---------------------------------------------------------
iw = np.arange(0, 2*n_nodes, 2)     # w indices
it = np.arange(1, 2*n_nodes, 2)     # θ indices

# M and K submatrices
K_ww = K[np.ix_(iw, iw)]
K_wt = K[np.ix_(iw, it)]
K_tw = K[np.ix_(it, iw)]
K_tt = K[np.ix_(it, it)]

M_ww = M[np.ix_(iw, iw)]

K_red = K_ww - K_wt @ np.linalg.solve(K_tt, K_tw)   # Reduced stiffness matrix in Guyan formula



# ---------------------------------------------------------
# Eigenvalue problem, Symmetric and antisymmetric modes 
# ---------------------------------------------------------
lam, W = sl.eigh(K_red, M_ww)       
lam = np.clip(lam, 0, None)         # The rigid-body eigenvalue is ~1e-10 (due to round-off), clip to 0
omega = np.sqrt(lam)                # rad/s
f = omega / (2*np.pi)               # Hz

Theta = -np.linalg.solve(K_tt, K_tw @ W)

def classify(v, tol=1e-6):
    if np.allclose(v, v[::-1], atol=tol):  return "symmetric"
    if np.allclose(v, -v[::-1], atol=tol): return "antisymmetric"
    return "?"

for r in range(n_nodes):
    print(f"mode {r+1:2d}:  omega = {omega[r]:8.2f} rad/s   f = {f[r]:7.2f} Hz   {classify(W[:, r]):13s}")


# ------------------------------------------------------------
# Mode Shapes Plots (whole wing, not halfspan)
# ------------------------------------------------------------
 
# ax.plot takes the nodal values and Matplot interpolates linearly among these values. 
# the linear representation is only of Matplot. EB elements use Hermite cubic functions and then the displacement inside each element is cubic
nodes = np.arange(1, n_nodes + 1)
fig, ax = plt.subplots(figsize=(9, 4))
markers = ["o", "s", "D", "v", "^"]
for j, r in enumerate(range(2, 7)): 
    phi = W[:, r] / np.max(np.abs(W[:, r]))
    phi = phi * np.sign(phi[-1]) if phi[-1] != 0 else phi   # same sign convention at right tip
    ax.plot(nodes, phi, marker=markers[j], label=f"mode {r+1} ({f[r]:.2f} Hz)")
ax.axvline(6, color="grey", ls=":", lw=1)
ax.set_xticks(nodes)
ax.set_xlabel("node index (1 = left tip, 6 = fuselage, 11 = right tip)")
ax.set_ylabel("normalised displacement")
ax.legend(ncol=3, fontsize=8, loc="lower center")
plt.tight_layout()
plt.show(block=False)

# ---------------------------------------------------------------
# Modal M and K 
# ---------------------------------------------------------------
M_modal = W.T @ M_ww @ W            # Modal mass matrix
K_modal = W.T @ K_red @ W           # Modal stiffness matrix

print("If everything works WᵀM_wwW = I. If the following word is True this works, otherwise it does not: ", np.allclose(M_modal, np.eye(n_nodes), atol=1e-8))
print("If everything works WᵀK_redW = diag(ω²). If the following word is True this works, otherwise it does not: ", np.allclose(K_modal, np.diag(omega**2), atol=1e-6*omega.max()**2))

Phi = np.zeros((len(m), n_nodes))
Phi[iw, :] = W
Phi[it, :] = Theta          

print("If everything works ΦᵀMΦ = I. If the following word is True this works, otherwise it does not:", np.allclose(Phi.T @ M @ Phi, np.eye(n_nodes), atol=1e-8))
print("If everything works ΦᵀKΦ = diag(ω²). If the following word is True this works, otherwise it does not:", np.allclose(Phi.T @ K @ Phi, np.diag(omega**2), atol=1e-6*omega.max()**2))

# ---------------------------------------------------------------
# Modal Damping
# ---------------------------------------------------------------
zeta_el = 0.02                              # 2% damping on each mode
rigid = omega < 1e-3 * omega.max()          # Necessary to identify RB modesRiconosce i modi rigidi
zeta = np.where(rigid, 0.0, zeta_el)        # For RB modes the damping is null.

C_red = M_ww @ W @ np.diag(2 * zeta * omega) @ W.T @ M_ww           # Damping matrix C


def frf(W, omega, zeta, i, j, Om):          # Frequency Response Function
    """
    The FRF tells me the displacament w at node i when there is a unit harmonic force at node j. 
    """
    num = W[i, :] * W[j, :]
    den = omega**2 - Om[:, None]**2 + 2j * zeta * omega * Om[:, None]
    return (num / den).sum(axis=1)

Om = 2 * np.pi * np.linspace(0.5, 130, 6000)
H_left = frf(W, omega, zeta, 3, 3, Om)                              # Force applied only on node 3
H_both = H_left + frf(W, omega, zeta, 3, 7, Om)                     # Force applied on both nodes 3 and 7 

# ---------------------------------------------------------------
# FRF Plot
# ---------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9, 4))
ax.semilogy(Om / (2 * np.pi), np.abs(H_left), label="Force applied only on left engine solo motore sx")
ax.semilogy(Om / (2 * np.pi), np.abs(H_both), "--", label="Force applied on both engines (in phase)")
for r in np.where(~rigid)[0]:
    ax.axvline(f[r], color="grey", ls=":", lw=0.8)
ax.set_xlabel("Frequency [Hz]")
ax.set_ylabel("|w₄ / F₀|  [m/N]")
ax.set_title(f"FRF at node 4 (where there is the left engine), ζ = {zeta_el:.0%}")
ax.legend(); 
plt.tight_layout(); 
plt.show()

