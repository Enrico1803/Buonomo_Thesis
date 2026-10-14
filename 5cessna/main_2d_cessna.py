import numpy as np
import scipy.linalg as sl
import matplotlib.pyplot as plt

def check(name, ok):
    print(("✅ " if ok else "❌ ") + name + ("" if ok else "check again"))

np.set_printoptions(precision=3, suppress=True, linewidth=140)
# Precision stabilisce quante cifre decimali mostrare quando NumPy stampa i numeri in formato decimale
# Suppress serve a evitare la notazione scientifica per i numeri molto piccoli o grandi
# Linewidth imposta la larghezza massima della riga prima che NumPy vada a capo

plt.rcParams.update({
    "figure.dpi": 110,
    "axes.grid": True,
    "font.size": 13,          # dimensione base di tutto il testo
    "axes.titlesize": 15,     # titolo del grafico
    "axes.labelsize": 14,     # etichette degli assi
    "xtick.labelsize": 12,    # numeri sull'asse x
    "ytick.labelsize": 12,    # numeri sull'asse y
    "legend.fontsize": 12,    # legenda
    "lines.linewidth": 2.0,   # spessore di default delle curve (default: 1.5)
    "grid.linewidth": 0.6,    # spessore della griglia
}) # Serve a impostare opzioni grafiche predefinite di Matplotlib

l, E, I = 1.8, 70e9, 8.0e-5
m1, m2, m3, m4 = 45.0, 60.0, 120.0, 420.0

m = np.array([m1, 0, m2, 0, m2, 0, m3, 0, m2, 0, m4, 0, m2, 0, m3, 0, m2, 0, m2, 0, m1, 0])  # lumped masses, from left tip to right tip (11 values)

n_nodi = 11
n = len(m)
M = np.diag(m)              # Matrice di massa (per questa struttura ha elementi solo sulla diagonale)

def assemble_K(n_nodi, E, I, l):
    N = n                   # gdl del problema
    K = np.zeros((N, N))    # matrice di rigidezza con all'inizio soli 0
    ke = E*I/l**3 * np.array([[ 12,    6*l,  -12,    6*l ],
                              [ 6*l, 4*l**2, -6*l, 2*l**2],
                              [-12,   -6*l,   12,   -6*l ],
                              [ 6*l, 2*l**2, -6*l, 4*l**2]])
    for e in range(n_nodi - 1):         # Assemblaggio
        dofs = slice(2*e, 2*e + 4)      # w_e, θ_e, w_e+1, θ_e+1
        K[dofs, dofs] += ke
    return K

K = assemble_K(n_nodi, E, I, l)
# print (K)
print(f"n = {n} DOF,  total mass = {m.sum():.0f} kg")

rank_K = np.linalg.matrix_rank(K)
print("rank(K) =", rank_K, " (n =", n, ")")

try:
    check("K is symmetric", np.allclose(K, K.T))    # allclose: Returns True if two arrays are element-wise equal within a tolerance.
except Exception as e:
    print("❌ not finished yet:", e)

# Guyan condensation -----------------------------------------------
iw = np.arange(0, 2*n_nodi, 2)     # indici w
it = np.arange(1, 2*n_nodi, 2)     # indici θ

# Blocchi delle matrici M e K (np.ix_ estrae righe e colonne indicate)
K_ww = K[np.ix_(iw, iw)]
K_wt = K[np.ix_(iw, it)]
K_tw = K[np.ix_(it, iw)]
K_tt = K[np.ix_(it, it)]

M_ww = M[np.ix_(iw, iw)]           # = diag delle 11 masse

K_red = K_ww - K_wt @ np.linalg.solve(K_tt, K_tw)   # Matrice di rigidezza ridotta di guyan

# Eigenvalue problem ------------------------------------------------
lam, W = sl.eigh(K_red, M_ww)       
lam = np.clip(lam, 0, None)         # The rigid-body eigenvalue is ~1e-10 (due to round-off), clip to 0
omega = np.sqrt(lam)                # rad/s
f = omega / (2*np.pi)               # Hz

Theta = -np.linalg.solve(K_tt, K_tw @ W)

# Classificazione di modi simmetrici e antisimmetrici -------------------------
def classify(v, tol=1e-6):
    if np.allclose(v, v[::-1], atol=tol):  return "symmetric"
    if np.allclose(v, -v[::-1], atol=tol): return "antisymmetric"
    return "?"

for r in range(n_nodi):
    print(f"mode {r+1:2d}:  omega = {omega[r]:8.2f} rad/s   f = {f[r]:7.2f} Hz   {classify(W[:, r]):13s}")


# Plot ------------------------------------------------------------
# in ax.plot forniamo solo i valori nodali.
# Matplot, dunque, prende questi valori nodali e li unisce con segmenti retti. 
# La rappresentazione lineare all'interno dell'elemento però è solo di Matplot, negli elementi di EB
# lo spostamento interno deriva dal polinomio cubico di Hermite quindi stai già supponendo che dentro l’elemento la deformata sia cubica.
nodes = np.arange(1, n_nodi + 1)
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
plt.savefig("modi_cessna.png", dpi=150)
plt.show(block=False)

# Modal M and K ---------------------------------------------------------------
M_modal = W.T @ M_ww @ W            # Matrice di massa modale (diagonale)
K_modal = W.T @ K_red @ W           # Matrice di rigidezza modale (diagonale)

check("WᵀM_wwW = I", np.allclose(M_modal, np.eye(n_nodi), atol=1e-8))
check("WᵀK_redW = diag(ω²)", np.allclose(K_modal, np.diag(omega**2), atol=1e-6*omega.max()**2))

Phi = np.zeros((n, n_nodi))
Phi[iw, :] = W
Phi[it, :] = Theta          

check("ΦᵀMΦ = I", np.allclose(Phi.T @ M @ Phi, np.eye(n_nodi), atol=1e-8))
check("ΦᵀKΦ = diag(ω²)", np.allclose(Phi.T @ K @ Phi, np.diag(omega**2), atol=1e-6*omega.max()**2))

# Smorzamento modale ----------------------------------------------------------
zeta_el = 0.02                              # Smorzamento del 2% su ogni modo
rigid = omega < 1e-3 * omega.max()          # Riconosce i modi rigidi
zeta = np.where(rigid, 0.0, zeta_el)        # Quando il modo è rigido il valore dello smorzamento è nullo. Altrimenti 0.02

C_red = M_ww @ W @ np.diag(2 * zeta * omega) @ W.T @ M_ww           # Matrice di smorzamento C
check("WᵀCW diagonale", np.allclose(W.T @ C_red @ W, np.diag(2 * zeta * omega)))

def frf(W, omega, zeta, i, j, Om):          # Frequency Response Function
    """Spostamento w al nodo i per forza unitaria armonica al nodo j."""
    num = W[i, :] * W[j, :]
    den = omega**2 - Om[:, None]**2 + 2j * zeta * omega * Om[:, None]
    return (num / den).sum(axis=1)

Om = 2 * np.pi * np.linspace(0.5, 130, 6000)                        # griglia di frequenze dello scuotitore
H_left = frf(W, omega, zeta, 3, 3, Om)                              # forza del solo motore sx
H_both = H_left + frf(W, omega, zeta, 3, 7, Om)                     # viene aggiunta la forza del motore dx

# Plot della FRF --------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9, 4))
ax.semilogy(Om / (2 * np.pi), np.abs(H_left), label="forza solo motore sx")
ax.semilogy(Om / (2 * np.pi), np.abs(H_both), "--", label="forza su entrambi i motori (in fase)")
for r in np.where(~rigid)[0]:
    ax.axvline(f[r], color="grey", ls=":", lw=0.8)
ax.set_xlabel("Frequenza [Hz]");
ax.set_ylabel("|w₄ / F₀|  [m/N]")
ax.set_title(f"FRF al nodo 4 (dove c'è il motore sx), ζ = {zeta_el:.0%}")
ax.legend(); 
plt.tight_layout(); 
plt.savefig("FRF_cessna.png", dpi=150); 
plt.show()

