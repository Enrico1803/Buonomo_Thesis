"""
Goland wing Flutter.

Model:
    Structure: the wing is modeled as a Cantilever beam with bending and torsion, FE elements with cubic Hermite function for bending and linear functions for torsion
    Aerodynamics: Strip theory with Theodorsen
    Flutter: Modal reduction using n_modes

    y in [0, ell]           y is the coordinate along the span
    h(y, t)                 h is the vertical displacement. Positive when towards the bottom.
    theta(y, t)             torsional rotation, positive when the wing pitches up
    a                       EA position wrt mid chord. Position measured using half coords ([-1, +1])
    x_theta                 distanze between CG and EA measured in half chords
    tau = U t / b           adimensional time
    k = Im(p) = omega b / U  reduceed frequency     


Flutter equation in modal coordinates:
    q = Phi eta:
    [p^2 A2 + p A1(k) + A0(k)] eta = 0
    A2 = I - pi rho b^2 S2
    A1 = (b/U) C - pi rho b^2 S1(k)
    A0 = (b/U)^2 diag(omega^2) - pi rho b^2 S0(k)
where Sr = Phi^T [ (Mar)hh Shh + b (Mar)ht Sht + b (Mar)th Sth + b^2 (Mar)tt Stt ] Phi

"""

from functools import partial

import numpy as np
import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
import matplotlib.pyplot as plt
from scipy.special import kv            # Bessel functions for Theodorsen function
from scipy.optimize import brentq       # Method to identify the 0 of a function in a certain range

jax.config.update("jax_enable_x64", True)

np.set_printoptions(precision=4, suppress=True, linewidth=140)
plt.rcParams.update({
    "figure.dpi": 110, "axes.grid": True, "font.size": 13, "axes.titlesize": 15,
    "axes.labelsize": 14, "xtick.labelsize": 12, "ytick.labelsize": 12,
    "legend.fontsize": 12, "lines.linewidth": 2.0, "grid.linewidth": 0.6,
})


# ---------------------------------------------------------------------------
# 1. Wing datas
# ---------------------------------------------------------------------------
def goland_parameters(**changes):
    """
    Nominal datas of Goland wing.

    Input: Variations to the nominal values
    Output: Dictionary with all the parameters        
    """

    par = {
        "ell": 6.096,           # half-span [m]
        "c": 1.8288,            # chord [m]
        "EI": 9.77e6,           # bending stiffness [N m^2]
        "GJ": 0.99e6,           # torsional stiffness [N m^2]
        "m": 35.71,             # mass per unit length of span [kg/m]
        "I_theta": 8.64,        # torsional inertia around EA per unit length of span [kg m]
        "x_ea": 0.33,           # EA position (c/3 from LE)
        "x_cg": 0.43,           # CG position (0.43c from LE)
        "rho": 1.02,            # air density [kg/m^3]

        "zeta": 0.0,            # for modal damping. Must be equal for all the modes
    }

    par.update(changes)                                       # Modifications in the parameters
    par["b"] = par["c"] / 2.0                                   # b = c /2 is the half-chord
    par["a"] = 2.0 * par["x_ea"] - 1.0                          # a is the EA position (measured in half chords)
    par["x_theta"] = 2.0 * (par["x_cg"] - par["x_ea"])          # x_theta is the distance between EA and CG. Positive when CG is behing EA
    par["S_theta"] = par["m"] * par["b"] * par["x_theta"]       # S_theta is the static moment per unit of length [kg]
    
    return par


# ---------------------------------------------------------------------------
# 2. Finite Element: Shape functions and element matrices
# ---------------------------------------------------------------------------
def element_matrices(l):
    """
    This function writes the element matrices without adding EI and GJ.

    Kb  = int N_h''^T N_h'' dy        , must be multiplied by EI 
    Kt  = int N_theta'^T N_theta' dy  , must be multiplied by GJ

    Shh = int N_h^T N_h dy
    Sht = int N_h^T N_theta dy
    Stt = int N_theta^T N_theta dy 

    Where:
    Nh = jnp.array([1 - 3 * s**2 + 2 * s**3, l * (s - 2 * s**2 + s**3), 3 * s**2 - 2 * s**3, l * (-s**2 + s**3)])
    Nt = jnp.array([1 - s, s])

    Input: element length l
    Output: matrices Kb, Kt, Shh, Sht, Stt
    """
    Kb = jnp.array([[12, 6 * l, -12, 6 * l],
                    [6 * l, 4 * l**2, -6 * l, 2 * l**2],
                    [-12, -6 * l, 12, -6 * l],
                    [6 * l, 2 * l**2, -6 * l, 4 * l**2]]) / l**3
    Kt = jnp.array([[1.0, -1.0], [-1.0, 1.0]]) / l

    Shh = l / 420.0 * jnp.array([[156, 22 * l, 54, -13 * l],
                                 [22 * l, 4 * l**2, 13 * l, -3 * l**2],
                                 [54, 13 * l, 156, -22 * l],
                                 [-13 * l, -3 * l**2, -22 * l, 4 * l**2]])
    Sht = l * jnp.array([[7 / 20, 3 / 20],
                         [l / 20, l / 30],
                         [3 / 20, 7 / 20],
                         [-l / 30, -l / 20]])
    Stt = l / 6.0 * jnp.array([[2.0, 1.0], [1.0, 2.0]])

    return {"Kb": Kb, "Kt": Kt, "Shh": Shh, "Sht": Sht, "Stt": Stt}


# ---------------------------------------------------------------------------
# 3. Assembly + Constraints 
# ---------------------------------------------------------------------------
def assembly(par, n_el):
    """
    This function builds the global matrices and removes the d.o.f's where there are constraints.

    d.o.f's: q = [h_0, beta_0, theta_0, h_1, beta_1, theta_1, ...]

    Input: parameters of the strucure and number of elements
    Output: Dictionary with K, M, Shh, Sht, Sth, Stt and the coordinates of the nodes along the span
    """
    l = par["ell"] / n_el                                                   # length of each element
    Me = element_matrices(l)                                                # Kb, Kt, Shh, Sht, Stt
    n_dof = 3 * (n_el + 1)
    e = jnp.arange(n_el)
    gdl_h = jnp.stack([3 * e, 3 * e + 1, 3 * e + 3, 3 * e + 4], axis=1)
    gdl_t = jnp.stack([3 * e + 2, 3 * e + 5], axis=1)

    def somma(block, rows, columns):
        # This function has in input the element matrices and their position. Makes the assembly.
        G = jnp.zeros((n_dof, n_dof))
        return G.at[rows[:, :, None], columns[:, None, :]].add(jnp.broadcast_to(block, (n_el,) + block.shape))

    G = {
        "Kb": somma(Me["Kb"], gdl_h, gdl_h),
        "Kt": somma(Me["Kt"], gdl_t, gdl_t),
        "Shh": somma(Me["Shh"], gdl_h, gdl_h),
        "Sht": somma(Me["Sht"], gdl_h, gdl_t),
        "Stt": somma(Me["Stt"], gdl_t, gdl_t),
    }
    G["Sth"] = G["Sht"].T # S_theta_h = S_h_theta^T 

    # G is a dictionary composed by all the global matrices of the structure

    G = {nome: A[3:, 3:] for nome, A in G.items()}      # This is a cantilever beam. The rows and columns of the first node (0) are erased.

    K = par["EI"] * G["Kb"] + par["GJ"] * G["Kt"]
    M = (par["m"] * G["Shh"] + par["S_theta"] * (G["Sht"] + G["Sth"])
         + par["I_theta"] * G["Stt"] )
    return {"K": K, "M": M, "Shh": G["Shh"], "Sht": G["Sht"], "Sth": G["Sth"], "Stt": G["Stt"],
            "y": np.linspace(0.0, par["ell"], n_el + 1), "n_el": n_el}


# ---------------------------------------------------------------------------
# 4. Modes of the structure (only structural dynamics, no aerodynamics)
# ---------------------------------------------------------------------------
def structural_modes(fem, par, n_modes=None):
    """
    This function solves K phi = omega^2 M phi with modes normalized wrt the mass (phi^T M phi = I) .

    Output: angular frequency omega, eigenvectors Phi and cinetic energy related to torsion of each mode
    """
    K, M = fem["K"], fem["M"]
    L = jnp.linalg.cholesky(M)                                  # L such that: M = L L^T --> K phi = lambda L L^T phi
    X = jsl.solve_triangular(L, K, lower=True)                  # X = L^-1 K
    A = jsl.solve_triangular(L, X.T, lower=True)                # A = L^-1 K L^-T (since K is symmetric: K^T = K)
    A = 0.5 * (A + A.T)                                         # erase round-offs
    w2, Y = jnp.linalg.eigh(A)                                  # Standard eigenvalue problem
    Phi = jsl.solve_triangular(L.T, Y, lower=False)             # phi = L^-T y. phi are the eigenvalues of the structure (normalized wrt mass)

    if n_modes is not None:
        w2, Phi = w2[:n_modes], Phi[:, :n_modes]                  # it is possible to keep only the first eigenmodes and eigenvectors
        
    piu_grande = Phi[jnp.argmax(jnp.abs(Phi), axis=0), jnp.arange(Phi.shape[1])]
    Phi = Phi * jnp.sign(piu_grande)

    T_h = par["m"] * jnp.einsum("ij,ik,kj->j", Phi, fem["Shh"], Phi)                    # For every mode the kinetic energy related to bending is computed
    T_t = par["I_theta"] * jnp.einsum("ij,ik,kj->j", Phi, fem["Stt"], Phi)              # For every mode the kinetic energy related to bending is computed
    return {"omega": jnp.sqrt(w2), "Phi": Phi, "torsional_part": T_t / (T_h + T_t)}


def modes_names(torsional_part):
    """
    This function determines if a certain mode is related mainly to bending (bend. kin. en. > 50%) or to torsion (tors. kin. en. >50%)
    """
    n_f = n_t = 0                           
    nomi = []
    for q in np.asarray(torsional_part):
        if q > 0.5:
            n_t += 1
            nomi.append(f"{n_t}ª torsion")
        else:
            n_f += 1
            nomi.append(f"{n_f}ª bending")
    return nomi


# ---------------------------------------------------------------------------
# 5. Theodorsen function in JAX
# ---------------------------------------------------------------------------
def theodorsen_np(k):
    """
    C(k) = K1(ik) / (K0(ik) + K1(ik))
    K0 and K1 are Bessel functions of the 2° order.
    For k -> 0 also C(k) -> 1.
    C(k) -> 0.5 for k -> inf.

    Input: reduced frequency
    Output: theodorsen function C(k)
    """ 
    k = np.maximum(np.asarray(k, dtype=float), 1e-8)
    K0 = kv(0, 1j * k)                              # Bessel function order 0
    K1 = kv(1, 1j * k)                              # Bessel function order 1
    return np.asarray(K1 / (K0 + K1), dtype=np.complex128)

def theodorsen(k):
    return jax.pure_callback(theodorsen_np, jax.ShapeDtypeStruct(jnp.shape(k), jnp.complex128), k,
                             vmap_method="broadcast_all")

# ---------------------------------------------------------------------------
# 6. Aerodynamic matrices
# ---------------------------------------------------------------------------
def aero_matrices(k, a):
    """
    [-L; M] = pi rho b^2 U^2 E [p^2 Ma2 + p Ma1 + Ma0] E [h; theta],   E = diag(1/b, 1)

    Input: reduced frequency k and EA postion 
    Output: 3 aerodynamics matrices (Ma2, Ma1, Ma0)
    """
    C = theodorsen(k)
    e = 0.5 - a                 # Distance computed in semichords: EA - 3/4 chord
    f = 0.5 + a                 # distance computed in semichords: EA - 1/4 chord

    Ma2 = jnp.array([[-1.0, a],
                     [a, -(1 / 8 + a**2)]], dtype=jnp.complex128)                           # Apparent mass
    Ma1 = jnp.array([[-2.0 * C, -1.0 - 2.0 * C * e], 
                     [2.0 * f * C, -e + 2.0 * f * C * e]])                                  # Aerodynamic damping 
    Ma0 = jnp.array([[0.0 * C, -2.0 * C], 
                     [0.0 * C, 2.0 * f * C]])                                               # Aerodynamic stiffness
    return Ma2, Ma1, Ma0


def stripes(Ma, S, b):
    """
    The aerodynamic strip forces are integrated along the span.
    
        S_r = (Ma)hh Shh + b (Ma)ht Sht + b (Ma)th Sth + b^2 (Ma)tt Stt
    
    S is a disctionary with Shh, Sht, Sth, Stt (globals or already projected on the modes).
    """
    return Ma[0, 0] * S["Shh"] + b * Ma[0, 1] * S["Sht"] + b * Ma[1, 0] * S["Sth"] + b**2 * Ma[1, 1] * S["Stt"]


# ---------------------------------------------------------------------------
# 7. Modal Model
# ---------------------------------------------------------------------------
def modal_model(par, n_el=40, n_modes=6):
    """
    This function builds the model. 
    In order to do that it assembles the matrices, computes the modes (without aerodynamics) and projects the matrices on the modes
        S_rs_modale = Phi^T S_rs Phi

    Normalizing with respect to the mass: Phi^T M Phi = I e Phi^T K Phi = diag(omega^2).

    Output: reduced model, complete FEM and the modes of the structure

    """
    fem = assembly(par, n_el)                       # output of this line: K, M, the S matrices (all globals)
    modi = structural_modes(fem, par, n_modes)         # output of this line: angular frequency omega, eigenvectors Phi and cinetic energy related to torsion of each mode. ALL THESE QUANTITIES ARE REDUCED
    Phi = modi["Phi"]                               # the modes are estracted from the dictionary
    project = lambda S: Phi.T @ S @ Phi            # This line does the modal projection: S^cap = phi^T S phi.
    
    mod = {                                         
        "omega": modi["omega"],
        "zeta": jnp.broadcast_to(jnp.asarray(par["zeta"], dtype=float), modi["omega"].shape),
        "Shh": project(fem["Shh"]), "Sht": project(fem["Sht"]),
        "Sth": project(fem["Sth"]), "Stt": project(fem["Stt"]),
        "b": par["b"],
        "rho": par["rho"],
        "a": par["a"]
    }
    return mod, fem, modi


def flutter_matrices(U, k, mod):
    """
    Input: Speed of the air U, reduced frequency k and modal reduced model
    Output: Matrices A2, A1(k), A0(k) of flutter equation in modal coordinates: A_r ^cap = phi^T A_r phi
    
    Modal damping: Phi^T C Phi = diag(2 zeta omega).
    Modes normalized wrt mass
    """
    b = mod["b"]
    Ma2, Ma1, Ma0 = aero_matrices(k, mod["a"])   # 3 aerodynamic matrices computed at the reduced frequency k
    n = mod["omega"].shape[0]                   # Number of modes considered

    A2 = jnp.eye(n) - jnp.pi * mod["rho"] * b**2 * stripes(Ma2, mod, b)                                             # eye(n) is phi^T M phi = I
    A1 = (b / U) * jnp.diag(2.0 * mod["zeta"] * mod["omega"]) - jnp.pi * mod["rho"] * b**2 * stripes(Ma1, mod, b)
    A0 = (b / U) ** 2 * jnp.diag(mod["omega"] ** 2) - jnp.pi * mod["rho"] * b**2 * stripes(Ma0, mod, b)
    return A2, A1, A0


# ---------------------------------------------------------------------------
# 8. Eigenvalue problem and MAC
# ---------------------------------------------------------------------------
def eigenvalues(U, k, mod):
    """
    The quadratic eigenvalue problem can be linearized in state form as:

        [[0, I], [-A2^-1 A0, -A2^-1 A1]] z = p z    where    z = [eta; p eta]:
    
    This is a 2nm * 2nm matrix and it has 2nm eigenvalues.
    
    Only the nm eigenvalues with the biggest immaginary part are kept.

    Input: flow speed, reduced frequency and dictionary of the reduced model
    Output: eigenvalues and modal shapes
    """
    A2, A1, A0 = flutter_matrices(U, k, mod)
    n = A2.shape[0]
    A = jnp.block([[jnp.zeros((n, n)), jnp.eye(n)],
                   [-jnp.linalg.solve(A2, A0), -jnp.linalg.solve(A2, A1)]])     # A is the state matrix
    p_tutti, z_tutti = jnp.linalg.eig(A)                                        # 2nm eigenvalues and eigenvectors of A 
    chosen = jnp.argsort(p_tutti.imag)[-n:]                                     # Only the eigenvalues and the correspondent eigenvectors with a positive Im part are kept
    p = p_tutti[chosen]
    eta = z_tutti[:n, chosen]                                                   # First n components of z
    eta = eta / jnp.linalg.norm(eta, axis=0)                                    # Normalized wrt the biggest value
    return p, eta



def mac_pairing(phi_rif, phi_corr):
    """
    MAC procedure: the pair with the max MAC is identified and the rows and columns are erased. Procedure done N times. 

    Input: phi della configurazione precedente e phi della configurazione corrente
    Output: MAC dei modi abbinati (N,) e indice idx (N,) del modo corrente abbinato a ogni riferimento.
    """
    mac = jnp.abs(phi_rif.conj().T @ phi_corr) ** 2 / (jnp.sum(jnp.abs(phi_rif) ** 2, axis=0) * jnp.sum(jnp.abs(phi_corr) ** 2, axis=0))
                # MAC matrix

    lavoro = jax.lax.stop_gradient(mac)                 # the choice of the pair doesn't have any derivative
    N, n_col = mac.shape                                
    idx = jnp.zeros(N, dtype=int)                       
    for _ in range(N):
        pos = jnp.argmax(lavoro)
        i, j = pos // n_col, pos % n_col
        idx = idx.at[i].set(j)
        lavoro = lavoro.at[i, :].set(-1.0).at[:, j].set(-1.0)
    return mac[jnp.arange(N), idx], idx                 # MAC of every pair and vector with all the pairs


# ---------------------------------------------------------------------------
# 9. PK method
# ---------------------------------------------------------------------------
@partial(jax.jit, static_argnames=("tol", "max_iter"))
def pk(U, k_iniz, eta_rif, mod, tol=1e-10, max_iter=100):
    """
    PK procedure is done separately for every mode j and every speed U.
    
    Input: flow speed U, initial supposition of k, eta_rif (n x n, columns = modes), reduced modal model
    Output: p (n,), eta (n x n, columns = modes), k (n,), MAC (n,), iterations (n,), convergence (n,)
    """
    n = k_iniz.shape[0]

    def un_modo(j):
        def continua(stato):
            it, k, dk = stato[0], stato[1], stato[2]
            return (it < max_iter) & (dk >= tol * jnp.maximum(1.0, k))

        def passo(stato):
            it, k = stato[0], stato[1]
            p, eta = eigenvalues(U, k, mod)                  # eigenvalues con C(k) del modo j
            mac, idx = mac_pairing(eta_rif, eta)
            c = idx[j]                                      # autovalore abbinato al modo j
            k_nuovo = jnp.maximum(p[c].imag, 1e-8)
            return it + 1, k_nuovo, jnp.abs(k_nuovo - k), p[c], eta[:, c], mac[j]

        stato0 = (jnp.array(0), k_iniz[j], jnp.array(jnp.inf), jnp.array(0j),
                  jnp.zeros(n, dtype=jnp.complex128), jnp.array(0.0))
        it, k, dk, p, eta, mac = jax.lax.while_loop(continua, passo, stato0)
        return p, eta, k, mac, it, dk < tol * jnp.maximum(1.0, k)

    p, eta, k, mac, it, conv = jax.vmap(un_modo)(jnp.arange(n))
    return p, eta.T, k, mac, it, conv


@partial(jax.jit, static_argnames=("tol", "max_iter"))
def scansione_velocita(U_vec, k_iniz, eta_rif, mod, tol=1e-10, max_iter=100):
    """
    The PK procedure is done for all the velocities. 
    The k and shapes computed at the speed Ui are the starting point at speed Ui+1
    """
    def passo(stato, U):
        k, eta = stato
        p, eta_n, k_n, mac, it, conv = pk(U, k, eta, mod, tol=tol, max_iter=max_iter)
        return (k_n, eta_n), (p, eta_n, k_n, mac, it, conv)

    _, uscite = jax.lax.scan(passo, (k_iniz, eta_rif), U_vec)
    return uscite


def rapporto_singolare(U, k, mod):
    """Controllo al flutter (sezione 10.3): sigma_min / sigma_max di F = -k^2 A2 + i k A1 + A0."""
    A2, A1, A0 = flutter_matrices(U, k, mod)
    s = jnp.linalg.svd(-k**2 * A2 + 1j * k * A1 + A0, compute_uv=False)
    return float(s[-1] / s[0])


# ---------------------------------------------------------------------------
# 10. Scansione in velocita' e ricerca del flutter
# ---------------------------------------------------------------------------
def flutter_study(mod, U_vec, mac_minimo=0.9, verbose=True):
    """
    1. At the first speed: k_j = omega_j b / U_0 and the starting modes are those obtained without aerodynamics (only structural dynamics)
    2. PK procedure at every speed
    3. omega = k U / b [rad/s],     sigma = Re(p) U / b,      g = 2 Re(p) / Im(p);
    4. Flutter is obtained when Re(p_j) goes from having negatives to positive values.

    Output: dictionary with the results for every speed and mode and flutter point list.
    """
    U_vec = np.asarray(U_vec, dtype=float)
    b = mod["b"]
    n = mod["omega"].shape[0]
    k0 = mod["omega"] * b / U_vec[0]
    eta0 = jnp.eye(n, dtype=jnp.complex128)

    P, ETA, Kred, MAC, IT, CONV = map(np.asarray, scansione_velocita(jnp.asarray(U_vec), k0, eta0, mod))

    if verbose:
        for i, j in zip(*np.where(~CONV)):
            print(f"  attenzione: p-k non convergente per il modo {j + 1} a U = {U_vec[i]:.2f} m/s")
        if MAC.min() < mac_minimo:
            i, j = np.unravel_index(np.argmin(MAC), MAC.shape)
            print(f"  attenzione: MAC = {MAC[i, j]:.3f} (modo {j + 1}, U = {U_vec[i]:.2f} m/s) -> ridurre il passo")

    omega = Kred * U_vec[:, None] / b
    sigma = P.real * U_vec[:, None] / b
    g = 2.0 * P.real / np.maximum(P.imag, 1e-12)

    flutter = []
    for j in range(n):
        for i in np.where((P.real[:-1, j] < 0) & (P.real[1:, j] >= 0))[0]:
            def re_p(U, i=i, j=j):
                return float(pk(U, Kred[i], ETA[i], mod)[0][j].real)

            U_F = brentq(re_p, U_vec[i], U_vec[i + 1], xtol=1e-10)
            _, eta, k, _, _, _ = pk(U_F, Kred[i], ETA[i], mod)
            k_F = float(k[j])
            flutter.append({"U_F": U_F, "k_F": k_F, "omega_F": k_F * U_F / b, "modo": j,
                            "eta_F": np.asarray(eta[:, j]), "sigma_ratio": rapporto_singolare(U_F, k_F, mod)})
    flutter.sort(key=lambda f: f["U_F"])

    return {"U": U_vec, "p": P, "eta": ETA, "k": Kred, "omega": omega, "sigma": sigma, "g": g,
            "mac": MAC, "iter": IT, "conv": CONV, "omega0": np.asarray(mod["omega"]), "flutter": flutter}


# ---------------------------------------------------------------------------
# 11. Divergence
# ---------------------------------------------------------------------------
def divergence(par, fem):
    """
    When p ->0: K=0 and C(0) = 1. 
    Divergence occurs when: Kq = pi rho U^2 S0(0) q --> S0(0) q = lambda K q    where    lambda = 1 / (pi rho U^2)

    Output: dictionary with U_D,  q_d, shape theta(y) normalized with the tip value
    """
    b, rho = par["b"], par["rho"]

    f = 0.5 + par["a"]
    Ma0 = jnp.array([[0.0, -2.0], [0.0, 2.0 * f]])                  # Ma0 with C = 1

    S0 = stripes(Ma0, fem, b)
    lam, shapes = np.linalg.eig(np.asarray(jnp.linalg.solve(fem["K"], S0)))
    valids = np.where(np.isfinite(lam.real) & (lam.real > 1e-12) & (np.abs(lam.imag) < 1e-9 * np.abs(lam.real)))[0]
    if len(valids) == 0:
        return None
    i = valids[np.argmax(lam.real[valids])]
    U_D = np.sqrt(1.0 / (np.pi * rho * lam.real[i]))                # From lambda = 1 / (pi rho U^2) the divergence speed can be derived
    q_D = 0.5 * rho * U_D**2

    theta = np.concatenate([[0.0], shapes[2::3, i].real])
    return {"U_D": float(U_D),  "q_D": float(q_D), "theta": theta / theta[-1]}


# ---------------------------------------------------------------------------
# 12. Shape along the span
# ---------------------------------------------------------------------------
def shape_along_span(d):
    """
    This function is necessary for the plot.
    It takes a vector of d.o.f's and identifies h, beta and theta at the nodes. 
    """
    d = np.concatenate([np.zeros(3, dtype=np.asarray(d).dtype), np.asarray(d)])
    return d[0::3], d[1::3], d[2::3]            # ::3 means "every 3"


# ---------------------------------------------------------------------------
# 13. Plots
# ---------------------------------------------------------------------------
def grafici(ris, modi, fem, par, div=None, title="", file=None, n_plot=None):
    """
    4 plots: diagramma V-omega, diagramma V-g, root locus (s = p U / b) e forma del modo di flutter.
    n_plot: quanti modi disegnare (None = tutti quelli tracciati).
    """
    U = ris["U"]
    n = ris["omega"].shape[1] if n_plot is None else n_plot
    nomi = modes_names(modi["torsional_part"])
    fl = ris["flutter"]
    div_in_scala = div is not None and div["U_D"] <= U[-1]

    # Figura 1: V-omega
    fig1, ax1 = plt.subplots(figsize=(10, 6), layout="constrained")
    for j in range(n):
        ax1.plot(U, ris["omega"][:, j], label=f"mode {j + 1} ({nomi[j]})")
    for f in fl:
        ax1.plot(f["U_F"], f["omega_F"], "ko")
        ax1.annotate(f"U_F = {f['U_F']:.2f} m/s\nω_F = {f['omega_F']:.2f} rad/s", (f["U_F"], f["omega_F"]),
                     xytext=(8, 8), textcoords="offset points")
    if div_in_scala:
        ax1.axvline(div["U_D"], color="k", ls="--", lw=1.2, label=f"divergence U_D = {div['U_D']:.1f} m/s")
    ax1.set_xlabel("U [m/s]")
    ax1.set_ylabel("ω [rad/s]")
    ax1.set_title("Diagram V-ω")
    ax1.legend()

    # Figura 2: V-g
    fig2, ax2 = plt.subplots(figsize=(10, 6), layout="constrained")
    for j in range(n):
        ax2.plot(U, ris["g"][:, j], label=f"mode {j + 1} ({nomi[j]})")
    for f in fl:
        ax2.plot(f["U_F"], 0.0, "ko")
        ax2.annotate(f"U_F = {f['U_F']:.2f} m/s", (f["U_F"], 0.0), xytext=(8, 8), textcoords="offset points")
    ax2.axhline(0.0, color="grey", lw=0.8)
    if div_in_scala:
        ax2.axvline(div["U_D"], color="k", ls="--", lw=1.2, label=f"divergence U_D = {div['U_D']:.1f} m/s")
    g = ris["g"][:, :n]
    ax2.set_ylim(max(g.min(), -0.5), max(g.max(), 0.0) + 0.1)    # la 1ª flessione diventa molto smorzata
    ax2.set_xlabel("U [m/s]")
    ax2.set_ylabel("g = 2 Re(p)/Im(p)")
    ax2.set_title("Diagram V-g   (g < 0 -> stable mode)")
    ax2.legend()

    # Figura 3: luogo delle radici in variabili dimensionali, s = p U / b = sigma + i omega
    fig3, ax3 = plt.subplots(figsize=(10, 6), layout="constrained")
    for j in range(n):
        linea, = ax3.plot(ris["sigma"][:, j], ris["omega"][:, j], label=f"mode {j + 1} ({nomi[j]})")
        ax3.plot(ris["sigma"][0, j], ris["omega"][0, j], "o", color=linea.get_color(), mfc="none")
        ax3.plot(ris["sigma"][-1, j], ris["omega"][-1, j], "s", color=linea.get_color(), mfc="none")
    for f in fl:
        ax3.plot(0.0, f["omega_F"], "ko")
        ax3.annotate(f"U_F = {f['U_F']:.2f} m/s", (0.0, f["omega_F"]), xytext=(8, 8), textcoords="offset points")
    ax3.axvline(0.0, color="grey", lw=0.8)
    ax3.set_xlabel("Re(s) = σ [1/s]   (σ < 0 -> stable mode)")
    ax3.set_ylabel("Im(s) = ω [rad/s]")
    ax3.set_title(f"Root Locus, U ranges from {U[0]:.0f} (o) to {U[-1]:.0f} (□) m/s")
    ax3.legend()

    figure = [fig1, fig2, fig3]
    nomi_file = ["V_omega", "V_g", "root_locus"]

    # Figura 4: forma del modo di flutter, d = Phi eta_F, normalizzata a theta = 1 all'estremita'
    if fl:
        f = fl[0]
        d = np.asarray(modi["Phi"]) @ f["eta_F"]
        h, _, theta = shape_along_span(d)
        h, theta = h / theta[-1], theta / theta[-1]
        y = fem["y"]
        fig4, ax4 = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
        ax4[0].plot(y, h.real / par["b"], label="Re")
        ax4[0].plot(y, h.imag / par["b"], "--", label="Im")
        ax4[0].set_xlabel("y [m]")
        ax4[0].set_ylabel("h / b")
        ax4[0].set_title("Flessione")
        ax4[0].legend()
        ax4[1].plot(y, theta.real, label="Re")
        ax4[1].plot(y, theta.imag, "--", label="Im")
        ax4[1].set_xlabel("y [m]")
        ax4[1].set_ylabel("θ (θ all'estremità = 1)")
        ax4[1].set_title("Torsione")
        ax4[1].legend()
        fig4.suptitle(f"Modo di flutter: U_F = {f['U_F']:.2f} m/s, ω_F = {f['omega_F']:.2f} rad/s")
        figure.append(fig4)
        nomi_file.append("modo_flutter")

    if title:
        for fig in figure[:3]:
            fig.suptitle(title, fontsize=11)
    if file:
        import os
        base, ext = os.path.splitext(file)
        for nome, fig in zip(nomi_file, figure):
            fig.savefig(f"{base}_{nome}{ext or '.png'}", dpi=150, bbox_inches="tight")
            print(f"salvata: {base}_{nome}{ext or '.png'}")
    return figure


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
if __name__ == "__main__":

    STUDIO_CONVERGENZA = True      # True: The number of elements and modes is changed. OTHERWISE False

    par = goland_parameters()

    n_el, n_modes = 40, 6

    U_vec = np.arange(10.0, 200.0 + 1e-9, 2.0)        # Velocity from 10 to 200 m/s.

    print(f"The parameters of this configuration are: a = {par['a']:.3f},  x_theta = {par['x_theta']:.3f},   "
          f"S_theta = {par['S_theta']:.4f} kg, , r^2 = {par['I_theta'] / (par['m'] * par['b']**2):.4f}")


    # Computation of the structural dynamics modes
    mod, fem, modi = modal_model(par, n_el, n_modes)
    nomi = modes_names(modi["torsional_part"])
    print(f"\n The modes of the structure without aerodynamics with {n_el} elements are:")
    for j in range(n_modes):
        print(f"  mode {j + 1}: omega = {float(modi['omega'][j]):8.2f} rad/s ({float(modi['omega'][j]) / (2 * np.pi):6.2f} Hz)"
              f"   torsional energy = {100 * float(modi['torsional_part'][j]):3.0f}%   {nomi[j]}")


    # Flutter study
    ris = flutter_study(mod, U_vec)
    IT = ris["iter"]
    print(f"\n Min value of the MAC computed among 1 iteration and the following one of the PK: {ris['mac'].min():.6f}")
    print(f" Number of PK iterations (all the velocities and modes): {IT.sum()}. MAC number for a certain mode: {IT.max(axis=0)}")
    for f in ris["flutter"]:
        print(f"Flutter (mode {f['modo'] + 1}, {nomi[f['modo']]}): U_F = {f['U_F']:.3f} m/s, "
              f"omega_F = {f['omega_F']:.3f} rad/s ({f['omega_F'] / (2 * np.pi):.3f} Hz), k_F = {f['k_F']:.4f} " )
    if not ris["flutter"]:
        print(" No flutter in this range of velocity.")


    # Divergence
    div = divergence(par, fem)
    if div is None:
        print("No divergence")
    else:
        print(f"Divergence: U_D = {div['U_D']:.2f} m/s , q_D = {div['q_D']:.0f} Pa")

    candidati = [("flutter", f["U_F"]) for f in ris["flutter"]]
    if div is not None:
        candidati.append(("divergence", div["U_D"]))
    if candidati:
        tipo, U_crit = min(candidati, key=lambda c: c[1])
        print(f"Critical instability: {tipo} at U = {U_crit:.2f} m/s")

    if STUDIO_CONVERGENZA:  # Convergence study.
        N_ELEMENTS = [5, 10, 15, 20, 30, 40, 60, 80]
        N_MODES = [2, 3, 4, 5, 6, 8, 10]

        # Vectors for results
        UF_elementi = []
        fF_elementi = []
        UF_modi = []
        fF_modi = []

        print("\n Convergence wrt the number of elements (always model reduced with 6 modes):")
        for ne in N_ELEMENTS:
            mod_ne = modal_model(par, ne, 6)[0]
            ris_ne = flutter_study(mod_ne, U_vec, verbose=False)

            if ris_ne["flutter"]:
                flutter_ne = ris_ne["flutter"][0]
                UF_elementi.append(flutter_ne["U_F"])
                fF_elementi.append(flutter_ne["omega_F"] / (2.0 * np.pi))
                print(f"  {ne:3d} elements: U_F = {flutter_ne['U_F']:.2f} m/s, "
                      f"f_F = {flutter_ne['omega_F'] / (2.0 * np.pi):.3f} Hz")
            else:
                UF_elementi.append(np.nan)
                fF_elementi.append(np.nan)
                print(f"  {ne:3d} elements: no flutter in this range of speed.")

        print("\n Convergence wrt the number of modes (always 40 elements):")
        for nm in N_MODES:
            mod_nm = modal_model(par, 40, nm)[0]
            ris_nm = flutter_study(mod_nm, U_vec, verbose=False)

            if ris_nm["flutter"]:
                flutter_nm = ris_nm["flutter"][0]
                UF_modi.append(flutter_nm["U_F"])
                fF_modi.append(flutter_nm["omega_F"] / (2.0 * np.pi))
                print(f"  {nm:3d} modes: U_F = {flutter_nm['U_F']:.2f} m/s, "
                      f"f_F = {flutter_nm['omega_F'] / (2.0 * np.pi):.3f} Hz")
            else:
                UF_modi.append(np.nan)
                fF_modi.append(np.nan)
                print(f"  {nm:3d} modes: no flutter in this range of speed.")

    grafici(ris, modi, fem, par, div)
    plt.show()