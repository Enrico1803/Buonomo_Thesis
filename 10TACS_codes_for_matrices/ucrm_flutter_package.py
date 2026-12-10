"""
ucrm_flutter_package.py contains the tools to compute the flutter speed of the uCRM-9 wing.

This file should NOT be run on its own. It is imported by flutter_analysis.py.

Functions:
  1. isa(...)                       given a certain altitude, identifies the density of the air and the speed of sound.
  2. modal_model(...)               builds the reduced (modal) model used by all the other functions
     load_modal_model(...)          the same, reading the file Qhh_*.npz saved by extract_AIC_Qhh.py
  3. aero_matrices(...)             real part QR(k) and "damping part" QI(k)/k of Qhh at any k
  4. flutter_matrices(...)          A2, A1(k), A0(k) of the flutter equation
  5. eigenvalues(...)               eigenvalues and eigenvectors of the flutter equation (state space)
  6. mac_pairing(...)               pairing of the modes with the MAC
  7. pk(...)                        p-k iterations at one speed
  8. speed_sweep(...)               p-k at all the speeds
  9. flutter_study(...)             speed sweep + flutter points (Re(p) from - to +) refined with brentq
 10. divergence(...)                static divergence from Qhh(k = 0)
 11. participation(...)             weight of every structural mode in the flutter mode
 12. nodal_displacements(...)       one translation of the structural modes at some grids (for the plots)
 13. plots(...)                     V-f, V-g, root locus, participation, flutter mode on the aerodynamic panels

Flutter equation (dimensional), modal coordinates eta ~ e^{s t}, q = rho V^2 / 2:
    [ s^2 Mhh + s Bhh + Khh - q Qhh(Ma, k) ] eta = 0
    (Qhh as in extract_AIC_Qhh.py: the generalized aerodynamic force is q Qhh eta)

Non-dimensional form, as for the Goland wing:  b = c_ref / 2 ,  p = s b / V ,  k = Im(p) = omega b / V
(multiplying by (b/V)^2 the aerodynamic term becomes q (b/V)^2 Qhh = (rho b^2 / 2) Qhh)
    [ p^2 A2 + p A1(k) + A0(k) ] eta = 0
    variant = "rodden" (p-k of MSC Nastran). Qhh = QR + i QI and, since p = i k for harmonic motion, i QI = (p/k) QI:
        A2 = Mhh
        A1 = (b/V) Bhh - (rho b^2 / 2) QI(k) / k          aerodynamic damping
        A0 = (b/V)^2 Khh - (rho b^2 / 2) QR(k)            aerodynamic stiffness (the apparent mass is inside QR)
    variant = "hassig" (classical p-k): the complex Qhh stays in the stiffness term
        A2 = Mhh ,   A1 = (b/V) Bhh ,   A0 = (b/V)^2 Khh - (rho b^2 / 2) Qhh(k)
At the flutter point (p = i k) the two variants are the same equation: same U_F and omega_F. They give a different
damping g only far from g = 0 (with "rodden" the aerodynamic damping acts as a viscous damping, as in Nastran).
"""

from functools import partial

import numpy as np
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection   # necessary to draw colored polygons (the aerodynamic panels)
from scipy.interpolate import CubicSpline           # Cubic spline, used to interpolate Qhh in k.
from scipy.optimize import brentq                   # Method to identify the 0 of a function in a certain range

jax.config.update("jax_enable_x64", True)

np.set_printoptions(precision=4, suppress=True, linewidth=140)
plt.rcParams.update({
    "figure.dpi": 110, "axes.grid": True, "font.size": 13, "axes.titlesize": 15,
    "axes.labelsize": 14, "xtick.labelsize": 12, "ytick.labelsize": 12,
    "legend.fontsize": 11, "lines.linewidth": 2.0, "grid.linewidth": 0.6,
})

RHO_0 = 1.225                                                                           # sea level density
COL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]   # colores of the modes
GREY = "#c8c8c8"                                                                      # modes that are not highlighted


# ---------------------------------------------------------------------------
# 1. Standard atmosphere
# ---------------------------------------------------------------------------
def isa(h):
    """
    This function, given a certain altitude, identifies the density of the air and the speed of sound.

    Input: altitude h [m]
    Output: density rho [kg/m^3] and speed of sound a [m/s]
    """
    R, g0, gamma = 287.05287, 9.80665, 1.4                                  # air gas constant, gravity and gamma
    if h <= 11000.0:
        T = 288.15 - 0.0065 * h                                             # linear decrease of the temperature up to 11 km of altitude
        p = 101325.0 * (T / 288.15) ** (g0 / (0.0065 * R))
    else:
        T = 216.65                                                          # constant temperature above 11 km
        p = 22632.06 * np.exp(-g0 * (h - 11000.0) / (R * T))
    return p / (R * T), np.sqrt(gamma * R * T)


# ---------------------------------------------------------------------------
# 2. Modal model
# ---------------------------------------------------------------------------
def modal_model(Mhh, Khh, Qhh, k_red, c_ref, rho, zeta=0.0, Bhh=None):
    """
    This function builds the reduced (modal) model used by all the other functions.

    Input:  Mhh, Khh   modal mass and stiffness matrices (n x n). Modes normalized wrt the mass: Mhh = phi^T M phi = I, Khh = phi^T K phi = diag(omega^2)
            Qhh        generalized aerodynamic forces (GAF) at ONE Mach number
            k_red      reduced frequencies: k = omega c_ref / (2 V)
            c_ref      reference chord (b = c_ref / 2)
            rho        air density [kg/m^3]
            zeta       modal damping (either one value for the whole structure or one value for each mode). 
            Bhh        (optional) generalized damping matrix, used instead of zeta.  Bhh = diag(2 zeta omega)

    Output: dictionary with the modal model

    The GAF Qhh are split in QR = Re(Qhh) and QD = Im(Qhh) / k. 
    QR and QD are interpolated in k with a cubic spline.
    For k > k_max the spline is not used and Qhh is extended:
        QR(k) = QR(k_max) + (k^2 - k_max^2) D2
        QD(k) = QD(k_max)
    """
    Mhh = np.asarray(Mhh, dtype=float)                                      # modal mass matrix
    Khh = np.asarray(Khh, dtype=float)                                      # modal stiffness matrix
    Qhh = np.asarray(Qhh, dtype=complex)                                    # GAF
    k = np.asarray(k_red, dtype=float)                                      # reduced frequency
    order = np.argsort(k)                                                   # output: the indices that would put k in ascending order
    k, Qhh = k[order], Qhh[order]                                           # rearrange k and Qhh in the same way

    omega = np.sqrt(np.diag(Khh) / np.diag(Mhh))                            # angular frequencies of the modes [rad/s]

    if Bhh is None:                                                         # if the damping matrix Bhh is not given
        zeta = np.broadcast_to(np.asarray(zeta, dtype=float), omega.shape)
        Bhh = np.diag(2.0 * zeta * omega * np.diag(Mhh))                    # modal damping: Phi^T C Phi = diag(2 zeta omega)

    QR = Qhh.real                                                           # real part of the GAF
    QD = np.empty_like(QR)                                                  # creation of an empty array with the same shape. has to be filled
    pos = k > 0.0
    QD[pos] = Qhh.imag[pos] / k[pos, None, None]                            # computes Im(Q)/k for all k > 0
    QD[~pos] = QD[pos][0]                                                   # for k = 0, where Im(Q)/k = 0/0, the first value of k is used

    # the 2 following lines, for each element (i,j) of the matrix, take the N values ​​Q_ij(k_1), …, Q_ij(k_N) and build a cubic spline that passes exactly through those points. 
    # Each element has its own spline, independent on the others.
    spline_R = CubicSpline(k, QR, axis=0)
    spline_D = CubicSpline(k, QD, axis=0)
    
    D2 = (QR[-1] - QR[-2]) / (k[-1] ** 2 - k[-2] ** 2)                      # slope of Re(Q) (wrt k² rather than k) between the last two points in the table

    return {"Mhh": jnp.asarray(Mhh), 
            "Khh": jnp.asarray(Khh),
            "Bhh": jnp.asarray(Bhh),
            "omega": jnp.asarray(omega),
            "b": 0.5 * float(c_ref),                                        # reference half chord
            "rho": float(rho),
            "k_tab": jnp.asarray(k),                                        # reduced frequencies of the table
            "cR": jnp.asarray(spline_R.c),                                  # spline coefficients (4, n_k - 1, n, n)
            "cD": jnp.asarray(spline_D.c),
            "D2": jnp.asarray(D2)}


def load_modal_model(path, Ma, rho, n_modes=None, zeta=0.0):
    """
    This function reads the file saved by extract_AIC_Qhh.py and builds the modal model with the first n_modes modes, at a certain Ma number
    
    The Mach number in input must be one of those used in extract_AIC_Qhh.py

    If n_modes=None all the modes are considered

    Input: path of Qhh_*.npz, Mach number, air density, number of modes, modal damping
    Output: dictionary with the modal model
    """
    d = np.load(path)
    Mach = np.atleast_1d(d["Mach"]).astype(float)
    im = int(np.argmin(np.abs(Mach - Ma)))                                  # index of the closest mach value to the one requested (makes sense if the GAF are computed for more Mach values)
    if abs(Mach[im] - Ma) > 1e-6:
        raise ValueError(f"Qhh is not computed for Ma = {Ma}. If you want it check the Ma requested in extract_AIC_Qhh.py .")
    
    n = d["Mhh"].shape[0] if n_modes is None else int(n_modes)              # states if all the modes (or just the first n_modes) are considered

    return modal_model(d["Mhh"][:n, :n], d["Khh"][:n, :n], d["Qhh"][im, :, :n, :n], d["k_red"], float(d["c_ref"]),
                       rho, zeta)


# ---------------------------------------------------------------------------
# 3. Aerodynamic matrices at any reduced frequency
# ---------------------------------------------------------------------------
def aero_matrices(k, mod):
    """
    This function computes the cubic spline function that has been buildt at the value of k requested in input.

    Input: reduced frequency k and modal model
    Output: QR(k) = Re(Qhh) and QD(k) = Im(Qhh) / k

    Notice. If:
        k_min <= k <= k_max : the GAF are computed interpolating the GAF at the known values of k
        k > k_max           : if the k requested is bigger than the max value of k used to compute the GAF matrices the growth of apparent mass is added.
                              At high k, the apparent mass dominates the real part of Qhh. This force is proportional to the acceleration and thus to ω²·h. 
                              Since Qhh is normalized by q = 0.5ρV², this component grows as (ω/V)², or as k².
    """
    kt = mod["k_tab"]
    i = jnp.clip(jnp.searchsorted(kt, k, side="right") - 1, 0, kt.shape[0] - 2)     # this line identifies the interval of the table that contains the k requested
    t = jnp.clip(k, kt[0], kt[-1]) - kt[i]                                          # distance from the start of the interval
    
    # the following lines contain the 4 coefficient of the cubic splines (both Re and Im part)
    cR = mod["cR"][:, i]
    cD = mod["cD"][:, i]
    
    QR = cR[0]*(t**3) + cR[1]*(t**2) + cR[2]*t + cR[3]
    QD = cD[0]*(t**3) + cD[1]*(t**2) + cD[2]*t + cD[3]

    QR = QR + jnp.maximum(k ** 2 - kt[-1] ** 2, 0.0) * mod["D2"]                    # only for k > k_max
    return QR, QD


# ---------------------------------------------------------------------------
# 4. Flutter matrices
# ---------------------------------------------------------------------------
def flutter_matrices(U, k, mod, variant="rodden"):
    """
    This function computes A2, A1, A0 of [p^2 A2 + p A1 + A0] eta = 0

    Input: Speed of the air, reduced frequency, modal model, variant of the p-k ("rodden" or "hassig")
    Output: Matrices A2, A1(k), A0(k)
    """
    b = mod["b"]                                                            # reference half chord: b = c/2
    c = 0.5 * mod["rho"] * b ** 2                                           # q (b/U)^2 = rho b^2 / 2

    QR, QD = aero_matrices(k, mod)
    A2 = mod["Mhh"]

    if variant == "rodden":
        A1 = (b / U) * mod["Bhh"] - c * QD
        A0 = (b / U) ** 2 * mod["Khh"] - c * QR
    elif variant == "hassig":
        A1 = (b / U) * mod["Bhh"]
        A0 = (b / U) ** 2 * mod["Khh"] - c * (QR + 1j * k * QD)
    else:
        raise ValueError(f"Unknown variant '{variant}': use 'rodden' or 'hassig'")
    
    return A2, A1, A0


# ---------------------------------------------------------------------------
# 5. Eigenvalue problem and MAC
# ---------------------------------------------------------------------------
def eigenvalues(U, k, mod, variant="rodden"):
    """
    This function solves the eigenvalue problem for the value of reduced frequency k given in input.

    The quadratic eigenvalue problem can be linearized as:

        [[0, I], [-A2^-1 A0, -A2^-1 A1]] z = p z    where    z = [eta; p eta]

    This is a 2n x 2n matrix and it has 2n eigenvalues. 
    Only the n eigenvalues with the biggest imaginary part are kept.

    Input: flow speed, reduced frequency, dictionary of the reduced model, variant of the p-k
    Output: eigenvalues and modal shapes
    """
    A2, A1, A0 = flutter_matrices(U, k, mod, variant)
    n = A2.shape[0]
    A = jnp.block([[jnp.zeros((n, n)), jnp.eye(n)],
                   [-jnp.linalg.solve(A2, A0), -jnp.linalg.solve(A2, A1)]])     # A is the state matrix
    p_all, z_all = jnp.linalg.eig(A)                                            # 2n eigenvalues and eigenvectors of A
    chosen = jnp.argsort(p_all.imag)[-n:]                                       # the n eigenvalues with the biggest Im part are kept. The other n are discarded
    p = p_all[chosen]
    eta = z_all[:n, chosen]                                                     # first n components of z
    eta = eta / jnp.linalg.norm(eta, axis=0)                                    # the eigenvectors are normalized
    return p, eta


def mac_pairing(phi_rif, phi_corr):
    """
    MAC procedure: the pair with the max MAC is identified and its row and column are erased. Procedure done N times.

    Each row is a reference mode. The current modes are on the columns

    Input: reference eigenvectors and current eigenvectors
    Output: MAC of the paired modes (N,) and index idx (N,) of the current mode paired with every reference mode
    """
    # definition of mac matrix:
    mac = jnp.abs(phi_rif.conj().T @ phi_corr) ** 2 / (jnp.sum(jnp.abs(phi_rif) ** 2, axis=0)[:, None] * jnp.sum(jnp.abs(phi_corr) ** 2, axis=0)[None, :])

    work = jax.lax.stop_gradient(mac)                                       # the choice of the pair doesn't have any derivative. mac has the differentiable MAC matrix. work has the same values but no infos regardinf the derivatives
    N, n_col = mac.shape                                                    # dimension of the MAC matrix
    idx = jnp.zeros(N, dtype=int)                                           # vector that will contain the pairings

    for _ in range(N):
        pos = jnp.argmax(work)                                              # identifies the position of the element with the highest mac value
        i, j = pos // n_col, pos % n_col                                    # identifies the coordinates of this element
        idx = idx.at[i].set(j)                          
        work = work.at[i, :].set(-1.0).at[:, j].set(-1.0)                   # set to -1 all the values of the row and column with the highest value of MAC. in this way once two modes have been paired, we prevent them from being selected again in subsequent iterations.
    return mac[jnp.arange(N), idx], idx


# ---------------------------------------------------------------------------
# 6. PK method
# ---------------------------------------------------------------------------
@partial(jax.jit, static_argnames=("variant", "tol", "max_iter"))
def pk(U, k_iniz, eta_rif, mod, variant="rodden", tol=1e-10, max_iter=100):
    """
    This function performs the PK method. 
    The procedure is done separately for every mode j at the speed U given in input.
    At a given speed U, for each mode j, one seeks for a value k such that, when the flutter equation is solved using aerodynamic matrices calculated for that k, the eigenvalue p of mode j is such that Im(p) = k.

    Input: flow speed U, initial guess of k, reference modes, reduced modal model, variant
    Output: p (n,), eta (n x n, columns = modes), k (n,), MAC (n,), iterations (n,), convergence (n,)
    """

    n = k_iniz.shape[0]                                                         # number of initial reduced frequencies

    def one_mode(j):
        def keep_going(state):                                                  # condition of the while loop for the pk method
            it, k, dk = state[0], state[1], state[2]                            # iteration counter, current k value, last variation of k
            return (it < max_iter) & (dk >= tol * jnp.maximum(1.0, k))          # goes on as long as the max number of iterations has not been reached and as long as k still varies 

        def step(state):
            it, k = state[0], state[1]                                          # iteration counter and current k value
            p, eta = eigenvalues(U, k, mod, variant)                        
            # the previous equation builds A0, A1, A2 and computes all the eigenvalues and eigenvectors of the structure for the current value of k. N.B: even if the pk analysis regards 1 mode at the time, all the modes are computed in case of mode crossing or veering 
            
            mac, idx = mac_pairing(eta_rif, eta)                                # Pairing of each reference form with a current form
            c = idx[j]                                                          # c is the eigenvalue paired with the mode j at the current iteration of pk (j is the mode considered in this "cycle" of the PK method)
            k_new = jnp.maximum(p[c].imag, 1e-8)                                # new k (the Im part of the eigenvalue c)
            return it + 1, k_new, jnp.abs(k_new - k), p[c], eta[:, c], mac[j]

        state0 = (jnp.array(0), k_iniz[j], jnp.array(jnp.inf), jnp.array(0j),
                  jnp.zeros(n, dtype=jnp.complex128), jnp.array(0.0))           # initial state: counter (=0), starting k of the mode j, aigenvalue, eigenvector, mac
        
        it, k, dk, p, eta, mac = jax.lax.while_loop(keep_going, step, state0)   # while loop in JAX (this is the true PK method. notice that here we are considering only 1 value of speed and not the whole range)

        return p, eta, k, mac, it, dk < tol * jnp.maximum(1.0, k)               # output: eigenvalue, eigenvector, k, MAC, number of iterations, boolean for convergence reached or not

    p, eta, k, mac, it, conv = jax.vmap(one_mode)(jnp.arange(n))                # cycle for all the modes
    return p, eta.T, k, mac, it, conv


@partial(jax.jit, static_argnames=("variant", "tol", "max_iter"))
def speed_sweep(U_vec, k_iniz, eta_rif, mod, variant="rodden", tol=1e-10, max_iter=100):
    """
    The PK procedure is done for all the velocities. In input in fact there is a vector of velocities rather than only 1 value.

    The shapes computed at the speed U_i are the reference of the speed U_i+1. 
    The starting k at U_i+1 is: k_i * U_i / U_i+1.
    """
    def step(state, U):
        k, eta, U_prev = state                                                      # previous velocity, k at the previous velocity, shapes at the previous velocity

        p, eta_n, k_n, mac, it, conv = pk(U, k * U_prev / U, eta, mod, variant=variant, tol=tol, max_iter=max_iter)     # pk at the velocity U. The starting k is k * U_prev / U
        
        return (k_n, eta_n, U), (p, eta_n, k_n, mac, it, conv)                      # returns two tuples: The first is the new state (given in input to the next speed). The second is the result of this speed.

    _, out = jax.lax.scan(step, (k_iniz, eta_rif, U_vec[0]), U_vec)
    return out



# ---------------------------------------------------------------------------
# 7. Speed sweep and flutter points
# ---------------------------------------------------------------------------
def flutter_study(mod, U_vec, variant="rodden", mac_min=0.9, verbose=True):
    """
    This is the function that uses flutter_analysis.py. It performs a sweep, calculates dimensional quantities and identifies the points where Re(p) moves from negative to positive.
    
    1. At the first speed: k_j = omega_j b / U_0 and the starting shapes are the structural modes (eta = I)
    2. PK procedure at every speed
    3. omega = k U / b [rad/s],     sigma = Re(p) U / b [1/s],      g = 2 Re(p) / Im(p)
    4. Flutter is obtained when Re(p_j) goes from negative to positive values. U_F is refined with brentq.

    Input: modal model, speed range, variant of the p-k, min MAC accepted between 2 paired modes (previously called j and c) (if MAC_cj < 0.9 there is a warning)
    Output: dictionary with the results for every speed and mode and the list of the flutter points, sorted by speed
            (ris["flutter"][0] is the critical one)
    """
    U_vec = np.asarray(U_vec, dtype=float)                                          # vector of velocities
    b, rho = mod["b"], mod["rho"]                                                   # half reference chord and density
    n = mod["omega"].shape[0]                                                       # number of modes
    k_max = float(mod["k_tab"][-1])                                                 # biggest value of reduced frequency
    k0 = jnp.asarray(mod["omega"] * b / U_vec[0], dtype=jnp.float64)                # initial k of each mode at the fist velocity
    eta0 = jnp.eye(n, dtype=jnp.complex128)                                         # initial modal shapes

    P, ETA, Kred, MAC, IT, CONV = map(np.asarray, speed_sweep(jnp.asarray(U_vec), k0, eta0, mod, variant=variant))

    unstable_at_start = [int(j) for j in np.where(P.real[0] > 0.0)[0]]              # looks if there is any unstable mode already at the initial velocity

    if verbose:
        if unstable_at_start:
            print(f"  WARNING: the modes {[j + 1 for j in unstable_at_start]} are already unstable at the initial speed of U = {U_vec[0]:.2f} m/s start the sweep at a lower speed.")
        for i, j in zip(*np.where(~CONV)):
            print(f"  Warning: p-k method did not manage not converge for mode {j + 1} at U = {U_vec[i]:.2f} m/s")
        if MAC.min() < mac_min:
            i, j = np.unravel_index(np.argmin(MAC), MAC.shape)
            print(f"  Warning: the MAC is = {MAC[i, j]:.3f} (for mode {j + 1} at speed U = {U_vec[i]:.2f} m/s). There might be a mode crossing. Check this point or reduce the speed step.")
        
        out = Kred > k_max      # table of True/ False with 1 row per velocity and 1 column per mode. True means that, in that case, Qhh is extrapolated beyond the table.
        if out.any():
            print(f"  note: k > k_max = {k_max:g} occured. Qhh has been extrapolated in {100.0 * out.mean():.0f}% of the (speed, mode) "
                  f"points; at the last speed for the modes {[int(j) + 1 for j in np.where(out[-1])[0]]}")

    omega = Kred * U_vec[:, None] / b
    sigma = P.real * U_vec[:, None] / b                                             # sigma = Re(p) U / b. sigma < 0 means that the oscillation is damped
    g = P.real / np.maximum(P.imag, 1e-12)

    flutter = []                                                                    # empty list for all the instability points
    for j in range(n):                                                              # one mode at the time
        for i in np.where((P.real[:-1, j] < 0) & (P.real[1:, j] >= 0))[0]:          # this condition identifies the i such that Re(p) is negative at U_vec[i] and NON-negative at U_vec[i+1]
            def re_p(U, i=i, j=j):
                return float(pk(U, Kred[i] * U_vec[i] / U, ETA[i], mod, variant=variant)[0][j].real)

            try:
                U_F = brentq(re_p, U_vec[i], U_vec[i + 1], xtol=1e-10)              # the flutter point is identified using brentq function
            except ValueError:                                                      # if same sign at the 2 ends: linear interpolation
                r0, r1 = P.real[i, j], P.real[i + 1, j]
                U_F = U_vec[i] - r0 * (U_vec[i + 1] - U_vec[i]) / (r1 - r0)
                print(f"  Warning: brentq failed for mode {j + 1} near U = {U_vec[i]:.2f} m/s, U_F interpolated linearly.")

            _, eta, k, _, _, _ = pk(U_F, Kred[i] * U_vec[i] / U_F, ETA[i], mod, variant=variant)                    # pk at the flutter point to know shapes and k in that point
            k_F = float(k[j])                                                                                       # reduced frequency k of the mode that encounters flutter
            flutter.append({"U_F": U_F, "k_F": k_F, "omega_F": k_F * U_F / b, "f_F": k_F * U_F / (2.0 * np.pi * b),
                            "q_F": 0.5 * rho * U_F ** 2, "mode": j, "eta_F": np.asarray(eta[:, j]), "k_modes": np.asarray(k),
                            "kind": "flutter" if k_F > 1e-3 else "divergence (k -> 0)",
                            })
            # Output: velocity, reduced frequency, omega and dynamic pressure of flutter, index of the mode that encounters flutter, modal shape of flutter,
            #           k of all the modes at flutter point, type (flutter or divergence) 
            
    flutter.sort(key=lambda f: f["U_F"])                                            # allos to identify the flutter critical point

    return {"U": U_vec, "p": P, "eta": ETA, "k": Kred, "omega": omega, "sigma": sigma, "g": g,
            "mac": MAC, "iter": IT, "conv": CONV, "omega0": np.asarray(mod["omega"]), "k_max": k_max,
            "variant": variant, "unstable_at_start": unstable_at_start, "flutter": flutter}
    # Dictionary with all the results per each velocity and mode


# ---------------------------------------------------------------------------
# 8. Divergence
# ---------------------------------------------------------------------------
def divergence(mod):
    """
    When p -> 0 (k = 0) the flutter equation becomes the static aeroelastic problem:
        Khh eta = q QR(0) eta   -->   QR(0) eta = lambda Khh eta    where    lambda = 1 / q
    
    Divergence occurs at the smallest positive q, i.e. at the biggest real positive lambda.

    Output: dictionary with q_D, U_D (TAS at the density of mod), EAS_D and the shape eta_D. None if there's no divergence
    """
    QR0, _ = aero_matrices(0.0, mod)                                                        # only real part
    lam, shapes = np.linalg.eig(np.linalg.solve(np.asarray(mod["Khh"]), np.asarray(QR0)))   # eigenvalues and eigenvectors
    valids = np.where(np.isfinite(lam.real) & (lam.real > 1e-12) & (np.abs(lam.imag) < 1e-9 * np.abs(lam.real)))[0]
    
    if len(valids) == 0:
        return None                                                                         # No divergence
    i = valids[np.argmax(lam.real[valids])]
    q_D = 1.0 / lam.real[i]
    U_D = np.sqrt(2.0 * q_D / mod["rho"])
    return {"q_D": float(q_D), "U_D": float(U_D), "eta_D": shapes[:, i].real}


# ---------------------------------------------------------------------------
# 9. Participation of the structural modes and physical shape
# ---------------------------------------------------------------------------
def participation(eta):
    """
    With modes normalized wrt the mass the kinetic energy of d = Phi eta is 1/2 omega^2 sum |eta_j|^2.
    So |eta_j|^2 / sum |eta_k|^2 is the fraction of kinetic energy of the flutter mode related to the structural mode j.
    """
    e = np.abs(np.asarray(eta)) ** 2
    return e / e.sum()


def nodal_displacements(Phi, labels, grid_ids, component=3):
    """
    Input: eigenvectors, labels of the f set (etichette_f.npy), IDs of the grids, component (1, 2, 3 = x, y, z)
    Output: displacement of the chosen component at the grids. Missing dofs (SPC) are 0.
    """
    row = {(int(g), int(c)): r for r, (g, c) in enumerate(labels)}
    out = np.zeros((len(grid_ids), Phi.shape[1]))                   # matrix of only 0
    for i, g in enumerate(grid_ids):                                # for each node
        r = row.get((int(g), int(component)))
        if r is not None:
            out[i] = Phi[r]
    return out


# ---------------------------------------------------------------------------
# 10. Plots
# ---------------------------------------------------------------------------
def plots(ris, mod, div=None, n_plot=None, highlight=None, panels=None, title="", file=None):
    """
    Figures:    1. V-f diagram     
                2. V-g diagram     
                3. root locus (s = p U / b)
                4. participation of the structural modes in the critical flutter mode
                5. (only if panels is given) flutter mode on the aerodynamic panels: Re and Im of the vertical displacement

    Input:
      ris        output of flutter_study
      mod        modal model
      div        output of divergence (optional)
      n_plot     how many modes are drawn (None = all)
      highlight  modes drawn with colors (max 6), all the others are thin grey lines.
                 None = flutter mode + the modes that participate the most in it
      panels     (corners, W): corners (n_panels, 4, 3) of the aerodynamic panels (aerogrid.npz) and W (n_panels, n_modes)
                 vertical displacement of every structural mode on the panels
      title      title of the figures;  file: name used to save the figures (None = not saved)
    Output: list of figures
    """
    U = ris["U"]
    n = ris["omega"].shape[1] if n_plot is None else min(n_plot, ris["omega"].shape[1])                 # how many modes shuld be drawn (all or n_plot)
    f0 = ris["omega0"] / (2.0 * np.pi)                                                                  # structural frequencies in Hz
    fl = ris["flutter"]                                                                                 # list of flutter points
    
    div_in_range = div is not None and div["U_D"] <= U[-1]                                              # if there is divergence this is True and divergence will be drawn as a vertical line

    if highlight is None:                                                                               # if highlight=None before the first mode drawn is the flutter one and then there are the others partecipating in the flutter in order of relevance
        if fl:
            w = participation(fl[0]["eta_F"])
            highlight = [fl[0]["mode"]] + [int(j) for j in np.argsort(w)[::-1] if j != fl[0]["mode"]]
        else:
            highlight = list(range(n))                                                                  # if flutter does not occur all the modes are considered
    highlight = [int(j) for j in highlight if j < n][:len(COL)]
    others = [j for j in range(n) if j not in highlight]                                                # all the other modes are grey

    def draw(ax, x, y, markers=False):
        """
        grey modes first, colored modes on top
        """
        for j in others:                                                                                # grey modes
            ax.plot(x[:, j], y[:, j], color=GREY, lw=0.8, zorder=1)
        if others:
            ax.plot([], [], color=GREY, lw=0.8, label="other modes")
        
        for c, j in zip(COL, highlight):                                                                # colored modes
            ax.plot(x[:, j], y[:, j], color=c, zorder=2, label=f"mode {j + 1} ({f0[j]:.2f} Hz)")
            
            if markers:                                                                                 # the following lines are for the root locus. circle of the first point and square on the last.
                ax.plot(x[0, j], y[0, j], "o", color=c, mfc="none", zorder=3)
                ax.plot(x[-1, j], y[-1, j], "s", color=c, mfc="none", zorder=3)

    UU = np.repeat(U[:, None], ris["omega"].shape[1], axis=1)
    w_top = 1.15 * ris["omega"][:, highlight].max()                         # the axes show the highlighted modes

    # Figure 1: V-f ----------------------------------------------------------------------------------------------
    fig1, ax1 = plt.subplots(figsize=(10, 6), layout="constrained")
    draw(ax1, UU, ris["omega"] / (2.0 * np.pi))
    ax1.set_ylim(0.0, w_top / (2.0 * np.pi))
    
    for f in fl:                                                                                        # For each instability: a black dot and a label (U_F or U_D) with U and frequency
        ax1.plot(f["U_F"], f["f_F"], "ko", zorder=4)
        ax1.annotate(f"{'U_F' if f['kind'] == 'flutter' else 'U_D'} = {f['U_F']:.1f} m/s\nf = {f['f_F']:.2f} Hz", (f["U_F"], f["f_F"]),
                     xytext=(8, 8), textcoords="offset points")
    if div_in_range:                                                                                    # vertical line if divergence occurs
        ax1.axvline(div["U_D"], color="k", ls="--", lw=1.2, label=f"divergence U_D = {div['U_D']:.1f} m/s")
    
    ax1.set_xlabel("U [m/s]")
    ax1.set_ylabel("f [Hz]")
    ax1.set_title("Diagram V-f")
    ax1.legend()

    # Figure 2: V-g ----------------------------------------------------------------------------------------------
    fig2, ax2 = plt.subplots(figsize=(10, 6), layout="constrained")
    g_all = np.where(ris["k"] > 1e-6, ris["g"], np.nan)                                         # g is defined only for periodic roots. For aperiodic (k ~ 0) we have NaN
    draw(ax2, UU, g_all)                                                                        # drawing of g in function of U

    for f in fl:                                                                                # instability points
        ax2.plot(f["U_F"], 0.0, "ko", zorder=4)
        ax2.annotate(f"{'U_F' if f['kind'] == 'flutter' else 'U_D'} = {f['U_F']:.1f} m/s", (f["U_F"], 0.0),
                     xytext=(8, 8), textcoords="offset points")
        
    ax2.axhline(0.0, color="grey", lw=0.8)                                                      # horizontal line at g = 0. above the mode is unstable.

    if div_in_range:                                                                            # vertical line if divergence occurs
        ax2.axvline(div["U_D"], color="k", ls="--", lw=1.2, label=f"divergence U_D = {div['U_D']:.1f} m/s")

    g = g_all[:, :n]
    ax2.set_ylim(max(np.nanmin(g), -0.5), min(max(np.nanmax(g), 0.0), 0.5) + 0.1)
    ax2.set_xlabel("U [m/s]")
    ax2.set_ylabel("g = 2 Re(p)/Im(p)")
    ax2.set_title("Diagram V-g   (g < 0 -> stable mode)")
    ax2.legend()

    # Figure 3: root locus in dimensional variables, s = p U / b = sigma + i omega ----------------------------------
    fig3, ax3 = plt.subplots(figsize=(10, 6), layout="constrained")
    draw(ax3, ris["sigma"], ris["omega"], markers=True)                                                 # sigma on the x axis and omega on the y
    ax3.set_ylim(-0.03 * w_top, w_top)
    for f in fl:
        ax3.plot(0.0, f["omega_F"], "ko", zorder=4)
        ax3.annotate(f"{'U_F' if f['kind'] == 'flutter' else 'U_D'} = {f['U_F']:.1f} m/s", (0.0, f["omega_F"]),
                     xytext=(8, 8), textcoords="offset points")
    
    ax3.axvline(0.0, color="grey", lw=0.8)                                                              # vertical line for sigma = 0. on the right the behavior is unstable
    ax3.set_xlabel("Re(s) = σ [1/s]   (σ < 0 -> stable mode)")
    ax3.set_ylabel("Im(s) = ω [rad/s]")
    ax3.set_title(f"Root Locus, U ranges from {U[0]:.0f} (o) to {U[-1]:.0f} (□) m/s")
    ax3.legend()

    figures = [fig1, fig2, fig3]
    names = ["V_f", "V_g", "root_locus"]


    if fl:
        f = fl[0]
        w = participation(f["eta_F"])

        # Figure 4: participation of the structural modes in the flutter mode
        fig4, ax4 = plt.subplots(figsize=(10, 5), layout="constrained")
        m = len(w)
        colors = [COL[highlight.index(j)] if j in highlight else GREY for j in range(m)]
        ax4.bar(np.arange(1, m + 1), w, color=colors, width=0.6)
        ax4.set_yscale("log")
        for j in np.argsort(w)[::-1][:3]:                                   # only the 3 biggest values are written
            ax4.annotate(f"{w[j]:.1e}" if w[j] < 0.01 else f"{w[j]:.2f}", (j + 1, w[j]), ha="center", va="bottom",
                         fontsize=10, xytext=(0, 2), textcoords="offset points")
        ax4.set_xticks(np.arange(1, m + 1, 1 if m <= 15 else 2))
        ax4.set(xlabel="structural mode", ylabel="$|\\eta_j|^2\\ /\\ \\Sigma_k |\\eta_k|^2$",
                title=f"Participation of each structural mode to the flutter mode (U_F = {f['U_F']:.1f} m/s)")
        ax4.grid(True, axis="y", which="major")
        ax4.grid(False, axis="x")
        figures.append(fig4)
        names.append("participation")

        # Figure 5: flutter mode on the aerodynamic panels, normalized with the point of max displacement
        if panels is not None:
            corners, W = panels
            wF = np.asarray(W)[:, :len(f["eta_F"])] @ f["eta_F"]
            wF = wF / wF[np.argmax(np.abs(wF))]
            verts = np.asarray(corners)[:, :, [1, 0]]                       # planform: y horizontal, x vertical
            span = np.ptp(verts[:, :, 0]) / np.ptp(verts[:, :, 1])          # elongated planform -> one panel above the other
            if span > 2.0:
                fig5, ax5 = plt.subplots(2, 1, figsize=(11, 9), layout="constrained", sharex=True)
            else:
                fig5, ax5 = plt.subplots(1, 2, figsize=(15, 6.5), layout="constrained", sharey=True)
            for a, part, name in zip(ax5, (wF.real, wF.imag), ("Re", "Im")):
                pc = PolyCollection(verts, array=part, cmap="RdBu_r", edgecolors="face", linewidths=0.2)
                pc.set_clim(-1.0, 1.0)
                a.add_collection(pc)
                a.autoscale_view()
                a.set_aspect("equal")
                a.set_title(f"{name}(w) of the flutter mode")
                a.set_xlabel("y [m]")
                a.grid(False)
                fig5.colorbar(pc, ax=a, shrink=0.8, label="w / w_max")
            ax5[0].set_ylabel("x [m]")
            ax5[-1].set_ylabel("x [m]")
            if span > 2.0:
                ax5[0].set_xlabel("")
            if not ax5[0].yaxis_inverted():
                ax5[0].invert_yaxis()                                       # leading edge on top, flow downwards
            if not ax5[-1].yaxis_inverted():
                ax5[-1].invert_yaxis()
            fig5.suptitle(f"Flutter mode: U_F = {f['U_F']:.1f} m/s, f_F = {f['f_F']:.2f} Hz")
            figures.append(fig5)
            names.append("flutter_mode")

    if title:
        for fig in figures[:3]:
            fig.suptitle(title, fontsize=11)
    if file:
        import os
        base, ext = os.path.splitext(file)
        for name, fig in zip(names, figures):
            fig.savefig(f"{base}_{name}{ext or '.png'}", dpi=150, bbox_inches="tight")
            print(f"saved: {base}_{name}{ext or '.png'}")
    return figures
