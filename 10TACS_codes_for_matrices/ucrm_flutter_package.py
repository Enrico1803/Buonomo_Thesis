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
 13. plots(...)                     V-f, V-g, root locus, participation

 

Flutter equation (dimensional), modal coordinates eta ~ e^{s t}, q = rho V^2 / 2:
    [ s^2 Mhh + s Bhh + Khh - q Qhh(Ma, k) ] eta = 0

Non-dimensional form:  b = c_ref / 2 ,  p = s b / V ,  k = Im(p) = omega b / V
    [ p^2 Mhh + pb/V Bhh + (b/V)^2 Khh - (rho b*2 /2) Qhh(Ma, k) ] eta = 0

that can be written as:
    [ p^2 A2 + p A1(k) + A0(k) ] eta = 0

where: A2 = Mhh ,   A1 = (b/V) Bhh ,   A0 = (b/V)^2 Khh - (rho b^2 / 2) Qhh(k)
"""

from functools import partial

import numpy as np
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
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
def _mach_weight_coeffs(Mach):
    """
    A cubic spline is LINEAR in the data: s(Ma) = sum_m w_m(Ma) y_m. The weights w_m(Ma) depend only on the Mach table,
    so they are the cubic spline of the identity matrix.
    Output: Mach table and coefficients of the weights, shape (4, n_Mach - 1, n_Mach)
    """
    if len(Mach) == 1:                                                      # only one Mach: weight = 1 for any Ma (the 2nd node is a dummy)
        c = np.zeros((4, 1, 1))
        c[3] = 1.0
        return np.array([Mach[0], Mach[0] + 1.0]), c
    return Mach, CubicSpline(Mach, np.eye(len(Mach)), axis=0).c

def modal_model(Mhh, Khh, Qhh, k_red, Mach, c_ref, rho, a, zeta=0.0, Bhh=None, Ma_fixed=None):
    """
    This function builds the reduced (modal) model used by all the other functions.

    Input:  Mhh, Khh   modal mass and stiffness matrices. Modes normalized wrt the mass: Mhh = phi^T M phi = I, Khh = phi^T K phi = diag(omega^2)
            Qhh        generalized aerodynamic forces (GAF) at ONE Mach number
            k_red      reduced frequencies: k = omega c_ref / (2 V)
            c_ref      reference chord (b = c_ref / 2)
            rho        air density [kg/m^3]
            zeta       modal damping (either one value for the whole structure or one value for each mode). 
            Bhh        (optional) generalized damping matrix, used instead of zeta.  Bhh = diag(2 zeta omega)

    Output: dictionary with the modal model

    The GAF are split in QR = Re(Qhh) and QD = Im(Qhh) / k. 
    QR and QD are interpolated in k with a cubic spline.
    For k > k_max the spline is not used and Qhh is extended:
        QR(k) = QR(k_max) + (k^2 - k_max^2) D2
        QD(k) = QD(k_max)
    """
    Mhh = np.asarray(Mhh, dtype=float)                                      # modal mass matrix
    Khh = np.asarray(Khh, dtype=float)                                      # modal stiffness matrix
    Qhh = np.asarray(Qhh, dtype=complex)                                    # GAF, shape (n_Mach, n_k, n, n)
    
    if Qhh.ndim == 3:                                                       # GAF at only one Mach
        Qhh = Qhh[None]
    Mach = np.atleast_1d(np.asarray(Mach, dtype=float))                     # Mach numbers of the GAF
    k = np.asarray(k_red, dtype=float)                                      # reduced frequency
    order = np.argsort(k)                                                   # output: the indices that would put k in ascending order
    k, Qhh = k[order], Qhh[:, order]                                        # rearrange k and Qhh in the same way (k is the 2nd axis of Qhh)
    order = np.argsort(Mach)                                                # same for the Mach numbers (1st axis of Qhh)
    Mach, Qhh = Mach[order], Qhh[order]
    Ma_min, Ma_max = float(Mach[0]), float(Mach[-1])

    if Ma_fixed is None:                                                    # MATCHED: Ma = U / a
        if len(Mach) < 2:
            raise ValueError(f"The matched analysis needs Qhh at 2 or more Mach numbers, the file has only Ma = {Mach}")
        inv_a, Ma_fix = 1.0 / float(a), 0.0
    else:                                                                   # NON MATCHED: Ma = Ma_fixed
        if not (Ma_min - 1e-6 <= Ma_fixed <= Ma_max + 1e-6):
            raise ValueError(f"Ma_fixed = {Ma_fixed} is outside the Mach range of Qhh [{Ma_min}, {Ma_max}]")
        inv_a, Ma_fix = 0.0, float(Ma_fixed)

    omega = np.sqrt(np.diag(Khh) / np.diag(Mhh))                            # angular frequencies of the modes [rad/s]

    if Bhh is None:                                                         # if the damping matrix Bhh is not given
        zeta = np.broadcast_to(np.asarray(zeta, dtype=float), omega.shape)
        Bhh = np.diag(2.0 * zeta * omega * np.diag(Mhh))                    # modal damping: Phi^T C Phi = diag(2 zeta omega)

    QR = Qhh.real                                                           # real part of the GAF
    QD = np.empty_like(QR)                                                  # creation of an empty array with the same shape. has to be filled
    pos = k > 0.0
    
    QD[:, pos] = Qhh.imag[:, pos] / k[None, pos, None, None]                # computes Im(Q)/k for all k > 0 (at every Mach)
    QD[:, ~pos] = QD[:, pos][:, :1]                                         # for k = 0, where Im(Q)/k = 0/0, the first value of k is used
    
    # the 2 following lines, for each element (i,j) of the matrix, take the N values ​​Q_ij(k_1), …, Q_ij(k_N) and build a cubic spline that passes exactly through those points. 
    # Each element has its own spline, independent on the others.
    spline_R = CubicSpline(k, np.moveaxis(QR, 1, 0), axis=0)                # k on the 1st axis: (n_k, n_Mach, n, n) -> coeff. (4, n_k - 1, n_Mach, n, n)
    spline_D = CubicSpline(k, np.moveaxis(QD, 1, 0), axis=0)
    
    D2 = (QR[:, -1] - QR[:, -2]) / (k[-1] ** 2 - k[-2] ** 2)                # slope of Re(Q) wrt k², one for every Mach
    Mach_tab, cM = _mach_weight_coeffs(Mach)                                # cubic spline in Mach (as weights)

    return {"Mhh": jnp.asarray(Mhh), 
            "Khh": jnp.asarray(Khh),
            "Bhh": jnp.asarray(Bhh),
            "omega": jnp.asarray(omega),
            "b": 0.5 * float(c_ref),                                        # reference half chord
            "rho": float(rho),
            "k_tab": jnp.asarray(k),                                        # values of reduced frequency used
            "cR": jnp.asarray(spline_R.c), "cD": jnp.asarray(spline_D.c),   # the cubic spline is not saved. only its coefficients            
            "D2": jnp.asarray(D2),                                          # slope
            "a": float(a),                                                  # speed of sound
            "Mach_tab": jnp.asarray(Mach_tab), "cM": jnp.asarray(cM),       # spline in Mach
            "inv_a": inv_a, "Ma_fix": Ma_fix,                               # Ma = U * inv_a + Ma_fix
            "Ma_min": Ma_min, "Ma_max": Ma_max}                             # Mach range of the GAF (no extrapolation)


def load_modal_model(path, rho, a, n_modes=None, zeta=0.0, Ma_fixed=None):
    """
    This function reads the file saved by extract_AIC_Qhh.py and builds the modal model with the first n_modes modes.

    Ma_fixed = None   -> matched analysis (the file must contain 2 or more Mach numbers)
    Ma_fixed = number -> non matched analysis at that Mach (inside the Mach range of the file)

    Input: path of Qhh_*.npz, air density, speed of sound, number of modes, modal damping, Mach (only non matched)
    Output: dictionary with the modal model
    """
    d = np.load(path)
    n = d["Mhh"].shape[0] if n_modes is None else int(n_modes)              # states if all the modes (or just the first n_modes) are considered

    return modal_model(d["Mhh"][:n, :n], d["Khh"][:n, :n], d["Qhh"][:, :, :n, :n], d["k_red"], d["Mach"],
                       float(d["c_ref"]), rho, a, zeta, Ma_fixed=Ma_fixed)

# ---------------------------------------------------------------------------
# 3. Aerodynamic matrices at any reduced frequency
# ---------------------------------------------------------------------------
def mach_of_speed(U, mod):
    """
    Mach used for the GAF at the speed U.  matched: Ma = U / a ;  non matched: Ma = Ma_fixed
    """
    return U * mod["inv_a"] + mod["Ma_fix"]


def mach_weights(Ma, mod):
    """
    Weights of the cubic spline in Mach:  Q(Ma) = sum_m w_m(Ma) Q(Ma_m). At a tabulated Mach the exact Qhh is used.
    Ma is clipped to [Ma_min, Ma_max] (no extrapolation).
    """
    Mt = mod["Mach_tab"]
    j = jnp.clip(jnp.searchsorted(Mt, Ma, side="right") - 1, 0, Mt.shape[0] - 2)     # interval of the Mach table that contains Ma
    s = jnp.clip(Ma, Mt[0], Mt[-1]) - Mt[j]                                         # distance from the start of the interval
    c = mod["cM"][:, j]
    return c[0]*(s**3) + c[1]*(s**2) + c[2]*s + c[3]

def aero_matrices(k, Ma, mod):
    """
    This function computes the cubic spline function value at the value of k requested in input.

    Input: reduced frequency k and modal model
    Output: QR(k) = Re(Qhh) and QD(k) = Im(Qhh) / k

    Notice. If:
        k_min <= k <= k_max : the GAF are computed interpolating the GAF at the known values of k
        k > k_max           : the problem is more complex. Explaination below
    
    During the pk method it is possible that the k requested is bigger than the max value of k used to compute the GAF matrices.
    The GAF matrices can be written in function of 3 terms: displacements, speeds and accelerations
    For small values of k the real part is the most important.
    At high k, instead, the apparent mass dominates.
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
    w = mach_weights(Ma, mod)                                                       # QR, QD have shape (n_Mach, n, n): combination in Mach
    return jnp.tensordot(w, QR, axes=1), jnp.tensordot(w, QD, axes=1)


# ---------------------------------------------------------------------------
# 4. Flutter matrices
# ---------------------------------------------------------------------------
def flutter_matrices(U, k, mod):
    """
    This function computes A2, A1, A0 of [p^2 A2 + p A1 + A0] eta = 0

    Input: Speed of the air, reduced frequency, modal model
    Output: Matrices A2, A1(k), A0(k)
    """
    b = mod["b"]                                                            # reference half chord: b = c/2
    c = 0.5 * mod["rho"] * b ** 2                                           # q (b/U)^2 = 1/2 rho b^2

    Ma = mach_of_speed(U, mod)                                              # matched: Ma = U / a
    QR, QD = aero_matrices(k, Ma, mod)                                      # GAF matrices at the values of Ma and k
    
    A2 = mod["Mhh"]
    A1 = (b / U) * mod["Bhh"]
    A0 = (b / U) ** 2 * mod["Khh"] - c * (QR + 1j * k * QD)
    
    return A2, A1, A0


# ---------------------------------------------------------------------------
# 5. Eigenvalue problem and MAC
# ---------------------------------------------------------------------------
def eigenvalues(U, k, mod):
    """
    This function solves the eigenvalue problem for the value of reduced frequency k given in input.

    The quadratic eigenvalue problem can be linearized as:

        [[0, I], [-A2^-1 A0, -A2^-1 A1]] z = p z    where    z = [eta; p eta]

    This is a 2n x 2n matrix and it has 2n eigenvalues. 
    Only the n eigenvalues with the biggest imaginary part are kept.

    Input: flow speed, reduced frequency, dictionary of the reduced model
    Output: eigenvalues and modal shapes
    """
    A2, A1, A0 = flutter_matrices(U, k, mod)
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
    Output: MAC of the paired modes and index of the current mode paired with every reference mode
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
@partial(jax.jit, static_argnames=( "tol", "max_iter"))
def pk(U, k_iniz, eta_rif, mod, tol=1e-10, max_iter=100):
    """
    This function performs the PK method. 
    The procedure is done separately for every mode j at the speed U given in input.
    At a given speed U, for each mode j, one seeks for a value k such that, when the flutter equation is solved using aerodynamic matrices calculated for that k, the eigenvalue p of mode j is such that Im(p) = k.

    Input: flow speed U, initial guess of k, reference modes, reduced modal model
    Output: p (n,), eta (n x n, columns = modes), k (n,), MAC (n,), iterations (n,), convergence (n,)
    """

    n = k_iniz.shape[0]                                                         # number of initial reduced frequencies

    def one_mode(j):
        def keep_going(state):                                                  # condition of the while loop for the pk method
            it, k, dk = state[0], state[1], state[2]                            # iteration counter, current k value, last variation of k
            return (it < max_iter) & (dk >= tol * jnp.maximum(1.0, k))          # goes on as long as the max number of iterations has not been reached and as long as k still varies 

        def step(state):
            it, k = state[0], state[1]                                          # iteration counter and current k value
            p, eta = eigenvalues(U, k, mod)                                     # builds A0, A1, A2 and computes all the eigenvalues and eigenvectors of the structure for the current value of k. 
            # N.B: even if the pk analysis regards 1 mode at the time, all the modes are computed in case of mode crossing or veering 
            
            mac, idx = mac_pairing(eta_rif, eta)                                # Pairing of the modes
            c = idx[j]                                                          # c is the eigenvector paired with the mode j at the current iteration of pk (j is the mode considered in this "cycle" of the PK method)
            k_new = jnp.maximum(p[c].imag, 1e-8)                                # new k (the Im part of c)
            return it + 1, k_new, jnp.abs(k_new - k), p[c], eta[:, c], mac[j]

        state0 = (jnp.array(0), k_iniz[j], jnp.array(jnp.inf), jnp.array(0j),
                  jnp.zeros(n, dtype=jnp.complex128), jnp.array(0.0))           # initial state: counter (=0), starting k of the mode j, aigenvalue, eigenvector, mac
        
        it, k, dk, p, eta, mac = jax.lax.while_loop(keep_going, step, state0)   # while loop in JAX (this is the true PK method. notice that here we are considering only 1 value of speed and not the whole range)

        return p, eta, k, mac, it, dk < tol * jnp.maximum(1.0, k)               # output: eigenvalue, eigenvector, k, MAC, number of iterations, boolean for convergence reached or not

    p, eta, k, mac, it, conv = jax.vmap(one_mode)(jnp.arange(n))                # cycle for all the modes
    return p, eta.T, k, mac, it, conv


@partial(jax.jit, static_argnames=("tol", "max_iter"))
def speed_sweep(U_vec, k_iniz, eta_rif, mod, tol=1e-10, max_iter=100):
    """
    The PK procedure is done for all the velocities. In input there is a vector of velocities rather than only 1 value.

    The shapes computed at the speed U_i are the reference of the speed U_i+1. 
    The starting k at U_i+1 is: k_i * U_i / U_i+1.
    """
    def step(state, U):
        k, eta, U_prev = state                                                      # previous velocity, k at the previous velocity, shapes at the previous velocity

        p, eta_n, k_n, mac, it, conv = pk(U, k * U_prev / U, eta, mod, tol=tol, max_iter=max_iter)     # pk at the velocity U. The starting k is k * U_prev / U
        
        return (k_n, eta_n, U), (p, eta_n, k_n, mac, it, conv)                      # returns two tuples: The first is the new state (given in input to the next speed). The second is the result of this speed.

    _, out = jax.lax.scan(step, (k_iniz, eta_rif, U_vec[0]), U_vec)
    return out



# ---------------------------------------------------------------------------
# 7. Speed sweep and flutter points
# ---------------------------------------------------------------------------
def flutter_study(mod, U_vec, mac_min=0.9, verbose=True):
    """
    This is the function that uses flutter_analysis.py. It performs a sweep, calculates dimensional quantities and identifies the points where Re(p) moves from negative to positive.
    
    1. At the first speed: k_j = omega_j b / U_0 and the starting shapes are the structural modes
    2. PK procedure at every speed
    3. omega = k U / b [rad/s],     sigma = Re(p) U / b [1/s],      g = 2 Re(p) / Im(p)
    4. Flutter is obtained when Re(p_j) goes from negative to positive values. U_F is refined with brentq.

    Input: modal model, speed range, min MAC accepted between 2 paired modes (previously called j and c) (if MAC_cj < 0.9 there is a warning)
    Output: dictionary with the results for every speed and mode and the list of the flutter points, sorted by speed
            (ris["flutter"][0] is the critical one)
    """
    U_vec = np.asarray(U_vec, dtype=float)                                          # vector of velocities
    b  = mod["b"]                                                                   # half reference chord
    rho = mod["rho"]                                                                # density
    
    Ma_vec = U_vec * mod["inv_a"] + mod["Ma_fix"]                                   # Mach at every speed
    if Ma_vec.min() < mod["Ma_min"] - 1e-9 or Ma_vec.max() > mod["Ma_max"] + 1e-9:  # no extrapolation in Mach
        raise ValueError(f"The sweep goes from Ma = {Ma_vec.min():.3f} to {Ma_vec.max():.3f}, Qhh is known only for "
                         f"Ma in [{mod['Ma_min']:.3f}, {mod['Ma_max']:.3f}]: use U between "
                         f"{mod['Ma_min'] * mod['a']:.2f} and {mod['Ma_max'] * mod['a']:.2f} m/s")
    
    n = mod["omega"].shape[0]                                                       # number of modes
    k_max = float(mod["k_tab"][-1])                                                 # biggest value of reduced frequency
    k0 = jnp.asarray(mod["omega"] * b / U_vec[0], dtype=jnp.float64)                # initial k of each mode at the fist velocity
    eta0 = jnp.eye(n, dtype=jnp.complex128)                                         # initial modal shapes

    P, ETA, Kred, MAC, IT, CONV = map(np.asarray, speed_sweep(jnp.asarray(U_vec), k0, eta0, mod))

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
    g = 2*P.real / np.maximum(P.imag, 1e-12)

    flutter = []                                                                    # empty list for all the instability points
    for j in range(n):                                                              # one mode at the time
        for i in np.where((P.real[:-1, j] < 0) & (P.real[1:, j] >= 0))[0]:          # this condition identifies the i such that Re(p) is negative at U_vec[i] and NON-negative at U_vec[i+1]
            def re_p(U, i=i, j=j):
                return float(pk(U, Kred[i] * U_vec[i] / U, ETA[i], mod)[0][j].real)

            try:
                U_F = brentq(re_p, U_vec[i], U_vec[i + 1], xtol=1e-10)              # the flutter point is identified using brentq function
            except ValueError:                                                      # if same sign at the 2 ends: linear interpolation
                r0, r1 = P.real[i, j], P.real[i + 1, j]
                U_F = U_vec[i] - r0 * (U_vec[i + 1] - U_vec[i]) / (r1 - r0)
                print(f"  Warning: brentq failed for mode {j + 1} near U = {U_vec[i]:.2f} m/s, U_F interpolated linearly.")

            _, eta, k, _, _, _ = pk(U_F, Kred[i] * U_vec[i] / U_F, ETA[i], mod)                                     # pk at the flutter point to know shapes and k in that point
            k_F = float(k[j])                                                                                       # reduced frequency k of the mode that encounters flutter
            flutter.append({"U_F": U_F, "k_F": k_F, "omega_F": k_F * U_F / b, "f_F": k_F * U_F / (2.0 * np.pi * b),
                            "q_F": 0.5 * rho * U_F ** 2, "Ma_F": U_F * mod["inv_a"] + mod["Ma_fix"], "mode": j, "eta_F": np.asarray(eta[:, j]), "k_modes": np.asarray(k),
                            "kind": "flutter" if k_F > 1e-3 else "divergence (k -> 0)",
                            })
            # Output: velocity, reduced frequency, omega and dynamic pressure of flutter, index of the mode that encounters flutter, modal shape of flutter,
            #           k of all the modes at flutter point, type (flutter or divergence) 
            
    flutter.sort(key=lambda f: f["U_F"])                                            # allos to identify the flutter critical point

    return {"U": U_vec, "Mach": Ma_vec, "p": P, "eta": ETA, "k": Kred, "omega": omega, "sigma": sigma, "g": g,
            "mac": MAC, "iter": IT, "conv": CONV, "omega0": np.asarray(mod["omega"]), "k_max": k_max,
            "unstable_at_start": unstable_at_start, "flutter": flutter}
    # Dictionary with all the results per each velocity and mode


# ---------------------------------------------------------------------------
# 8. Divergence
# ---------------------------------------------------------------------------
def _divergence_eig(Ma, mod):
    """
    Biggest real positive lambda of  QR(Ma, 0) eta = lambda Khh eta  (lambda = 1 / q_D) and its shape. (0, None) if there is none.
    """
    QR0, _ = aero_matrices(0.0, Ma, mod)                                                                                # only real part
    lam, shapes = np.linalg.eig(np.linalg.solve(np.asarray(mod["Khh"]), np.asarray(QR0)))                               # eigenvalues and eigenvectors
    valids = np.where(np.isfinite(lam.real) & (lam.real > 1e-12) & (np.abs(lam.imag) < 1e-9 * np.abs(lam.real)))[0]     # only real and positive eigenvalues are kept
    if len(valids) == 0:
        return 0.0, None
    i = valids[np.argmax(lam.real[valids])]                                                 # the biggest lambda is the critical one
    return float(lam.real[i]), shapes[:, i].real


def divergence(mod, n_grid=200):
    """
    When p -> 0 (k = 0) the flutter equation becomes the static aeroelastic problem:
        Khh eta = q QR(Ma, 0) eta   -->   QR(Ma, 0) eta = lambda Khh eta    where    lambda = 1 / q

    non matched : q_D = 1 / lambda_max(Ma_fixed)
    matched     : q = 1/2 rho (Ma a)^2 and lambda depends on Ma: divergence at the first Ma where
                  g(Ma) = 1/2 rho (Ma a)^2 lambda_max(Ma) - 1  goes from - to +  (grid of n_grid Mach + brentq)

    Output: dictionary with q_D, U_D (TAS), Ma_D and the shape eta_D. None if there's no divergence (matched: up to Ma_max)
    """
    rho = mod["rho"]
    if mod["inv_a"] == 0.0:                                                                 # non matched
        lam, shape = _divergence_eig(mod["Ma_fix"], mod)
        if shape is None:
            return None
        q_D = 1.0 / lam
        return {"q_D": q_D, "U_D": float(np.sqrt(2.0 * q_D / rho)), "Ma_D": mod["Ma_fix"], "eta_D": shape}

    a = mod["a"]                                                                            # matched
    def g(Ma):
        return 0.5 * rho * (Ma * a) ** 2 * _divergence_eig(Ma, mod)[0] - 1.0

    Ma_grid = np.linspace(mod["Ma_min"], mod["Ma_max"], n_grid)
    g_grid = np.array([g(Ma) for Ma in Ma_grid])
    if g_grid[0] >= 0.0:
        print(f"  WARNING: divergence already at the lowest Mach of the table (Ma = {Ma_grid[0]:.3f})")
        Ma_D = Ma_grid[0]
    else:
        cross = np.where((g_grid[:-1] < 0.0) & (g_grid[1:] >= 0.0))[0]
        if len(cross) == 0:
            return None                                                                     # no divergence up to Ma_max
        Ma_D = brentq(g, Ma_grid[cross[0]], Ma_grid[cross[0] + 1], xtol=1e-12)
    U_D = Ma_D * a
    return {"q_D": 0.5 * rho * U_D ** 2, "U_D": float(U_D), "Ma_D": float(Ma_D), "eta_D": _divergence_eig(Ma_D, mod)[1]}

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

# ---------------------------------------------------------------------------
# 10. Plots
# ---------------------------------------------------------------------------
def plots(ris, mod, div=None, n_plot=None, highlight=None, title="", file=None):
    """
    Figures:    1. V-f diagram     
                2. V-g diagram     
                3. root locus (s = p U / b)
                4. participation of the structural modes in the critical flutter mode

    Input:
      ris        output of flutter_study
      mod        modal model
      div        output of divergence (optional)
      n_plot     how many modes are drawn (None = all)
      highlight  modes drawn with colors (max 6), all the others are thin grey lines.
                 None = flutter mode + the modes that participate the most in it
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
        This function draws each mode. 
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

    def mach_axis(ax):                                                      # matched: second x axis on top with Ma = U / a
        if mod["inv_a"] > 0.0:
            ax.secondary_xaxis("top", functions=(lambda u: u * mod["inv_a"], lambda m: m / mod["inv_a"])).set_xlabel("Ma = U / a")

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
        
    mach_axis(ax1)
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
    mach_axis(ax2)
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