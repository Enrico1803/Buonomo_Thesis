"""
Flutter study of a 2D airfoil (2 d.o.f's: plunge h and pitch theta)

Adimensional formulation:

    q   = [h/b, theta]            (h vertical displacement positive towards bottom, theta when the airfoil pitches up)
    tau = U t / b                 tau is the adimensional time. Due to this the frequency computed is already the reduced one. 
    V   = U / (b omega_theta)     non dimensional velocity

    mu  = m / (pi rho b^2)        mass ratio per unit span 
    a                             EA position computed using half chords (behind half chord if a > 0) [-1, +1]
    x_theta                       offset of the CG wrt EA in half chords
    r2                            gyration radius wrt EA in halfchords^2
    sigma = omega_h / omega_theta ratio of omega_h and omega_theta when the structure only has 1 d.o.f's and the other is constrained


Equilibrium equation, q = q_hat e^{p tau}:
    [p^2 Ms + p Cs + Ks/V^2] q = (1/mu) [p^2 Ma2 + p Ma1(k) + Ma0(k)] q
then:
    [p^2 A2 + p A1 + A0] q = 0 Dove   A2 = Ms - Ma2/mu,  A1 = Cs - Ma1/mu,  A0 = Ks/V^2 - Ma0/mu

"""

import os
import numpy as np
import jax                              
import matplotlib.pyplot as plt
from scipy.special import kv            # kv if for Bessel (necessary for Theodorsen)
from scipy.optimize import brentq       # brentq algorithm identifies the zeroes of a function in an interval where the function changes sign

from mac_complex import compute_mac

jax.config.update("jax_enable_x64", True)

mac_jit = jax.jit(compute_mac, static_argnames="unique_pairing")

np.set_printoptions(precision=3, suppress=True, linewidth=140)
plt.rcParams.update({
    "figure.dpi": 110, "axes.grid": True, "font.size": 13, "axes.titlesize": 15,
    "axes.labelsize": 14, "xtick.labelsize": 12, "ytick.labelsize": 12,
    "legend.fontsize": 12, "lines.linewidth": 2.0, "grid.linewidth": 0.6,
})

# ---------------------------------------------------------------------------
# 1. Structural matrices
# ---------------------------------------------------------------------------
def structural_matrices (par):
    """
    Input: structural parameters
    Output: M, C, K matrices 

    Ms : [[1, x_theta], [x_theta, r2]]
    Ks : diag(sigma^2, r2)
    Cs : diag(2 zeta_h sigma, 2 zeta_theta r2)
    """
    Ms = np.array([[1.0, par["x_theta"]], [par["x_theta"], par["r2"]]])
    Ks = np.diag([par["sigma"]**2, par["r2"]])
    Cs = np.diag([2.0 * par["zeta_h"] * par["sigma"], 2.0 * par["zeta_theta"] * par["r2"]])
    return Ms, Ks, Cs


# ---------------------------------------------------------------------------
# 2. Aerodynamics matrices obtained with Theodorsen function
# ---------------------------------------------------------------------------
def aero_matrices (k, a):
    """
    This function builds the 3 aerodynamics matrices derived by Theodorsen (Ma2, Ma1, Ma0)
    
    C(k) = K1(ik) / (K0(ik) + K1(ik)),      K0 and K1 are Bessel functions 
    k -> 0    ------> C(k) -> 1.
    k -> inf. ------> C(k) -> 0.5

    Input: Reduced frequency and postion of EA
    Output: Aerodynamic matrices

    Theodorsen forces:
      L    = pi rho b^2 (h'' + U theta' - b a theta'') + 2 pi rho U b C(k) [h' + U theta + b(1/2 - a) theta']
      M_ea = pi rho b^2 [b a h'' - U b (1/2 - a) theta' - b^2 (1/8 + a^2) theta''] + 2 pi rho U b^2 (a + 1/2) C(k) [h' + U theta + b(1/2 - a) theta']
    
    => [-L b/(m U^2) ; M_ea/(m U^2)] * mu = [p^2 Ma2 + p Ma1 + Ma0] q
    """

    k = max(k, 1e-8)
    K0 = kv(0, 1j * k)      # Bessel of order 0
    K1 = kv(1, 1j * k)      # Bessel of order 1
    C = K1 / (K0 + K1)      # Theodorsen function

    e = 0.5 - a             # Distance between EA and the point at 3/4 chord computed in semichords
    f = a + 0.5             # Distance between AC and EA computed in semichords

    Ma2 = np.array([[-1.0, a],
                    [a, -(1.0 / 8.0 + a**2)]], dtype=complex)               # Apparent mass: it's the part of air that accelerates together with the airfoil
    Ma1 = np.array([[-2.0 * C, -1.0 - 2.0 * C * e],
                    [2.0 * f * C, -e + 2.0 * f * C * e]], dtype=complex)    # Aerodynamic damping
    Ma0 = np.array([[0.0, -2.0 * C],
                    [0.0, 2.0 * f * C]], dtype=complex)                     # Aerodynamic stiffness
    return Ma2, Ma1, Ma0


# ---------------------------------------------------------------------------
# 3. Eigenvalue problem solved with state space approach
# ---------------------------------------------------------------------------
def eigenvalues(V, k, par, Ms, Ks, Cs):
    """
    We start from:            [p^2 (Ms - Ma2 / mu) + p (Cs/v - Ma1/mu) + (Ks/V^2 - Ma0/mu)] q = 0
    That can be written as:   [p^2 A2 + p A1 + A0] q = 0 
    This is a quadratic eigenvalue problem.

    It can be written in a linear way using the state space approach: [[0, I], [-A2^-1 A0, -A2^-1 A1]] z = p z  where   z = [q; p q]

    If C(k) is complex the eigenvalues are not conjugate pairs: it's necessary to keep only the 2 eigenvalues with the biggest Im(p) part.

    Output: eigenvalues and modal shapes
    """
    mu = par["mu"]

    Ma2, Ma1, Ma0 = aero_matrices(k, par["a"])       # Aerodynamic matrices for the current value of k

    A2 = Ms - Ma2 / mu
    A1 = Cs / V - Ma1 / mu
    A0 = Ks / V**2 - Ma0 / mu

    A = np.block([[np.zeros((2, 2)), np.eye(2)],
                  [-np.linalg.inv(A2) @ A0, -np.linalg.inv(A2) @ A1]])      # State space approach where z = [q; pq]
    
    p_all, z_all = np.linalg.eig(A)             # 4 eigenvalues and 4 eigenvectors

    chosen = np.argsort(p_all.imag)[-2:]          

    p = p_all[chosen]                             # Only 2 eigenvalues are kept (out of 4)
    phi = z_all[:2, chosen]                       # Also the 2 associated eigenvectors are kept
    phi = phi / np.linalg.norm(phi, axis=0)         # The eigenvectors are non dimensionalized
    return p, phi


# ---------------------------------------------------------------------------
# 4. PK iteration
# ---------------------------------------------------------------------------
def pk(V, k_iniz, phi_rif, par, Ms, Ks, Cs, tol=1e-10, max_iter=100, history=None):
    """
    Output: eigenvalues and eigenvectors of the modes, MAC value, k value, number of necessary iterations
    """
    n_modes = phi_rif.shape[1]

    p_out = np.zeros(n_modes, dtype=complex)
    phi_out = np.zeros((2, n_modes), dtype=complex)
    k_out = np.zeros(n_modes) 
    mac_out = np.zeros(n_modes)
    it_out = np.zeros(n_modes, dtype=int)

    for j in range(n_modes):                             # Cicle for each mode j
        k = k_iniz[j]                                   # starting k of the mode j
        for it in range(1, max_iter + 1):               # pk iterations cicle
            p, phi = eigenvalues(V, k, par, Ms, Ks, Cs)  
            mac_tr, idx = mac_jit(phi_rif, phi, unique_pairing=True)     # MAC between the 2 reference and the 2 current modes
            c = int(idx[j])                             

            k_new = max(p[c].imag, 1e-8)              # the new reduced frequency is the Im part of the eigenvalue of the mode

            if history is not None:                      
                history.append({"V": V, "mode": j, "it": it, "k": k, "k_new": k_new,
                               "dk": abs(k_new - k), "mac": float(mac_tr[j]), "p": p[c]})

            if abs(k_new - k) < tol * max(1.0, k):    # convergence test to verify that k doesn't change anymore
                k = k_new
                break
            k = k_new                                 
        else:
            print(f"  Careful: the PK is not able to converge to a value of k for the mode {j} at V = {V:.4f}")

        # The results of the mode j are saved in the column j
        p_out[j] = p[c]
        phi_out[:, j] = phi[:, c]
        k_out[j] = k
        mac_out[j] = float(mac_tr[j])
        it_out[j] = it

    return p_out, phi_out, k_out, mac_out, it_out


# ---------------------------------------------------------------------------
# 5. Cycle on the velocities and search of the new flutter speed
# ---------------------------------------------------------------------------
def flutter_study (par, V_vec, min_mac=0.9, verbose=True):
    """
    par   : (mu, a, x_theta, r2, sigma, zeta_h, zeta_theta)
    V_vec : V = U/(b omega_theta)

    This function does the following things:
    1. computes the modes of the structure without aerodynamics
    2. for each speed V does the PK method 
    3. looks for the speed where flutter occurs


    Output: dictionary with p, k, omega/omega_theta, g, MAC for each speed and mode, the list of all the flutter points found
    """
    Ms, Ks, Cs = structural_matrices(par)

    w2, phi0 = np.linalg.eig(np.linalg.solve(Ms, Ks))       # Ks phi = omega^2 Ms phi (no aerod.)
    ordine = np.argsort(w2.real)                            # the modes are sorted based on the value of the eigenvalue (from the smallest to the biggest)
    omega0 = np.sqrt(w2.real[ordine])                       # frequency value
    phi_rif = phi0[:, ordine].astype(complex)               # modal shapes
    k_iniz = omega0 / V_vec[0]                              # k non dimensionalized: k = omega b / U = (omega/omega_theta) / V

    nV, n_modes = len(V_vec), 2                              

    # Results tables: P=eigenvalues, PHI=mode shapes, Kred=reduced frequencies, MAC=MAC values
    # 1 row per speed and 1 column per structural mode
    P = np.zeros((nV, n_modes), dtype=complex)
    PHI = np.zeros((nV, 2, n_modes), dtype=complex)
    Kred = np.zeros((nV, n_modes))
    MAC = np.zeros((nV, n_modes))
    IT = np.zeros((nV, n_modes), dtype=int)              # number of pk iterations for each velocity and mode
    history = []                                         # history of all the iterations

    for i, V in enumerate(V_vec):
        p, phi, k, mac, it = pk(V, k_iniz, phi_rif, par, Ms, Ks, Cs, history=history)               # pk method at speed V. Output: eigenvalues, eigenvectors and frequency of the structure with aerodynamics at a certain speed
        P[i], PHI[i], Kred[i], MAC[i], IT[i] = p, phi, k, mac, it                                   # Store the values ​​in vectors to see how they change as the speed varies.
        if verbose and mac.min() < min_mac:
            print(f"  careful: MAC = {mac.min():.3f} at V = {V:.4f} -> possible cross")
        # If the MAC goes below 0.9 the mode shape changed very much from one velocity to the following one. It can be a crossing, an alarm is written.
        
        phi_rif, k_iniz = phi, k                    # The shapes and frequencies just found serve as references for identifying the modes at the next speed, as well as for establishing initial estimates of k at that subsequent speed.

    omega = Kred * V_vec[:, None]                   # Non dimensional frequency: Omega_maiuscolo = omega/omega_theta = k V
    g = P.real / np.maximum(P.imag, 1e-12)          # damping g of p-k: g= Re(p) / Im(p). If g<0 --> Stable Mode ; If g>0 --> Unstable Mode

    # Flutter occurs when Re(p) moves from negative to positive values. To identify the exact point brentq algorithm is implemented
    flutter = []

    for j in range(n_modes):                         # For each mode we look for the speed where the Re(p) moves from negative to positive values
        for i in np.where((P.real[:-1, j] < 0) & (P.real[1:, j] >= 0))[0]:      # The cycle considers only the zones where there is a transition from a stable to an unstable configuration.
            def re_p(V, i=i, j=j):
                p, _, _, _, _ = pk(V, Kred[i], PHI[i], par, Ms, Ks, Cs)         # extracted eigenvalue
                return p[j].real                                                # Considero solo la parte reale
            
            VF = brentq(re_p, V_vec[i], V_vec[i + 1], xtol=1e-10)               # Brentq finds the 0 of Re(p) in [Vi ; Vi+1] 

            _, _, kF, _, _ = pk(VF, Kred[i], PHI[i], par, Ms, Ks, Cs)           # In the exact point found by Brentq the reduced frequency is computed 

            flutter.append({"V_F": VF, "k_F": kF[j], "omega_F": kF[j] * VF, "mode": j})     # The flutter point is saved in a dictionary

    flutter.sort(key=lambda d: d["V_F"])            # Flutter points are recorded in order of increasing speed, making it possible to identify the first one (the most critical)

    return {"V": V_vec, "p": P, "phi": PHI, "k": Kred, "omega": omega, "g": g,
            "mac": MAC, "iter": IT, "history": history, "omega0": omega0, "flutter": flutter}



# ---------------------------------------------------------------------------
# 6. Divergence Speed
# ---------------------------------------------------------------------------
def divergence(par):
    """
    Divergence is a static instability and occurs when 1 eigenvaslue crosses the 0 on the real axis (p = 0), then k = 0 and C(0) = 1. 
    
        (Ks/V^2 - Ma0(0)/mu) q = 0   ->   Ma0(0) q = (mu/V^2) Ks q
  
    If a <= -1/2 (EA in front of 1/4 c) there is no divergence.
 
    Input: parameters
    Output: V_D and deformed shape [h/b, theta] (normalized at theta = 1)
    """
    _, Ks, _ = structural_matrices(par)                 # Only K is necessary 
    f = par["a"] + 0.5                                  # distanza AC - EA in half chords
    Ma0 = np.array([[0.0, -2.0],
                    [0.0, 2.0 * f]])                    # Ma0 of aero_matrices with C = 1
 
    lam, shapes = np.linalg.eig(np.linalg.solve(Ks, Ma0))        # Ks^-1 Ma0 x = lambda x where lambda = mu/V^2
    lam = lam.real                                              
    validi = np.where(np.isfinite(lam) & (lam > 1e-12))[0] 

    if len(validi) == 0:
        return None                                     # no divergence
 
    i = validi[np.argmax(lam[validi])]                  # lambda max -> V_D min
    V_D = np.sqrt(par["mu"] / lam[i])                   # divergence speed
    shape = shapes[:, i].real
    shape = shape / shape[1]                            # shape normalized with theta = 1
    return {"V_D": V_D, "shape": shape}
 

# --------------------------------------------------------------------------------------------------
# 7. Plots
# --------------------------------------------------------------------------------------------------
def plots(ris, title="", file=None, div=None):
    """
    3 figures: V-omega diagram, V-g diagram, root locus 

    Input: dictionary with the results of flutter_study, parameters, name of the file
    Output: 3 figures
    """

    V = ris["V"]
    nomi = ["mode 1 (Plunge)", "mode 2 (Pitch)"]

    # Figure 1: V-omega -----------------------------------------------------------------------------
    fig1, ax1 = plt.subplots()
    for j in range(2):
        ax1.plot(V, ris["omega"][:, j], label=nomi[j])
    for f in ris["flutter"]:
        ax1.plot(f["V_F"], f["omega_F"], "ko")
        ax1.annotate(f"V_F = {f['V_F']:.4f}", (f["V_F"], f["omega_F"]),
                     xytext=(8, 8), textcoords="offset points")
    if div is not None:
        ax1.axvline(div["V_D"], color="k", ls="--", lw=1.2, label=f"divergence V_D = {div['V_D']:.4f}")
    
    ax1.set_xlabel(r"$V = U/(b\,\omega_\theta)$")
    ax1.set_ylabel(r"$\omega/\omega_\theta$")
    ax1.set_title(r"Diagram V-$\omega$")
    ax1.legend()

    # Figure 2: V-g -----------------------------------------------------------------------------
    fig2, ax2 = plt.subplots(figsize=(10, 6), layout="constrained")
    for j in range(2):
        ax2.plot(V, ris["g"][:, j], label=nomi[j])
    for f in ris["flutter"]:
        ax2.plot(f["V_F"], 0.0, "ko")
        ax2.annotate(f"V_F = {f['V_F']:.4f}", (f["V_F"], 0.0),
                     xytext=(8, 8), textcoords="offset points")
    ax2.axhline(0.0, color="grey", lw=0.8)              # g = 0: stability boundary

    if div is not None:
        ax2.axvline(div["V_D"], color="k", ls="--", lw=1.2, label=f"divergence V_D = {div['V_D']:.4f}")

    ax2.set_ylim(max(ris["g"].min(), -1.5), max(ris["g"].max(), 0.0) + 0.2)
    ax2.set_xlabel(r"$V = U/(b\,\omega_\theta)$")
    ax2.set_ylabel("g = Re(p)/Im(p)")
    ax2.set_title("Diagram V-g   ( If g < 0 -> Stable system)")
    ax2.legend()

    #  Figure 3: root locus -----------------------------------------------------------------------------
    fig3, ax3 = plt.subplots(figsize=(10, 6), layout="constrained")
    s = ris["p"] * V[:, None]                           # eigenvalues s/omega_theta, 1 column per mode
    for j in range(2):
        linea, = ax3.plot(s[:, j].real, s[:, j].imag, label=nomi[j])
        colore = linea.get_color()                     
        ax3.plot(s[0, j].real, s[0, j].imag, "o", color=colore, mfc="none")     # circle = first velocity
        ax3.plot(s[-1, j].real, s[-1, j].imag, "s", color=colore, mfc="none")   # squadre = last velocity
    for f in ris["flutter"]:
        ax3.plot(0.0, f["omega_F"], "ko")                                       # al flutter Re(s) = 0 e Im(s) = omega_F/omega_theta
        ax3.annotate(f"V_F = {f['V_F']:.4f}", (0.0, f["omega_F"]),
                     xytext=(8, 8), textcoords="offset points")
    if div is not None:
        ax3.plot(0.0, 0.0, "kD", mfc="none", ms=9)                              # at divergence speed the eigenvalue has: s = 0
        ax3.annotate(f"V_D = {div['V_D']:.4f}", (0.0, 0.0),
                     xytext=(8, -16), textcoords="offset points")
    ax3.axvline(0.0, color="grey", lw=0.8)                                      # Im axis = stability boundary
    ax3.set_xlabel(r"Re$(s)/\omega_\theta$ = Re$(p)\,V$   (if Re$(s) < 0 \Rightarrow$ Stable mode)")
    ax3.set_ylabel(r"Im$(s)/\omega_\theta$")
    ax3.set_title(f"Root Locus, V ranges from {V[0]:.2f} (o) to {V[-1]:.2f} (□)")
    ax3.legend()

    figure = [fig1, fig2, fig3]
    if title:
        for fig in figure:
            fig.suptitle(title, fontsize=11)
    if file:
        base, ext = os.path.splitext(file)


    return figure

 # ----------------------------------------------------------------------------------------------
 # MAIN 
 # ----------------------------------------------------------------------------------------------
if __name__ == "__main__":
    par = {
        "mu": 20.0,          #  m/(pi rho b^2)
        "a": -1.0 / 5.0,     # EA position (in half chords from mid chord)
        "x_theta": 1.0 / 10.0,
        "r2": 6.0 / 25.0,
        "sigma": 2.0 / 5.0,  # omega_h / omega_theta
        "zeta_h": 0.0,
        "zeta_theta": 0.0,
    }
    V_vec = np.arange(0.05, 3.0, 0.01)

    ris = flutter_study(par, V_vec)

    IT = ris["iter"]
    print(f"Total PK iterations: {IT.sum()},  max per mode: {IT.max(axis=0)},  average per mode: {IT.mean(axis=0).round(2)}")

    V_vis = 2.18                                         # Detail at V = V_vis
    print(f"Detail iterations at V = {V_vis}:")
    print("  mode  it        k_old        k_new       |dk|        MAC")
    for d in ris["history"]:
        if abs(d["V"] - V_vis) < 1e-9:
            print(f"  {d['mode']+1:4d} {d['it']:3d}  {d['k']:15.10f} {d['k_new']:15.10f}  {d['dk']:9.2e}  {d['mac']:.8f}")
    for f in ris["flutter"]:
        print(f"Flutter (mode {f['mode'] + 1}): V_F = {f['V_F']:.4f}, k_F = {f['k_F']:.4f}, "
              f"omega_F/omega_theta = {f['omega_F']:.4f}")
    if not ris["flutter"]:
        print("No flutter in this speed range.")

    # Divergence  ----------------
    div = divergence(par)
    if div is None:
        print("No divergence.")
    else:
        V_D_analitycs = np.sqrt(par["mu"] * par["r2"] / (1.0 + 2.0 * par["a"]))
        print(f"Divergence: V_D = {div['V_D']:.4f}  (Closed form: {V_D_analitycs:.4f}),  " f"shape [h/b, theta] = {div['shape']}")
        if V_vec[-1] > div["V_D"]:
            print(f"  careful: V_vec is close to {V_vec[-1]:.2f} > V_D. Close to V_D PK is not accurate.")
 
    # Critical instability
    candidates = [("flutter", f["V_F"]) for f in ris["flutter"]]
    if div is not None:
        candidates.append(("Divergence", div["V_D"]))
    if candidates:
        tipo, V_crit = min(candidates, key=lambda c: c[1])
        print(f"Critical instability: {tipo} a V = {V_crit:.4f}")
 
    plots(ris, "mu = 20, a = -1/5, x_theta = 1/10, r2 = 6/25, sigma = 2/5",
            file="flutter_pk_mac.png", div=div)
    plt.show()
