"""
This python file computes the flutter speed of the uCRM-9 wing with the p-k method.

In order to work extract_K_M_matrices.py and extract_AIC_Qhh.py must have been run before.

  1. Modal model : Mhh, Khh (TACS) and Qhh(Ma, k) (PanelAero) read from results/aero/Qhh_<spline>.npz
  2. p-k         : speed sweep at constant density (altitude) with the AIC of one Mach number
  3. Flutter     : a mode whose Re(p) goes from negative to positive values. U_F is refined with brentq
  4. Divergence  : static instability from Qhh(k = 0)
  5. Plots       : V-f, V-g, root locus, participation of the structural modes, flutter mode on the aerodynamic panels
  6. (optional)  : convergence wrt the number of modes, as for the Goland wing

Note: the AIC are computed at one Mach number (0.85) while the speed changes at constant density. The flutter point is
then "non-matched": U_F / a(h) is in general different from 0.85. The Mach number at U_F is printed to check this.

The files are saved in the folder results/flutter.
"""

import os
import time
import numpy as np
import matplotlib.pyplot as plt

import ucrm_flutter_package as uf

# Paths -------------------------------------------------------------------
FOLDER = os.path.dirname(os.path.abspath(__file__))                     # this line identifies the path where this code is saved
RESULTS = os.path.join(FOLDER, "results")                               # eigenvectors.npy, etichette_f.npy
AERO_RESULTS = os.path.join(RESULTS, "aero")                            # Qhh, spline and aerogrid
FLUTTER_RESULTS = os.path.join(RESULTS, "flutter")                      # results of this file
SPLINE = "rbf"                                                          # same "method" of SPLINE in extract_AIC_Qhh.py
BASIS = "wendland_c2"
TAG = f"{SPLINE}_{BASIS}"
QHH_FILE = os.path.join(AERO_RESULTS, f"Qhh_{TAG}.npz")

# Settings -------------------------------------------------------------------
MACH = 0.85                                         # Mach number of the AIC used (it must be in the Qhh file)
ALTITUDE = 11278.0                                  # [m] = 37000 ft: cruise of the CRM at Ma = 0.85. The density comes from here
N_MODES = 30                                        # number of structural modes in the flutter analysis (the first N_MODES)
ZETA = 0.0                                          # modal structural damping (0 = no structural damping)
VARIANT = "rodden"                                  # "rodden" (p-k of Nastran) or "hassig": same U_F, different g far from g = 0
U_VEC = np.arange(50.0, 600.0 + 1e-9, 5.0)          # speeds of the sweep (TAS) [m/s]
PLOT_FLUTTER_MODE = True                            # flutter mode on the aerodynamic panels (needs eigenvectors.npy)
CONVERGENCE_MODES = False                           # True: flutter with an increasing number of modes
N_MODES_LIST = [5, 10, 15, 20, 25, 30]
# -------------------------------------------------------------------

os.makedirs(FLUTTER_RESULTS, exist_ok=True)

rho, a = uf.isa(ALTITUDE)                                               # density and speed of sound at the altitude

# 1) Modal model -------------------------------------------------------------------
mod = uf.load_modal_model(QHH_FILE, MACH, rho, n_modes=N_MODES, zeta=ZETA)
f0 = np.asarray(mod["omega"]) / (2.0 * np.pi)
k_tab = np.asarray(mod["k_tab"])
print(f"1) Modal model with {len(f0)} modes. The frequencies in [Hz] are:", np.round(f0, 3))
print(f"   Qhh at Ma = {MACH}, c_ref = {2.0 * mod['b']:.3f} m, {len(k_tab)} reduced frequencies from {k_tab[0]:g} to {k_tab[-1]:g}")
print(f"   Altitude {ALTITUDE:.0f} m: rho = {rho:.4f} kg/m^3, a = {a:.2f} m/s  ->  speed at Ma = {MACH}: {MACH * a:.1f} m/s")

# 2) p-k speed sweep -------------------------------------------------------------------
t0 = time.time()
ris = uf.flutter_study(mod, U_VEC, variant=VARIANT)
print(f"2) p-k ({VARIANT}) from {U_VEC[0]:.0f} to {U_VEC[-1]:.0f} m/s ({len(U_VEC)} speeds) in {time.time() - t0:.1f} s. "
      f"Min MAC between 2 speeds: {ris['mac'].min():.4f}. Max iterations: {ris['iter'].max()}")

# 3) Flutter points -------------------------------------------------------------------
for f in ris["flutter"]:
    print(f"3) {f['kind']} of mode {f['mode'] + 1} ({f0[f['mode']]:.3f} Hz): U_F = {f['U_F']:.2f} m/s (TAS), "
          f"EAS = {f['EAS_F']:.2f} m/s, q_F = {f['q_F']:.0f} Pa, Ma = {f['U_F'] / a:.3f}, "
          f"f_F = {f['f_F']:.3f} Hz, k_F = {f['k_F']:.4f}")
if ris["flutter"]:
    fc = ris["flutter"][0]
    print(f"   check at the critical point: sigma_min / sigma_max = {fc['sigma_ratio']:.1e}")
    if fc["k_F"] > ris["k_max"]:
        print(f"   WARNING: k_F = {fc['k_F']:.3f} > k_max = {ris['k_max']:g}: Qhh is extrapolated, extend K_RED")
    out = np.where(fc["k_modes"] > ris["k_max"])[0]
    if len(out):
        print(f"   at U_F the modes {[int(j) + 1 for j in out]} have k > k_max (Qhh extrapolated). Their weight in the flutter mode is "
              f"{100.0 * uf.participation(fc['eta_F'])[out].sum():.2f}%")
    if abs(fc["U_F"] / a - MACH) > 0.02:
        print(f"   note: non-matched point, Ma at U_F = {fc['U_F'] / a:.3f} while the AIC are at Ma = {MACH}")
elif ris["unstable_at_start"]:
    print(f"3) No crossing found, but modes {[j + 1 for j in ris['unstable_at_start']]} are unstable already at "
          f"U = {U_VEC[0]:.0f} m/s: lower the first speed of U_VEC (or check Qhh)")
else:
    print("3) No flutter in this range of speed: extend U_VEC")

# 4) Divergence -------------------------------------------------------------------
div = uf.divergence(mod)
if div is None:
    print("4) No divergence")
else:
    print(f"4) Divergence: U_D = {div['U_D']:.2f} m/s (TAS), EAS = {div['EAS_D']:.2f} m/s, q_D = {div['q_D']:.0f} Pa")

candidates = [(f["kind"], f["U_F"]) for f in ris["flutter"]]
if div is not None:
    candidates.append(("divergence", div["U_D"]))
if candidates:
    kind, U_crit = min(candidates, key=lambda c: c[1])
    ratio = f", {U_crit / (MACH * a):.3f} times the speed at Ma = {MACH}" if MACH > 0 else ""
    print(f"   Critical instability: {kind} at U = {U_crit:.2f} m/s (TAS){ratio}")

# 5) Save -------------------------------------------------------------------
fc = ris["flutter"][0] if ris["flutter"] else None
out_file = os.path.join(FLUTTER_RESULTS, f"flutter_{TAG}_{VARIANT}.npz")
np.savez(out_file, U=ris["U"], p=ris["p"], k=ris["k"], g=ris["g"], omega=ris["omega"], sigma=ris["sigma"],
         mac=ris["mac"], freq_hz=f0, Mach=MACH, altitude=ALTITUDE, rho=rho, b=mod["b"], variant=VARIANT,
         U_F=np.nan if fc is None else fc["U_F"], f_F=np.nan if fc is None else fc["f_F"],
         k_F=np.nan if fc is None else fc["k_F"], mode_F=-1 if fc is None else fc["mode"],
         eta_F=np.zeros(len(f0)) if fc is None else fc["eta_F"])
print(f"5) Results saved in {out_file}")

# 6) Plots -------------------------------------------------------------------
panels = None
if PLOT_FLUTTER_MODE and ris["flutter"]:
    Phi = np.load(os.path.join(RESULTS, "eigenvectors.npy"))[:, :N_MODES]          # structural modes (f set)
    labels = np.load(os.path.join(RESULTS, "etichette_f.npy"))
    spl = np.load(os.path.join(AERO_RESULTS, f"spline_{TAG}.npz"))
    ag = np.load(os.path.join(AERO_RESULTS, "aerogrid.npz"))
    Uz = uf.nodal_displacements(Phi, labels, spl["grid_ids"], component=3)        # u_z of the spline nodes (n_s, N_MODES)
    W = 0.5 * (spl["H_l"] + spl["H_j"]) @ Uz                                       # u_z at the 50% chord of the panels
    panels = (ag["corners"], W)

uf.plots(ris, mod, div, panels=panels,
         title=f"uCRM-9, Ma = {MACH} (AIC), h = {ALTITUDE:.0f} m, {len(f0)} modes, p-k {VARIANT}",
         file=os.path.join(FLUTTER_RESULTS, f"flutter_{TAG}.png"))

# 7) Convergence wrt the number of modes (as for the Goland wing) ----------------------------------------
if CONVERGENCE_MODES:
    print("\n Convergence wrt the number of modes:")
    UF_modes, fF_modes = [], []
    for nm in N_MODES_LIST:
        mod_nm = uf.load_modal_model(QHH_FILE, MACH, rho, n_modes=nm, zeta=ZETA)
        ris_nm = uf.flutter_study(mod_nm, U_VEC, variant=VARIANT, verbose=False)
        if ris_nm["flutter"]:
            f = ris_nm["flutter"][0]
            UF_modes.append(f["U_F"])
            fF_modes.append(f["f_F"])
            print(f"  {nm:3d} modes: U_F = {f['U_F']:.2f} m/s, f_F = {f['f_F']:.3f} Hz (mode {f['mode'] + 1})")
        else:
            UF_modes.append(np.nan)
            fF_modes.append(np.nan)
            print(f"  {nm:3d} modes: no flutter in this range of speed.")

    UF_modes, fF_modes = np.array(UF_modes), np.array(fF_modes)
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    ax.semilogy(N_MODES_LIST[:-1], np.abs(UF_modes[:-1] / UF_modes[-1] - 1.0), "o-", color=uf.COL[0], label="$U_F$")
    ax.semilogy(N_MODES_LIST[:-1], np.abs(fF_modes[:-1] / fF_modes[-1] - 1.0), "s-", color=uf.COL[1], label="$f_F$")
    ax.set(xlabel="number of modes", ylabel="relative error", xticks=N_MODES_LIST[:-1],
           title=f"Modal truncation (ref. {N_MODES_LIST[-1]} modes)")
    ax.grid(True, which="both")
    ax.legend(frameon=False)
    fig.savefig(os.path.join(FLUTTER_RESULTS, "flutter_modal_convergence.png"), dpi=150, bbox_inches="tight")

plt.show()
