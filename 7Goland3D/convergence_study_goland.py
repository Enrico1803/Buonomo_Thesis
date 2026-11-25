"""
Convergence study for goland3D_flutter.py

Every model is compared with a very refined one. It's possible to see:
1. Relative error wrt number of elements: frequencies, U_F, omega_F and shape of the flutter mdoe
2. errore vs number of modes + fattori di partecipazione |eta_F| del modo di flutter
"""

import numpy as np
import matplotlib.pyplot as plt
import goland3D_flutter as gf

COL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]  # ordine fisso
GRID = dict(color="#d9d9d9", lw=0.6)

par = gf.goland_parameters()                    # Nominal parameters of the Goland wing
U_vec = np.arange(40.0, 170.0 , 2.0)
N_EL = [5, 10, 15, 20, 30, 40, 60, 80]
N_MODES = [2, 3, 4, 5, 6, 8, 10]

N_EL_REF = 180
N_MODES_REF = 30

y_cmp = np.linspace(0.0, par["ell"], 181)       # This is a grid with 181 points. It's necessary to compare the mode shapes obtained with different meshes


def case(n_el, n_modes):
    """
    This function perform an analysis and computer frequencies, flutter point and shape of the mode of flutter.

    Output: frequencies, velocity and angular frequency of flutter, interpolated shape,weigth of every structural mode in the flutter,
            index j of which mode encounters flutter, all the results ris, labels of the modes
    """

    mod, fem, modi = gf.modal_model(par, n_el, n_modes)   # output: reduced mode, complete FEM and structural modes
    ris = gf.flutter_study(mod, U_vec, verbose=False)      # output: flutter points in the speed range studied

    f = ris["flutter"][0]                                   # The most critical flutter

    h, _, th = gf.shape_along_span(np.asarray(modi["Phi"]) @ f["eta_F"])
    h = h / th[-1]      # Normalization with the tip value
    th = th / th[-1]    # Normalization with the tip value

    interp = lambda v: np.interp(y_cmp, fem["y"], v.real) + 1j * np.interp(y_cmp, fem["y"], v.imag)
    shape = np.concatenate([interp(h) / par["b"], interp(th)])
    return dict(omega=np.asarray(modi["omega"]), U_F=f["U_F"], w_F=f["omega_F"], shape=shape,
                eta=np.abs(f["eta_F"]), j=f["modo"], ris=ris, nomi=gf.modes_names(modi["torsional_part"]))


def mac(a, b):      # Complex mac
    return np.abs(np.vdot(a, b)) ** 2 / (np.vdot(a, a).real * np.vdot(b, b).real)


def err(x, ref):    # Relative error
    return np.abs(np.asarray(x) / ref - 1.0)


# ---------------------------------------------------------------- 
# CONVERGENCE STUDY REGARDING THE NUMBER OF ELEMENTS
# ---------------------------------------------------------------- 
ref_el = case(N_EL_REF, 6)              # 180 elements and 6 modes
cas_el = [case(ne, 6) for ne in N_EL]   # all the other cases. always 6 modes

# Plot
fig, ax = plt.subplots(1, 2, figsize=(13, 5.2), layout="constrained")
ne = np.array(N_EL, float)      # Number of elements

# For the mode i plot the relative error of omega_i wrt the reference omega_i
for i, nome in enumerate(ref_el["nomi"][:4]):
    ax[0].loglog(ne, [err(c["omega"][i], ref_el["omega"][i]) for c in cas_el], "o-", color=COL[i],
                 label=f"ω{i + 1} ({nome})")

ax[0].set(xlabel="number of elements", ylabel="relative error", title="Frequencies with 6 modes")

ax[1].loglog(ne, [err(c["U_F"], ref_el["U_F"]) for c in cas_el], "o-", color=COL[0], label="$U_F$")
ax[1].loglog(ne, [err(c["w_F"], ref_el["w_F"]) for c in cas_el], "s-", color=COL[1], label="$\\omega_F$")


ax[1].set(xlabel="number of elements", ylabel="relative error", title=f"Flutter (rif. {N_EL_REF} el.: $U_F$ = {ref_el['U_F']:.3f} m/s)")

for a in ax:
    a.grid(True, which="both", **GRID)
    a.legend(frameon=False)
    a.set_xticks(N_EL, [str(n) for n in N_EL])
    a.xaxis.set_minor_formatter(plt.NullFormatter())


# ---------------------------------------------------------------- 
# CONVERGENCE STUDY REGARDING THE NUMBER OF MODES
# ---------------------------------------------------------------- 
""""
With the modal reduction: $$q(t) = phi eta(t) = sum (phi_j eta_j(t))    where   j = 1,...,n are the modes of the structure
The deformed configuration at flutter can be identified using this formula.

Normalizing the modes wrt the mass the kinetic energy of the flutter mode is:
T = 1/2 w_f^2 d_f^H M d_f = 1/2 w_f^2 eta_f^H phi^T M phi eta_F = 1/2 w_f^2 sum (eta_F,j ^ 2)

Then |η_j|² / Σ_k |η_k|² can give the fraction of kinetic energy of the flutter mode related to the mode j
"""

ref_m = case(40, N_MODES_REF)            # 40 elements and 30 modes
cas_m = [case(40, nm) for nm in N_MODES]

fig, ax = plt.subplots(1, 2, figsize=(13, 5.2), layout="constrained")
ax[0].semilogy(N_MODES, [err(c["U_F"], ref_m["U_F"]) for c in cas_m], "o-", color=COL[0], label="$U_F$")
ax[0].semilogy(N_MODES, [err(c["w_F"], ref_m["w_F"]) for c in cas_m], "s-", color=COL[1], label="$\\omega_F$")

ax[0].set(xlabel="number of modes", ylabel="relative error",
          title=f"Modal truncation (rif. {N_MODES_REF} modi, 40 el.)", xticks=N_MODES)
ax[0].grid(True, which="both", **GRID)
ax[0].legend(frameon=False)

eta = ref_m["eta"]**2 / np.sum(ref_m["eta"]**2)         # Kinetic energy fraction
nm_show = 10
ax[1].bar(np.arange(1, nm_show + 1), eta[:nm_show], color=COL[0], width=0.6)
ax[1].set_yscale("log")
etichette = [str(i + 1) + "\n" + n.replace("ª ", "ª\n") for i, n in enumerate(ref_m["nomi"][:nm_show])]
ax[1].set_xticks(np.arange(1, nm_show + 1), etichette, fontsize=9)

for i, v in enumerate(eta[:nm_show]):
    ax[1].annotate(f"{v:.1e}" if v < 0.1 else f"{v:.2f}", (i + 1, v), ha="center", va="bottom", fontsize=9,
                   xytext=(0, 2), textcoords="offset points")
ax[1].set(ylabel="$|\\eta_j|^2 / \\sum_k |\\eta_k|^2$", title="Partecipation of each structural mode to the flutter energy")
ax[1].grid(True, axis="y", which="major", **GRID)

plt.show()
