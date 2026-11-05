"""
Grafici delle forme modali dell'ala di Goland.

Usa le funzioni di goland3D_flutter.py:
    grafico_modi_3d   deformata 3D dell'ala per ogni modo nel vuoto
    grafico_modi_2d   h(y)/b e theta(y) lungo l'apertura per ogni modo
    anima_forma       animazione di una forma (reale o complessa, per esempio il modo di flutter)

Cinematica della sezione:
    z(xi, y) = h(y) + xi * theta(y)      spostamento verso il basso di un punto a distanza xi dall'asse elastico
    w = -z                               spostamento verso l'alto, quello che si disegna
    xi in [-x_ea c, (1 - x_ea) c]        dal bordo d'attacco al bordo d'uscita (xi > 0 verso il TE)
Con theta > 0 (a cabrare) il bordo d'attacco sale: e' il controllo dei segni.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import animation

from goland3D_flutter import (parametri_goland, modello_modale, nomi_modi, forma_lungo_apertura,
                              studio_flutter)


# ---------------------------------------------------------------------------
# 1. Dalla forma ai gdl alla superficie dell'ala
# ---------------------------------------------------------------------------
def campo_spostamenti(d, fem, par, n_corda=13):
    """
    Input: vettore dei gdl d (senza incastro, reale), modello FEM, parametri, punti lungo la corda
    Output: X (corda, dal LE), Y (apertura), W (spostamento verso l'alto) su una griglia n_corda x n_nodi
            e i valori nodali h, theta
    """
    h, _, theta = forma_lungo_apertura(d)                       # beta non serve per disegnare: h e theta bastano
    y = fem["y"]
    c, x_ea = par["c"], par["x_ea"]
    x = np.linspace(0.0, c, n_corda)                            # coordinata lungo la corda, dal bordo d'attacco
    xi = x - x_ea * c                                           # distanza dall'asse elastico, positiva verso il TE
    X, Y = np.meshgrid(x, y, indexing="ij")
    W = -(h[None, :] + xi[:, None] * theta[None, :])            # spostamento verso l'alto
    return X, Y, W, h, theta


def scala(W, par, ampiezza):
    """Fattore che porta lo spostamento massimo a ampiezza * semiapertura (solo per la visualizzazione)"""
    return ampiezza * par["ell"] / max(np.max(np.abs(W)), 1e-300)


# ---------------------------------------------------------------------------
# 2. Disegno di una deformata su un asse 3D
# ---------------------------------------------------------------------------
def disegna_ala(ax, X, Y, W, W_ea, par, zlim, vmax):
    """Ala indeformata (contorno grigio), superficie deformata colorata con w e asse elastico deformato"""
    c, ell, x_ea = par["c"], par["ell"], par["x_ea"]

    # contorno dell'ala indeformata
    ax.plot([0, c, c, 0, 0], [0, 0, ell, ell, 0], [0, 0, 0, 0, 0], color="0.6", lw=1.0, ls="--")

    # superficie deformata
    ax.plot_surface(X, Y, W, facecolors=plt.cm.coolwarm(0.5 + 0.5 * W / vmax),
                    rstride=1, cstride=1, linewidth=0.2, edgecolor="k", shade=False, alpha=0.95)

    # asse elastico deformato: w = -h
    ax.plot(np.full(Y.shape[1], x_ea * c), Y[0], W_ea, color="k", lw=1.8)

    ax.set_xlim(0, c)
    ax.set_ylim(0, ell)
    ax.set_zlim(-zlim, zlim)
    ax.set_box_aspect((c, ell, 2 * zlim), zoom=1.25)
    ax.set_xticks([0, c], ["LE", "TE"])
    ax.set_yticks(np.arange(0, ell + 1e-9, 2.0))
    ax.set_ylabel("y [m]", labelpad=2)
    ax.set_zticks([])
    ax.view_init(elev=22, azim=-128)
    for asse in (ax.xaxis, ax.yaxis, ax.zaxis):
        asse.pane.set_alpha(0.0)


# ---------------------------------------------------------------------------
# 3. Tutti i modi in 3D
# ---------------------------------------------------------------------------
def grafico_modi_3d(modi, fem, par, n_grafico=None, ampiezza=0.12, file=None):
    """
    Una deformata 3D per ogni modo nel vuoto. Lo spostamento e' amplificato in modo che il massimo valga
    ampiezza * semiapertura: i modi sono normalizzati sulla massa e la loro ampiezza assoluta non ha significato.
    """
    Phi = np.asarray(modi["Phi"])
    omega = np.asarray(modi["omega"])
    nomi = nomi_modi(modi["quota_torsionale"])
    n = Phi.shape[1] if n_grafico is None else n_grafico
    n_col = 3 if n > 4 else 2
    n_rig = int(np.ceil(n / n_col))
    zlim = 1.15 * ampiezza * par["ell"]

    fig = plt.figure(figsize=(5.2 * n_col, 4.6 * n_rig), layout="constrained")
    for j in range(n):
        X, Y, W, h, _ = campo_spostamenti(Phi[:, j], fem, par)
        fatt = scala(W, par, ampiezza) * np.sign(W.flat[np.argmax(np.abs(W))])   # il segno di un modo e' arbitrario

        ax = fig.add_subplot(n_rig, n_col, j + 1, projection="3d")
        disegna_ala(ax, X, Y, W * fatt, -h * fatt, par, zlim, vmax=ampiezza * par["ell"])
        ax.set_title(f"Modo {j + 1}: {nomi[j]}\nω = {omega[j]:.2f} rad/s ({omega[j] / (2 * np.pi):.2f} Hz), "
                     f"torsione {100 * float(modi['quota_torsionale'][j]):.0f}%", fontsize=12)
    fig.suptitle("Modi nel vuoto dell'ala di Goland (spostamenti amplificati, rosso = verso l'alto)", fontsize=14)
    if file:
        fig.savefig(file, dpi=150, bbox_inches="tight")
        print(f"salvata: {file}")
    return fig


# ---------------------------------------------------------------------------
# 4. Componenti h(y)/b e theta(y) di ogni modo
# ---------------------------------------------------------------------------
def grafico_modi_2d(modi, fem, par, n_grafico=None, file=None):
    """
    Per ogni modo: h/b e theta lungo l'apertura, normalizzati al massimo tra i due.
    h/b e theta sono entrambi adimensionali, come q = [h/b, theta] nel codice 2D: si possono confrontare.
    """
    Phi = np.asarray(modi["Phi"])
    omega = np.asarray(modi["omega"])
    nomi = nomi_modi(modi["quota_torsionale"])
    n = Phi.shape[1] if n_grafico is None else n_grafico
    n_col = 3 if n > 4 else 2
    n_rig = int(np.ceil(n / n_col))
    y = fem["y"]

    fig, axs = plt.subplots(n_rig, n_col, figsize=(5.2 * n_col, 3.6 * n_rig), layout="constrained",
                            sharex=True, sharey=True, squeeze=False)
    for j in range(n):
        h, _, theta = forma_lungo_apertura(Phi[:, j])
        hb = h / par["b"]
        _, _, W, _, _ = campo_spostamenti(Phi[:, j], fem, par)
        segno = np.sign(W.flat[np.argmax(np.abs(W))])                   # stesso segno del grafico 3D
        hb, theta = segno * hb, segno * theta
        s = max(np.max(np.abs(hb)), np.max(np.abs(theta)))
        ax = axs.flat[j]
        ax.plot(y, hb / s, label="h / b  (+ when moves down)")
        ax.plot(y, theta / s, "--", label="θ  (+ when the LE goes up)")
        ax.axhline(0.0, color="grey", lw=0.8)
        ax.set_title(f"Mode {j + 1}: {nomi[j]}, ω = {omega[j]:.1f} rad/s", fontsize=12)
    for ax in axs.flat[n:]:
        ax.set_visible(False)
    for ax in axs[-1]:
        ax.set_xlabel("y [m]")
    axs.flat[0].legend(loc="lower left")
    fig.suptitle("Normalized mode shapes components along the span ", fontsize=14)
    if file:
        fig.savefig(file, dpi=150, bbox_inches="tight")
        print(f"salvata: {file}")
    return fig


# ---------------------------------------------------------------------------
# 5. Animazione di una forma (reale o complessa)
# ---------------------------------------------------------------------------
def anima_forma(d, fem, par, titolo="", ampiezza=0.12, n_fotogrammi=48, file=None):
    """
    Anima d(t) = Re(d e^{i phi}), phi da 0 a 2 pi.
    Con un modo nel vuoto d e' reale: tutti i punti oscillano in fase.
    Con il modo di flutter d = Phi eta_F e' complesso: flessione e torsione sono sfasate,
    ed e' questo sfasamento che permette all'aria di fare lavoro positivo sull'ala.
    """
    d = np.asarray(d, dtype=complex)
    # fase scelta in modo che theta all'estremita' sia reale: solo estetica
    _, _, th = forma_lungo_apertura(d)
    d = d * np.exp(-1j * np.angle(th[-1]))
    _, _, W_re, _, _ = campo_spostamenti(d.real, fem, par)
    _, _, W_im, _, _ = campo_spostamenti(d.imag, fem, par)
    fatt = scala(np.sqrt(W_re**2 + W_im**2), par, ampiezza)       # massimo dell'inviluppo = ampiezza * ell
    zlim = 1.15 * ampiezza * par["ell"]

    fig = plt.figure(figsize=(7, 5.6), layout="constrained")
    ax = fig.add_subplot(projection="3d")

    def fotogramma(i):
        ph = 2 * np.pi * i / n_fotogrammi
        X, Y, W, h, _ = campo_spostamenti((d * np.exp(1j * ph)).real, fem, par)
        ax.clear()
        disegna_ala(ax, X, Y, W * fatt, -h * fatt, par, zlim, vmax=ampiezza * par["ell"])
        ax.set_title(titolo, fontsize=12)
        return []

    anim = animation.FuncAnimation(fig, fotogramma, frames=n_fotogrammi, interval=60, blit=False)
    if file:
        anim.save(file, writer=animation.PillowWriter(fps=16))
        print(f"salvata: {file}")
    return anim


def anima_modo(modi, fem, par, j, **opz):
    """Animazione del modo nel vuoto j (indice da 0)"""
    nomi = nomi_modi(modi["quota_torsionale"])
    om = float(modi["omega"][j])
    return anima_forma(np.asarray(modi["Phi"])[:, j], fem, par,
                       titolo=f"Modo {j + 1}: {nomi[j]}, ω = {om:.2f} rad/s", **opz)


def anima_flutter(f, modi, fem, par, **opz):
    """Animazione del modo di flutter: f e' un elemento di ris['flutter'] di studio_flutter"""
    d = np.asarray(modi["Phi"]) @ f["eta_F"]
    return anima_forma(d, fem, par, titolo=f"Modo di flutter: U_F = {f['U_F']:.1f} m/s, "
                                           f"ω_F = {f['omega_F']:.2f} rad/s", **opz)


# ---------------------------------------------------------------------------
# ESEMPIO
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    par = parametri_goland()
    mod, fem, modi = modello_modale(par, n_el=40, n_modi=6)

    grafico_modi_3d(modi, fem, par, file="goland_modi_3d.png")
    grafico_modi_2d(modi, fem, par, file="goland_modi_2d.png")

    # animazioni: un modo nel vuoto e il modo di flutter
    a1 = anima_modo(modi, fem, par, 1, file="goland_modo2.gif")
    ris = studio_flutter(mod, np.arange(10.0, 200.0 + 1e-9, 2.0), verbose=False)
    if ris["flutter"]:
        a2 = anima_flutter(ris["flutter"][0], modi, fem, par, file="goland_modo_flutter.gif")
    plt.show()
