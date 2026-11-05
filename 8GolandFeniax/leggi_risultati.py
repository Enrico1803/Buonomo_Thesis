"""
Lettura dei risultati di FENIAX per le due prove statiche di Goland (forza e coppia all'estremita').

Cosa c'e' in ogni cartella:
    config.yaml        tutte le impostazioni usate (anche quelle lasciate al valore predefinito)
    feniax.log         lo stesso testo del terminale, con data e ora
    Modes/             modi intrinseci (phi1, phi2, psi2l, C0ab, omega, ...)
    Couplings/         alpha1, alpha2 (controlli di ortogonalita'), gamma1, gamma2 (termini non lineari)
    StaticSystem_s1/   LA SOLUZIONE:
        q    (n_carichi, n_modi)          coordinate modali trovate dal Newton (sono le q2, forze interne)
        ra   (n_carichi, 3, n_nodi)       posizione [x, y, z] di ogni nodo deformato, sistema globale
        Cab  (n_carichi, 3, 3, n_nodi)    orientamento di ogni sezione deformata (colonne = assi locali)
        X2   (n_carichi, 6, n_nodi)       forze e momenti interni, sistema LOCALE della sezione
        X3   (n_carichi, 6, n_nodi)       deformazioni e curvature, sistema LOCALE della sezione

Sistema locale (dalla C0ab): asse 1 lungo la trave (= y globale), asse 2 verso il bordo d'attacco (= -x globale),
asse 3 verso l'alto (= z globale).

Quindi in X2 e X3 le 6 righe sono:
    X2: [N assiale, taglio nel piano, taglio verticale, momento torcente, momento flettente (flap), momento nel piano]
    X3: [allungamento, scorrimento, scorrimento, d(theta)/dy, curvatura flap, curvatura nel piano]
X2 e X3 nella colonna i (i >= 1) sono valutati a meta' del tratto tra il nodo i-1 e il nodo i.
La colonna 0 (incastro) e' scritta nel sistema globale: non si confronta con le altre.
"""

import pathlib
import numpy as np
import matplotlib.pyplot as plt

EI, GJ, L = 9.77e6, 0.99e6, 6.096
P, T = 1000.0, 1000.0                    # carichi usati nelle due prove


def carica(cartella):
    """
    Questa funzione carica i file npy presenti in return. Se i risultati non sono salvati dentro "StaticSystem_1" cambia il nome.
    """
    c = pathlib.Path(cartella)
    s = c / "StaticSystem_s1"
    return {"q": np.load(s / "q.npy"), "ra": np.load(s / "ra.npy"), "Cab": np.load(s / "Cab.npy"),
            "X2": np.load(s / "X2.npy"), "X3": np.load(s / "X3.npy"), "C0ab": np.load(c / "Modes" / "C0ab.npy")}


def rotazioni(r):
    """
    Questa funzione calcola la rotazione di ogni sezione rispetto alla configurazione indeformata: R_i = Cab_i C0ab_i^T
    """
    Cab, C0 = r["Cab"][-1], r["C0ab"]                      # ultimo passo di carico
    return np.einsum("ijn,kjn->ikn", Cab, C0)              # (3, 3, n_nodi)


if __name__ == "__main__":
    F = carica("risultati_forza")
    C = carica("risultati_coppia")
    y = np.linspace(0.0, L, F["ra"].shape[-1])             # coordinate y dei nodi indeformati (come nella structuralGrid)
    ym = 0.5 * (y[1:] + y[:-1])                            # punti medi dei tratti, dove stanno X2 e X3

    # ---------------- Prova 1: forza P in z all'estremita' ----------------
    w = F["ra"][-1, 2, :]                                  # z dei nodi = spostamento verticale (all'inizio z = 0)
    R = rotazioni(F)
    pendenza = np.arctan2(R[2, 1], R[1, 1])                # rotazione attorno a x globale = d(uz)/dy
    M_flap = -F["X2"][-1, 4, 1:]                           # momento flettente (segno del sistema locale cambiato)
    taglio = F["X2"][-1, 2, 1:]
    curv = -F["X3"][-1, 4, 1:]

    print("PROVA 1: forza 1 kN verso l'alto all'estremita'")
    print(f"  coordinate modali q (prime 4): {np.round(F['q'][-1, :4], 4)}")
    print(f"  w_tip      = {1e3 * w[-1]:.4f} mm      (trave {1e3 * P * L**3 / (3 * EI):.4f})")
    print(f"  pendenza   = {1e3 * pendenza[-1]:.4f} mrad    (trave {1e3 * P * L**2 / (2 * EI):.4f})")
    print(f"  accorciamento dell'estremita' in y = {1e6 * (F['ra'][-1, 1, -1] - L):.2f} micrometri (effetto non lineare)")
    print(f"  momento alla radice (meta' 1° tratto) = {M_flap[0]:.1f} N m   (trave {P * (L - ym[0]):.1f})")
    print(f"  taglio: min {taglio.min():.0f}, max {taglio.max():.0f} N   (trave {P:.0f} costante)")

    # ---------------- Prova 2: coppia T attorno a y all'estremita' ----------------
    R = rotazioni(C)
    theta = np.arctan2(R[0, 2], R[0, 0])                   # rotazione attorno a y globale = torsione
    M_tor = C["X2"][-1, 3, 1:]
    print("\nPROVA 2: coppia 1 kN m (cabrare) all'estremita'")
    print(f"  coordinate modali q (prime 4): {np.round(C['q'][-1, :4], 4)}")
    print(f"  theta_tip  = {1e3 * theta[-1]:.4f} mrad    (trave {1e3 * T * L / GJ:.4f})")
    print(f"  momento torcente: min {M_tor.min():.2f}, max {M_tor.max():.2f} N m   (trave {T:.0f} costante)")
    print(f"  d(theta)/dy = {C['X3'][-1, 3, 1]:.6f} 1/m        (trave T/GJ = {T / GJ:.6f})")

    # ---------------- Grafici ----------------
    fig, ax = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
    ax[0, 0].plot(y, 1e3 * w, "o", ms=4, label="FENIAX")
    ax[0, 0].plot(y, 1e3 * P * y**2 * (3 * L - y) / (6 * EI), "k-", lw=1, label="trave")
    ax[0, 0].set(title="Forza: spostamento w(y)", xlabel="y [m]", ylabel="w [mm]")
    ax[0, 1].plot(ym, M_flap, "o", ms=4, label="FENIAX (X2)")
    ax[0, 1].plot(y, P * (L - y), "k-", lw=1, label="trave")
    ax[0, 1].set(title="Forza: momento flettente", xlabel="y [m]", ylabel="M [N m]")
    ax[0, 2].plot(ym, taglio, "o-", ms=4, label="FENIAX (X2)")
    ax[0, 2].axhline(P, color="k", lw=1, label="trave")
    ax[0, 2].set(title="Forza: taglio (converge piu' lentamente)", xlabel="y [m]", ylabel="V [N]")
    ax[1, 0].plot(y, 1e3 * theta, "o", ms=4, label="FENIAX")
    ax[1, 0].plot(y, 1e3 * T * y / GJ, "k-", lw=1, label="trave")
    ax[1, 0].set(title="Coppia: rotazione θ(y)", xlabel="y [m]", ylabel="θ [mrad]")
    ax[1, 1].plot(ym, M_tor, "o", ms=4, label="FENIAX (X2)")
    ax[1, 1].axhline(T, color="k", lw=1, label="trave")
    ax[1, 1].set(title="Coppia: momento torcente", xlabel="y [m]", ylabel="T [N m]")
    ax[1, 2].bar(np.arange(1, 11), F["q"][-1, :10], width=0.4, label="forza", align="edge")
    ax[1, 2].bar(np.arange(1, 11), C["q"][-1, :10], width=-0.4, label="coppia", align="edge")
    ax[1, 2].set(title="Coordinate modali q (primi 10 modi)", xlabel="modo", ylabel="q")
    for a in ax.flat:
        a.legend()
        a.grid(True)
    fig.savefig("risultati_statica.png", dpi=150)
    print("\nsalvata: risultati_statica.png")
    plt.show()
