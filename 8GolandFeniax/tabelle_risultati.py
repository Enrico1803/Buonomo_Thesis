"""
Trasforma i file .npy di FENIAX in tabelle leggibili e le salva in CSV.

Per ogni cartella di risultati crea tre tabelle:
    <cartella>_nodi.csv    una riga per nodo:   y, spostamenti [mm], rotazioni [mrad]          (da ra e Cab)
    <cartella>_tratti.csv  una riga per tratto: forze e momenti interni, deformazioni          (da X2 e X3)
    <cartella>_modi.csv    una riga per modo:   omega e coordinata modale q                     (da omega e q)

"""

import pathlib
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

GRIGLIA = pathlib.Path("FEM_goland") / "structuralGrid"
PASSO = -1                      # Passo di carico da leggere. In questo caso ce n'è solo 1 quindi bisogna prendere -1


def carica(cartella):
    c = pathlib.Path(cartella)
    s = c / "StaticSystem_s1"
    return {"q": np.load(s / "q.npy"), "ra": np.load(s / "ra.npy"), "Cab": np.load(s / "Cab.npy"),
            "X2": np.load(s / "X2.npy"), "X3": np.load(s / "X3.npy"),
            "C0ab": np.load(c / "Modes" / "C0ab.npy"), "omega": np.load(c / "Modes" / "omega.npy")}


def tabella_nodi(r, X0):
    """
    Spostamenti e rotazioni di ogni nodo, nel sistema globale.
    
    INPUT:
    OUTPUT: posizione dei nodi lungo l'apertura, spostamenti lungo x,y e z, rotazioni attorno agli assi globali
    """
    u = r["ra"][PASSO] - X0                                           # u è  il vettore spostamento = posizione finale - iniziale
    R = np.einsum("ijn,kjn->ikn", r["Cab"][PASSO], r["C0ab"])         # R è la matrice di rotazione di ogni sezione. Ha dimensione (3, 3, n_nodi)

    rot = Rotation.from_matrix(np.moveaxis(R, -1, 0)).as_rotvec()     # (n_nodi, 3)

    return pd.DataFrame({
        "y [m]": X0[1],
        "ux [mm]": 1e3 * u[0], "uy [mm]": 1e3 * u[1], "uz [mm]": 1e3 * u[2],
        "rot_x [mrad]": 1e3 * rot[:, 0], "rot_y [mrad]": 1e3 * rot[:, 1], "rot_z [mrad]": 1e3 * rot[:, 2],
    }).rename_axis("nodo")


def tabella_tratti(r, X0):
    """
    Forze interne (X2) e deformazioni (X3) nel sistema locale, a meta' di ogni tratto (colonne 1..n).
    """

    X2 = r["X2"][PASSO][:, 1:]
    X3 = r["X3"][PASSO][:, 1:]                  # la colonna 0 (incastro) e' in un altro sistema
    y_medio = 0.5 * (X0[1, 1:] + X0[1, :-1])    # Questa è la coordinata del punto medio di ogni tratto
    
    return pd.DataFrame({
        "y_medio [m]": y_medio,
        "N assiale [N]": X2[0], "taglio piano [N]": X2[1], "taglio vert [N]": X2[2],
        "M torcente [Nm]": X2[3], "M flettente [Nm]": X2[4], "M piano [Nm]": X2[5],
        "dtheta/dy [1/m]": X3[3], "curvatura flap [1/m]": X3[4],
    }, index=pd.RangeIndex(1, X2.shape[1] + 1, name="tratto"))


def tabella_modi(r):
    return pd.DataFrame({"omega [rad/s]": r["omega"], "f [Hz]": r["omega"] / (2 * np.pi), "q": r["q"][PASSO]},
                        index=pd.RangeIndex(1, len(r["omega"]) + 1, name="modo"))




if __name__ == "__main__":
    X0 = np.loadtxt(GRIGLIA, comments="#", usecols=(0, 1, 2)).T      # posizioni iniziali dei nodi (3, n_nodi)

    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", lambda v: f"{v:12.5g}")

    for cartella in ["risultati_forza", "risultati_coppia"]:
        r = carica(cartella)
        nodi, tratti, modi = tabella_nodi(r, X0), tabella_tratti(r, X0), tabella_modi(r)

        nodi.to_csv(f"{cartella}_nodi.csv", float_format="%.8g")
        tratti.to_csv(f"{cartella}_tratti.csv", float_format="%.8g")
        modi.to_csv(f"{cartella}_modi.csv", float_format="%.8g")

        print(f"\n{'=' * 30} {cartella} {'=' * 30}")
        print("\nNodi (ogni 5 nodi):")
        print(nodi.iloc[::5].to_string())
        print("\nTratti (ogni 5 tratti):")
        print(tratti.iloc[::5].to_string())
        print("\nModi (primi 6):")
        print(modi.head(6).to_string())
        print(f"\nsalvati: {cartella}_nodi.csv, {cartella}_tratti.csv, {cartella}_modi.csv")
