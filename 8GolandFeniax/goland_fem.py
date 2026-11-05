""""
Questa funzione costruisce per FENIAX:
    Ka.npy:             Matrice di rigidezza della struttura con righe e colonne corrispondenti ai vincoli eliminate
    Ma.npy:             Matrice di massa della struttura
    eingenvals.npy:     omega^2 di tutti i modi della struttura
    eigenvecs.npy:      autovettori normalizzati rispetto la massa
    structuralGrid:     coordinate dei nodi

Sistema di riferimento: x verso il bordo d'uscita, y lungo l'apertura (su EA) e z verso l'alto.
I nodi sono sull' asse elastico
"""

import pathlib      # Serve a gestire i percorsi dei files nelle cartelle
import numpy as np
import scipy.linalg

# -----------------------------------------------------------------
# DATI ALA DI GOLAND
# -----------------------------------------------------------------
ell = 6.096                 # Apertura dell'ala
c = 1.8288
EI = 9.77e6
GJ = 0.99e6
m = 35.71
I_theta = 8.64              # Momento d'inerzia
x_ea = 0.33
x_cg = 0.43
b = c/2
x_theta = 2*(x_cg-x_ea)     # Distanza tra EA e CG. Si misura in semicorde
S_theta = m * b * x_theta   # Momento statico 

# I seguenti sono valori fittizi. Sono scelti di proposito grandi così che i modi nel piano e i modi assiali siano alti
EI_corda = 1000 * EI        # Flessione dell'ala nel piano della corda
EA = 1e10                   # Trazione dell'ala

n_el = 40

cartella = pathlib.Path("./FEM_goland")     # Questo comando crea la cartella FEM_goland nella stessa cartella dove è anche presente il codice

# -----------------------------------------------------------------
# MATRICI ELEMENTARI
# -----------------------------------------------------------------
def elementari(l):
    Kb = np.array ([[12, 6*l, -12, 6*l],
                    [6*l, 4*l**2, -6*l, 2*l**2],
                    [-12, -6*l, 12, -6*l],
                    [6*l, 2*l**2, -6*l, 4*l**2]]) / l**3
    Kl = np.array([[1.0, -1.0], [-1.0, 1.0]]) / l                      # torsione e trazione (lineari)
    Shh = l / 420.0 * np.array([[156, 22 * l, 54, -13 * l],
                                [22 * l, 4 * l**2, 13 * l, -3 * l**2],
                                [54, 13 * l, 156, -22 * l],
                                [-13 * l, -3 * l**2, -22 * l, 4 * l**2]])
    Sht = l * np.array([[7 / 20, 3 / 20],
                        [l / 20, l / 30],
                        [3 / 20, 7 / 20],
                        [-l / 30, -l / 20]])
    Sll = l / 6.0 * np.array([[2.0, 1.0], [1.0, 2.0]])
    return Kb, Kl, Shh, Sht, Sll

def assembla_6gdl():
    """
    Ogni nodo occupa chiaramente 6 righe consecutive della matrice globale (da 6i a 6i + 5).

    Per ogni elemento si ha una matrice 12x12.
    Per tutta l'ala si ha una matrice 246x246 (41 nodi x 6). Che viene ridotta dopo aver tolto il vincolo.

    In ordine abbiamo: Ux, Uy, Uz, Rx, Ry, Rz

    Ogni gdl appartiene a un solo comportamento:
        Flessione di tutta l'ala:           Uz, Rx di entrambi i nodi
        Flessione nel piano della corda:    Ux, Rz di entrambi i nodi
        Torsione:                           Ry di entrambi i nodi
        Trazione lungo l'apertura:          Uy di entrambi i nodi

    Quando si assembla la matrice globale (andando a sommare le matrici dei singoli elementi) si ha che
    nella rigidezza i 4 comportamenti sono disaccoppiati.
    Nella massa invece l'accoppiamento è presente e dovuto al fatto che il CG non sta su l' EA.
    è dovuto ad S_theta. 
    """

    l = ell / n_el                              # Identifico la lunghezza di ogni elemento
    Kb, Kl, Shh, Sht, Sll = elementari(l)       # Costruisco le 5 matrici elementari per ogni elemento
    n_nodi = n_el + 1                           # Numero di nodi della struttura
    K = np.zeros((6 * n_nodi, 6 * n_nodi))      # Creazione di K (soli 0)
    M = np.zeros_like(K)                        # Creazione di M (soli 0)
    UX, UY, UZ, RX, RY, RZ = range(6)
 
    for e in range(n_el):
        a = 6 * e                               # Prima riga del nodo di sinistra dentro la matrice globale
        bb =   6 * (e + 1)                      # Prima riga del nodo di dx dentro la matrice globale

        fz = [a + UZ, a + RX, bb + UZ, bb + RX]     # Flessione di tutta l'ala: Uz, Rx di entrambi i nodi
        fx = [a + UX, a + RZ, bb + UX, bb + RZ]     # Flessione nel piano della corda: Ux, Rz di entrambi i nodi
        sx = np.array([1, -1, 1, -1])
        tor = [a + RY, bb + RY]                     # Torsione: Ry di entrambi i nodi
        ax = [a + UY, bb + UY]                      # Trazione lungo l'apertura: Uy di entrambi i nodi

        # Il comando += serve per gli elementi in cui due elementi si sommano
        K[np.ix_(fz, fz)] += EI * Kb                # Questa riga prende la matrice EI * Kb e somma l'elemento [i,j] di questa nella posizione K[fz[i], fz[j]]. fz = [2,3,8,9] quindi Kb[0,0] va in K[2,2], Kb[0,1] va in K[2,3]
        K[np.ix_(fx, fx)] += EI_corda * Kb * np.outer(sx, sx)
        K[np.ix_(tor, tor)] += GJ * Kl
        K[np.ix_(ax, ax)] += EA * Kl

        M[np.ix_(fz, fz)] += m * Shh
        M[np.ix_(fx, fx)] += m * Shh * np.outer(sx, sx)
        M[np.ix_(tor, tor)] += I_theta * Sll
        M[np.ix_(ax, ax)] += m * Sll

        M[np.ix_(fz, tor)] += -S_theta * Sht
        M[np.ix_(tor, fz)] += -S_theta * Sht.T

    return K[6:, 6:], M[6:, 6:]  # Vengono restituite le matrici M e K globali andando a togliere le prime 6 componenti (quelli del nodo incastrato)


if __name__ == "__main__":
    Ka, Ma = assembla_6gdl()                # Vengono costruite la matrice di rigidezza e massa globale
    w2, Phi = scipy.linalg.eigh(Ka, Ma)     # Vengono estratti pulsazione al quadrato (w^2) ed autovettori della struttura
    print(f"Ka, Ma: {Ka.shape}")
    print("Le prime 6 pulsazioni (w) sono [rad/s]:", np.round(np.sqrt(w2[:6]), 2))
    print("I valori ottenuti nell'altro codice sono invece: 48.16, 95.84, 244.11, 347.87, ...")
    
    cartella.mkdir(exist_ok=True)           # Se la cartella non c'è già viene creata e in questa vengono salvati i file npy delle matrici
    np.save(cartella / "Ka.npy", Ka)
    np.save(cartella / "Ma.npy", Ma)
    np.save(cartella / "eigenvals.npy", w2)
    np.save(cartella / "eigenvecs.npy", Phi)

    y = np.linspace(0.0, ell, n_el + 1)     # Questa riga calcolata le coordinate dei nodi lungo l'apertura dell'ala
    
    with open(cartella / "structuralGrid", "w") as f:                           # Viene creato (ed aperto) il file structuralGrid
        f.write('# TITLE = "Goland wing, elastic axis"\n')
        f.write('# VARIABLES = "x" "y" "z" "FE Id" "component"\n')

        # Il seguente ciclo for scrive 1 riga per nodo. enumerate restituisce l'indice del nodo e la coordinata.
        # Si ottengono 5 colonne: coordinata x del nodo (0), coordinata y, coordinata z (0), a quali righe di Ka ed Ma corrisponde il nodo (nodo 0 -> FE Id = -1), a quale componente della strtuttura appartiene il nodo (c1)
        for i, yi in enumerate(y):
            f.write(f"{0.0:.15e} {yi:.15e} {0.0:.15e} {i - 1} c1\n")
    print(f"Scritti Ka, Ma, eigenvals, eigenvecs, structuralGrid in {cartella}/")
