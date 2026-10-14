"""
goland_fem.py - Modello FE a trave della Goland wing, scritto in JAX.

Cosa produce
------------
* Geometria: nodi sull'asse elastico, bordo d'attacco e bordo d'uscita.
* Matrici globali K e M (6 gdl per nodo) e matrici vincolate Ka, Ma
  (radice incastrata), nello stesso formato degli esempi di FENIAX.
* Analisi modale differenziabile (jax.grad / jax.jacrev funzionano
  rispetto a tutte le proprietà sezionali e geometriche).
* Export per FENIAX: Ka.npy, Ma.npy, eigenvals.npy (omega^2),
  eigenvecs.npy [6Nn x Nm, normalizzati in massa], structuralGrid.

Modello
-------
Trave di Eulero-Bernoulli 3D a 2 nodi (12 gdl).
Funzioni di Hermite cubiche.
La matrice di massa è consistente e include l'offset baricentro-asse elastico, 
che accoppia flessione e torsione. 
Matrici integrate con Gauss a 4 punti.

Sistema di riferimento (come un modello Nastran di velivolo):
    x  lungo la corda, verso il bordo d'uscita
    y  lungo l'apertura, dalla radice all'estremità
    z  verso l'alto
Ordine dei gdl per nodo: [ux, uy, uz, rx, ry, rz]
"""

import argparse
import pathlib

import numpy as np
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax.scipy.linalg import solve_triangular

# ---------------------------------------------------------------------------
# 1. Dati della Goland Wing
# ---------------------------------------------------------------------------
GOLAND = dict(
    span=6.096,          # m   (20 ft)
    chord=1.8288,        # m   (6 ft)
    x_ea=0.33,           # posizione asse elastico / corda (dal bordo d'attacco)
    x_cg=0.43,           # posizione baricentro sezionale / corda
    m=35.71,             # kg/m
    I_alpha=8.64,        # kg m (inerzia torsionale per unità di lunghezza, attorno all'asse elastico)
    Ixx_ratio=0.1,       # inerzia rotazionale attorno all'asse della corda = 0.1 I_alpha (come SHARPy)
    Izz_ratio=0.9,       # inerzia rotazionale attorno all'asse verticale   = 0.9 I_alpha (come SHARPy)
    EI_flap=9.77221e6,   # N m^2  flessione fuori dal piano
    GJ=0.987581e6,       # N m^2  torsione
    EI_chord=9.77221e8,  # N m^2  flessione nel piano (100*EI, non definita dal benchmark)
    EA=1.0e9,            # N      assiale (non definita dal benchmark)
)

SECTION_KEYS = ("EA", "GJ", "EI_flap", "EI_chord", "m", "d_cg", "Ixx", "Iyy", "Izz")
STRAIN_NAMES = ("assiale", "torsione", "flessione", "flessione nel piano")
STRAIN_CODES = ("A", "T", "B", "C")

_gp, _gw = np.polynomial.legendre.leggauss(4)   # Definisco 4 nodi di Gauss. Questo fa sì che l'integrazione numerica sia esatta fino a polinomi di ordine 7
GAUSS_XI = jnp.asarray(0.5 * (_gp + 1.0))
GAUSS_W = jnp.asarray(0.5 * _gw)


# ----------------------------------------------------------------------------------------
# 2. Costruzione della geometria del modello e assegnazione delle proprietà a ogni sezione
# ----------------------------------------------------------------------------------------
def build_geometry(num_elements: int, span, chord, x_ea):

    y = jnp.linspace(0.0, span, num_elements + 1)                # Creo n +1 punti lungo il segmento che va da 0 a la lunghezza dello span
    zeros = jnp.zeros_like(y)                                    # Definisco una matrice di soli 0 e di dimensione n+1
    x_ref = x_ea * chord
    X = jnp.stack([zeros + x_ref, y, zeros], axis=1)             # Questa riga impone che tutti i nodi del modello stanno sull' EA
    X_le = jnp.stack([zeros, y, zeros], axis=1)                  # Bordo d'attacco
    X_te = jnp.stack([zeros + chord, y, zeros], axis=1)          # Bordo d'uscita
    conn = np.stack([np.arange(num_elements), np.arange(1, num_elements + 1)], axis=1)  # Questa riga serve per associare gli elementi lungo lo span con i nodi
    return dict(X=X, X_le=X_le, X_te=X_te, conn=conn)


def section_properties(num_elements: int, p: dict) -> dict:
    """Questa funzione trasforma i parametri globali in proprietà per elemento."""
    def per_elem(v):
        return jnp.broadcast_to(jnp.asarray(v, dtype=jnp.float64), (num_elements,))     # Questa riga fa sì che gli elementi possano avere valori diversi delle proprietà

    I_alpha = per_elem(p["I_alpha"])
    props = dict(
        EA=per_elem(p["EA"]),
        GJ=per_elem(p["GJ"]),
        EI_flap=per_elem(p["EI_flap"]),
        EI_chord=per_elem(p["EI_chord"]),
        m=per_elem(p["m"]),
        # offset baricentro - asse elastico lungo la corda (+ verso il bordo d'uscita)
        d_cg=per_elem((jnp.asarray(p["x_cg"]) - jnp.asarray(p["x_ea"])) * jnp.asarray(p["chord"])),
        Ixx=per_elem(p["Ixx_ratio"]) * I_alpha,
        Iyy=I_alpha,
        Izz=per_elem(p["Izz_ratio"]) * I_alpha,
    )
    return props


# ---------------------------------------------------------------------------
# 3. Elemento trave
# ---------------------------------------------------------------------------
def _shape_matrices(xi, l):
    """N (6x12): spostamenti/rotazioni sezionali; B (4x12): deformazioni generalizzate.

    Questa funzione definisce le 4 deformazioni: [eps assiale, curvatura torsionale, curvatura flap, curvatura nel piano].
    Convenzioni (trave lungo y locale): rx = d(uz)/dy,  rz = -d(ux)/dy.
    """
    H = jnp.array([1 - 3 * xi**2 + 2 * xi**3,
                   l * (xi - 2 * xi**2 + xi**3),
                   3 * xi**2 - 2 * xi**3,
                   l * (-xi**2 + xi**3)])               # Queste sono le 4 funzioni di forma di Hermite (H1,H2,H3,H4).
    dH = jnp.array([-6 * xi + 6 * xi**2,
                    l * (1 - 4 * xi + 3 * xi**2),
                    6 * xi - 6 * xi**2,
                    l * (-2 * xi + 3 * xi**2)]) / l     # Queste sono le 4 derivate prime delle funzioni di forma di Hermite
    d2H = jnp.array([-6 + 12 * xi,
                     l * (-4 + 6 * xi),
                     6 - 12 * xi,
                     l * (-2 + 6 * xi)]) / l**2         # Queste sono le 4 derivate seconde delle funzioni di forma di Hermite
    
    L0, L1 = 1.0 - xi, xi
    z = 0.0 * xi
    N = jnp.array([
        # ux     uy  uz      rx      ry  rz      | ux     uy  uz      rx      ry  rz
        [H[0],   z,  z,      z,      z,  -H[1],    H[2],   z,  z,      z,      z,  -H[3]],   # ux
        [z,      L0, z,      z,      z,  z,        z,      L1, z,      z,      z,  z],       # uy
        [z,      z,  H[0],   H[1],   z,  z,        z,      z,  H[2],   H[3],   z,  z],       # uz
        [z,      z,  dH[0],  dH[1],  z,  z,        z,      z,  dH[2],  dH[3],  z,  z],       # rx
        [z,      z,  z,      z,      L0, z,        z,      z,  z,      z,      L1, z],       # ry
        [-dH[0], z,  z,      z,      z,  dH[1],    -dH[2], z,  z,      z,      z,  dH[3]],   # rz
    ]) # Matrice di interpolazione cinematica
    
    il = 1.0 / l + z

    B = jnp.array([
        [z,       -il, z,       z,       z,   z,        z,       il, z,       z,       z,  z],       # eps
        [z,       z,   z,       z,       -il, z,        z,       z,  z,       z,       il, z],       # k torsione
        [z,       z,   d2H[0],  d2H[1],  z,   z,        z,       z,  d2H[2],  d2H[3],  z,  z],       # k flap
        [-d2H[0], z,   z,       z,       z,   d2H[1],   -d2H[2], z,  z,       z,       z,  d2H[3]],  # k nel piano
    ]) # Questa è la matrice che lega spostamenti a deformazioni (epsilon = B* spostamenti)
    return N, B


def _rotation(x1, x2, chord_dir):
    """ Questa funzione crea un sistema di riferimento locale per indicare l'orientazione del singolo elemento."""
    ey = (x2 - x1) / jnp.linalg.norm(x2 - x1)       # ey è la direzione dell'elemento di trave. Allineato con l' EA
    ex = chord_dir - jnp.dot(chord_dir, ey) * ey    # ex è nella direzione della corda
    ex = ex / jnp.linalg.norm(ex)
    ez = jnp.cross(ex, ey)                          # ez viene definito imponendolo come il prodotto ortogonale di ex ed ey
    return jnp.stack([ex, ey, ez])


def element_matrices(x1, x2, sec, chord_dir=jnp.array([1.0, 0.0, 0.0])):
    """ Questa funzione crea le matrici del singolo elemento nel riferimento globale."""
    l = jnp.linalg.norm(x2 - x1)                                                # Lunghezza di ogni elemento
    D = jnp.array([sec["EA"], sec["GJ"], sec["EI_flap"], sec["EI_chord"]])      # Proprietà assegnate ad ogni elemento (questa è la matrice costitutiva dell'elemento)

    m, d = sec["m"], sec["d_cg"]
    zero = 0.0 * m

    # Massa sezionale 6x6 nel riferimento locale, riferita all'asse elastico:
    # [[m I, -m S(r)], [m S(r), J]],  r = (d, 0, 0)
    Ms = jnp.array([
        [m,    zero, zero,   zero,       zero,       zero],
        [zero, m,    zero,   zero,       zero,       m * d],
        [zero, zero, m,      zero,       -m * d,     zero],
        [zero, zero, zero,   sec["Ixx"], zero,       zero],
        [zero, zero, -m * d, zero,       sec["Iyy"], zero],
        [zero, m * d, zero,  zero,       zero,       sec["Izz"]],
    ])                                                      # Nota che i termini md introducono un accoppiamento tra traslazioni e rotazioni

    def at_gauss(xi, w):
        N, B = _shape_matrices(xi, l)
        kp = w * l * jnp.einsum("ki,k,kj->kij", B, D, B)   # Questa riga è Ke = int (B^T D B). Con questa riga creo dunque l'elemento di rigidezza locale
        me = w * l * N.T @ Ms @ N                          # Consistent mass matrix (non una massa concentrata sui nodi). Con questa riga creo l'elemento di massa locale
        return kp, me

    kp, me = jax.vmap(at_gauss)(GAUSS_XI, GAUSS_W)
    Ke_parts, Me = kp.sum(0), me.sum(0)

    R = _rotation(x1, x2, chord_dir)
    T = jnp.kron(jnp.eye(4), R)                            # 12x12
    Ke_parts = jnp.einsum("ai,kab,bj->kij", T, Ke_parts, T)
    Me = T.T @ Me @ T
    return Ke_parts, Me


# ---------------------------------------------------------------------------
# 4. Assemblaggio
# ---------------------------------------------------------------------------
def assemble(X, conn, props, chord_dir=jnp.array([1.0, 0.0, 0.0])):
    """ Questa funzione crea le matrici M e K globali (non vincolate)."""
    conn = np.asarray(conn)
    ndof = 6 * X.shape[0]
    x1, x2 = X[conn[:, 0]], X[conn[:, 1]]
    sec = {k: props[k] for k in SECTION_KEYS}
    Ke_parts, Me = jax.vmap(lambda a, b, s: element_matrices(a, b, s, chord_dir))(x1, x2, sec)

    idx = (6 * conn[:, :, None] + np.arange(6)).reshape(len(conn), 12)
    rows, cols = idx[:, :, None], idx[:, None, :]
    K_parts = jnp.zeros((4, ndof, ndof)).at[:, rows, cols].add(jnp.moveaxis(Ke_parts, 1, 0))
    M = jnp.zeros((ndof, ndof)).at[rows, cols].add(Me)
    return K_parts, M


def point_mass_matrix(mass, offset=(0.0, 0.0, 0.0), inertia=(0.0, 0.0, 0.0)):
    """Massa concentrata 6x6 (tipo CONM2) su un nodo, con offset e inerzie proprie.

    Utile per store, zavorre o masse di taratura (variabili di progetto nello scaling).
    """
    r = jnp.asarray(offset, dtype=jnp.float64)
    S = jnp.array([[0.0, -r[2], r[1]], [r[2], 0.0, -r[0]], [-r[1], r[0], 0.0]])
    J = jnp.diag(jnp.asarray(inertia, dtype=jnp.float64)) + mass * (S.T @ S)
    top = jnp.hstack([mass * jnp.eye(3), -mass * S])
    bot = jnp.hstack([mass * S, J])
    return jnp.vstack([top, bot])


# ---------------------------------------------------------------------------
# 5. Modello completo
# ---------------------------------------------------------------------------
def build_goland(num_elements: int = 20, point_masses=(), **overrides) -> dict:
    """Questa è la funzione che costruisce la Goland wing incastrata alla radice.

    Parametri
    ---------
    num_elements : numero di elementi lungo l'apertura
    point_masses : sequenza di dict(node=i, mass=..., offset=(dx,dy,dz), inertia=(Ixx,Iyy,Izz))
    **overrides  : qualsiasi chiave di GOLAND (scalare o array per elemento)

    Ritorna un dict con geometria, proprietà, K, M, K_parts e le matrici
    vincolate Ka, Ma, Ka_parts (radice rimossa: dimensione 6*num_elements).
    """
    unknown = set(overrides) - set(GOLAND)
    if unknown:
        raise KeyError(f"Parametri sconosciuti: {sorted(unknown)}")
    p = {**GOLAND, **overrides}

    geom = build_geometry(num_elements, p["span"], p["chord"], p["x_ea"])       # Innanzitutto costruisco la geometria
    props = section_properties(num_elements, p)                                 # Dopodichè definisco le proprietà di ogni elemento
    K_parts, M = assemble(geom["X"], geom["conn"], props)                       # Creo le matrici M e K elementari

    for pm in point_masses:                                                     # Aggiungo eventuali masse concentrate
        i = 6 * pm["node"]
        Mp = point_mass_matrix(pm["mass"], pm.get("offset", (0.0, 0.0, 0.0)),
                               pm.get("inertia", (0.0, 0.0, 0.0)))
        M = M.at[i:i + 6, i:i + 6].add(Mp)

    K = K_parts.sum(0)                                                         # Costruisco la matrice K globale
    free = slice(6, None)                                                      # Impongo il vincolo della struttura
    return dict(
        params=p, props=props, **geom,
        K=K, M=M, K_parts=K_parts,
        Ka=K[free, free], Ma=M[free, free], Ka_parts=K_parts[:, free, free],
    ) # Una volta specificato il tipo di vincolo e su quale nodo il codice riduce le matrici M e K ottenendo Ma e Ka (non singolari)


# ---------------------------------------------------------------------------
# 6. Analisi modale differenziabile
# ---------------------------------------------------------------------------
def modal_analysis(Ka, Ma, num_modes: int | None = None):
    """Problema agli autovalori generalizzato K phi = omega^2 M phi.

    Riduzione a problema standard con Cholesky: differenziabile con JAX
    (autovalori distinti). Modi normalizzati in massa (phi^T M phi = I)."""
    n = Ka.shape[0]
    Lc = jnp.linalg.cholesky(Ma)                            # Con Cholesky se una matrice è definita positiva si puo riscrivere come A=L*L^T
    Linv = solve_triangular(Lc, jnp.eye(n), lower=True)
    A = Linv @ Ka @ Linv.T
    A = 0.5 * (A + A.T)                                     # Rende la matrice perfettamente simmetrica. Serve perchè ne ha bisogno eigh per funzionare
    w2, V = jnp.linalg.eigh(A)                              # Calcolo di autovalori ed autovettori
    phi = Linv.T @ V
    imax = jnp.argmax(jnp.abs(phi), axis=0)
    phi = phi * jnp.sign(phi[imax, jnp.arange(n)])
    if num_modes is not None:
        w2, phi = w2[:num_modes], phi[:, :num_modes]
    return w2, phi


def strain_energy_fractions(phi, Ka_parts):
    """Frazione di energia di deformazione per [assiale, torsione, flap, nel piano]."""
    E = jnp.einsum("im,kij,jm->mk", phi, Ka_parts, phi)
    return E / E.sum(1, keepdims=True)


def mode_labels(phi, Ka_parts):
    """Etichette tipo 'B1', 'T1', 'B2' in base all'energia di deformazione dominante."""
    frac = np.asarray(strain_energy_fractions(phi, Ka_parts))
    counts = {c: 0 for c in STRAIN_CODES}
    labels = []
    for f in frac:
        c = STRAIN_CODES[int(np.argmax(f))]
        counts[c] += 1
        labels.append(f"{c}{counts[c]}")
    return labels, frac


# ---------------------------------------------------------------------------
# Export per FENIAX
# ---------------------------------------------------------------------------
"""Salva Ka, Ma, autovalori (omega^2), autovettori e structuralGrid.

    structuralGrid: 'x y z FE_id componente', separato da singoli spazi
    (FENIAX lo legge con sep=" "); il nodo incastrato ha FE_id = -1.
    """
 
def save_feniax(model: dict, folder="FEM", component: str = "Wing"):

    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    Ka, Ma = np.asarray(model["Ka"]), np.asarray(model["Ma"])
    w2, phi = modal_analysis(model["Ka"], model["Ma"])
    np.save(folder / "Ka.npy", Ka)
    np.save(folder / "Ma.npy", Ma)
    np.save(folder / "eigenvals.npy", np.asarray(w2))
    np.save(folder / "eigenvecs.npy", np.asarray(phi))

    X = np.asarray(model["X"])
    lines = ['# TITLE = "Goland wing - beam model"',
             '# VARIABLES = "x" "y" "z" "FE Id" "component"']
    for i, (x, y, z) in enumerate(X):
        lines.append(f"{x:.15e} {y:.15e} {z:.15e} {i - 1} {component}")
    (folder / "structuralGrid").write_text("\n".join(lines) + "\n")

    np.savez(folder / "geometry.npz", X=X, X_le=np.asarray(model["X_le"]),
             X_te=np.asarray(model["X_te"]), conn=np.asarray(model["conn"]),
             chord=float(model["params"]["chord"]))
    return folder


# ---------------------------------------------------------------------------
# Per lanciare direttamente dal command window
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Goland wing: modello FE a trave")
    ap.add_argument("--ne", type=int, default=20, help="numero di elementi (default 20)")
    ap.add_argument("--modes", type=int, default=8, help="modi da stampare (default 8)")
    ap.add_argument("--out", default="FEM", help="cartella di output per FENIAX")
    args = ap.parse_args()

    model = build_goland(num_elements=args.ne)
    w2, phi = modal_analysis(model["Ka"], model["Ma"], num_modes=args.modes)
    labels, frac = mode_labels(phi, model["Ka_parts"])

    M_tot = float(np.asarray(model["M"])[1::6, 1::6].sum())  # massa traslazionale lungo y
    print(f"Goland wing: {args.ne} elementi, {model['Ka'].shape[0]} gdl liberi, "
          f"massa totale {M_tot:.1f} kg")
    print(f"{'modo':>4} {'tipo':>5} {'omega [rad/s]':>14} {'f [Hz]':>9}   "
          f"energia: flessione / torsione / nel piano")
    for i, (w, lab, f) in enumerate(zip(np.sqrt(np.asarray(w2)), labels, frac)):
        print(f"{i + 1:>4} {lab:>5} {w:>14.2f} {w / 2 / np.pi:>9.3f}   "
              f"{f[2]:.3f} / {f[1]:.3f} / {f[3]:.3f}")

    out = save_feniax(model, args.out)
    print(f"\nFile per FENIAX salvati in {out.resolve()}")
    print("  inp.fem.folder = '%s'; inp.fem.connectivity = {'Wing': None}; "
          "inp.fem.eig_type = 'inputs'" % args.out)


if __name__ == "__main__":
    main()
