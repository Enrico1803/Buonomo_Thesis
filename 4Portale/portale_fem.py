"""
Struttura
---------
Tre travi con lo stesso numero di elementi (3 n_el + 1 nodi) e la stessa sezione rettangolare:
    x  orizzontale, lungo la traversa
    y  fuori dal piano del portale
    z  verticale, verso l'alto

Ordine dei gdl per nodo: [ux, uy, uz, rx, ry, rz]

------------------------------------------
Modulo di Young:
Il modulo di Young e' definito nei NODI tramite fattori di scala adimensionali: E_i = E0 * scala_E[i]
Dentro ogni elemento E viene interpolato linearmente tra i due nodi e viene valutato nei punti di Gauss:
    E(xi) = E0 * [(1 - xi) * scala_E[nodo 1] + xi * scala_E[nodo 2]]
Il campo di E e' quindi continuo su tutto il portale.

Il coefficiente di Poisson nu è costante, quindi G = E / (2 (1 + nu)) segue E.

Scalano EA, GJ, EI nel piano e EI fuori dal piano. La massa non dipende da E.

------------------------------------------
Modello:
Trave di Eulero-Bernoulli 3D a 2 nodi (12 gdl), funzioni di forma di Hermite cubiche.
Matrice di massa consistente.
Matrici integrate con Gauss a 4 punti
(esatto fino a polinomi di ordine 7: rigidezza con E lineare = ordine 3, massa = ordine 6).
"""

import numpy as np
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

# ---------------------------------------------------------------------------
# 1. Dati del portale (sezione rettangolare piena)
# ---------------------------------------------------------------------------
PORTALE = dict(
    H=3.0,          # m        altezza dei montanti
    L=4.0,          # m        lunghezza traversa
    b=0.10,         # m        lato della sezione fuori dal piano del portale
    h=0.20,         # m        lato della sezione nel piano del portale
    E=210.0e9,      # Pa       modulo di Young nominale
    nu=0.3,         # -        coefficiente di Poisson (costante)
    rho=7850.0,     # kg/m^3   densita'
)

SECTION_KEYS = ("EA", "GJ", "EI_piano", "EI_fuori", "m", "J_polare", "J_piano", "J_fuori")
STRAIN_NAMES = ("assiale", "torsione", "flessione nel piano", "flessione fuori piano")
STRAIN_CODES = ("A", "T", "P", "F")
TRAVI = ("montante sx", "traversa", "montante dx")

_gp, _gw = np.polynomial.legendre.leggauss(4) 
# Quella mostrata è una funzione di numpy che calcola da sola la posizione dei nodi di Gauss e il peso associato ad ogni nodo  
# 4 punti di Gauss (in output 2 arrays: gp mi dice dove sono i ponti, gw il peso in ogni punto di gauss)
GAUSS_XI = jnp.asarray(0.5 * (_gp + 1.0))       # riportati su [0, 1] anzichè [-1,+1]. Ha senso perchè xi è definita allo stesso modo dopo
GAUSS_W = jnp.asarray(0.5 * _gw)

# Direzione di riferimento per orientare la sezione: asse y locale = y globale (fuori dal piano)
DIREZIONE_FUORI_PIANO = jnp.array([0.0, 1.0, 0.0])


# ---------------------------------------------------------------------------
# 2. Geometria
# ---------------------------------------------------------------------------
def build_geometry(num_elements: int, H, L):
    """
    Funzione per costruire la geometria della struttura.
    
    Input: Numero di elementi, altezza e lunghezza delle travi
    Output: Nodi della struttura e connettività che mi dice ogni elemento a quali nodi è collegato
    """
    s = jnp.linspace(0.0, 1.0, num_elements + 1)                                    # Divido la lunghezza unitaria in funzione del numero di elementi identificando quelli che saranno i nodi
    zeros = jnp.zeros_like(s)                                                       # Creo un vettore di soli 0 con dimensione pari al numero dei nodi
    sx = jnp.stack([zeros, zeros, H * s], axis=1)                                   # Con questa riga definiamo le coordinate dei nodi del montante sx: (a partire dalla base saliamo fino all'angolo)
    tr = jnp.stack([L * s, zeros, zeros + H], axis=1)[1:]                           # Con questa riga definiamo le coordinate dei nodi della traversa (da sx a dx)
    dx = jnp.stack([zeros + L, zeros, H * (1.0 - s)], axis=1)[1:]                   # Con questa riga definiamo le coordinate dei nodi del montante dx: (a partire dall'angolo scendiamo fino alla base)
    X = jnp.concatenate([sx, tr, dx], axis=0)                                       # Vettore con tutti i nodi della struttura

    n_el_tot = 3 * num_elements                                                     # Numero di elementi totali
    conn = np.stack([np.arange(n_el_tot), np.arange(1, n_el_tot + 1)], axis=1)      # Questa riga dice che l'elemento n è quello tra i nodi (n, n+1) (ogni riga indica la connettività di un elemento)
    trave = np.repeat(np.arange(3), num_elements)                                   # 0 = montante sx, 1 = traversa, 2 = montante dx
    nodi_incastrati = np.array([0, n_el_tot])                                       # Con questa riga dico che primo ed ultimo nodo sono bloccati
    return dict(X=X, conn=conn, trave=trave, nodi_incastrati=nodi_incastrati)


# ---------------------------------------------------------------------------
# 3. Proprieta' della sezione (valori nominali, con E = E0)
# ---------------------------------------------------------------------------
def section_properties(p: dict) -> dict:
    """
    Questa funzione crea le proprieta' sezionali nominali della sezione rettangolare b x h (h nel piano del portale).
    
    Input: parametri
    Output: Proprietà sezionali della sezione
    """
    b, h = jnp.asarray(p["b"]), jnp.asarray(p["h"])
    E = jnp.asarray(p["E"])                 # Modulo di young
    G = E / (2.0 * (1.0 + p["nu"]))         # Modulo di taglio G

    A = b * h                                                                   # Sezione rettangolare della trave
    I_piano = b * h**3 / 12.0                                                   # flessione nel piano del portale
    I_fuori = h * b**3 / 12.0                                                   # flessione fuori dal piano
    a, c = jnp.maximum(b, h), jnp.minimum(b, h)                                 # Servono solo per il calcolo del momento d'inerzia
    J_t = a * c**3 * (1.0 / 3.0 - 0.21 * (c / a) * (1.0 - c**4 / (12.0 * a**4)))   # costante torsionale del rettangolo

    return dict(
        EA=E * A, GJ=G * J_t, EI_piano=E * I_piano, EI_fuori=E * I_fuori,
        m=p["rho"] * A,                          # massa per unita' di lunghezza
        J_polare=p["rho"] * (I_piano + I_fuori), # inerzia rotazionale attorno all'asse della trave
        J_piano=p["rho"] * I_piano,              # inerzia rotazionale della rotazione nel piano
        J_fuori=p["rho"] * I_fuori,              # inerzia rotazionale della rotazione fuori dal piano
    )


def scala_E_nei_punti(scala_E, conn, xi):
    """"
    Questa funzione prende scala_E (che è definito nei nodi del modello) e interpola il valore all'interno dell'elemento 
    così da costruire un campo continuo ma lineare ed interno all'elemento.
        
    Input: Connettività, coordinata adimensionale interna ad ogni elemento xi, scala_E ( vettore di dimensione pari al numero dei nodi (3*n_el + 1) che mi permette di attribuire E ad ogni nodo. Scala_E [0,1] )
    Output: Interpolazione lineare interna ad ogni elemento
    """
    conn = np.asarray(conn)                                 # Connettività
    xi = jnp.asarray(xi)                                    # Xi è la variabile adimensionale interna all'elemento (va da 0 ad 1)
    s1 = scala_E[conn[:, 0]][:, None]                       # Valore di s1 (un estremo)
    s2 = scala_E[conn[:, 1]][:, None]                       # Valore di s2 (altro estremo)
    return (1.0 - xi)[None, :] * s1 + xi[None, :] * s2      #(1-/xi)*s1 + /xi*s2
    # Per ogni elemento si ottengono i 4 valori di E che verranno utilizzati nell'integrazione.


# ---------------------------------------------------------------------------
# 4. Creazione dell' elemento di trave
# ---------------------------------------------------------------------------
def _shape_matrices(xi, l):
    """
    N (6x12): spostamenti/rotazioni sezionali; B (4x12): deformazioni generalizzate.

    Riferimento locale: x' lungo la trave, y' fuori dal piano del portale, z' nel piano.
    Gdl locali per nodo: [u, v, w, tx, ty, tz] (u assiale, v lungo y', w lungo z').
    Convenzioni: tz = dv/dx',  ty = -dw/dx'.
    Deformazioni: [eps assiale, curvatura torsionale, curvatura nel piano (w), curvatura fuori piano (v)].

    Input: lunghezza di ogni elemento e coordinata interna di ogni elemento
    Output: Matrice di interpolazione cinematica N, matrice che lega spostamenti e deformazioni della struttura B
    """

    # Per la flessione funzioni cubiche di Hermite
    H = jnp.array([1 - 3 * xi**2 + 2 * xi**3,
                   l * (xi - 2 * xi**2 + xi**3),
                   3 * xi**2 - 2 * xi**3,
                   l * (-xi**2 + xi**3)])               # funzioni di forma di Hermite (H1, H2, H3, H4)
    dH = jnp.array([-6 * xi + 6 * xi**2,
                    l * (1 - 4 * xi + 3 * xi**2),
                    6 * xi - 6 * xi**2,
                    l * (-2 * xi + 3 * xi**2)]) / l     # derivate prime rispetto a x'
    d2H = jnp.array([-6 + 12 * xi,
                     l * (-4 + 6 * xi),
                     6 - 12 * xi,
                     l * (-2 + 6 * xi)]) / l**2         # derivate seconde rispetto a x'

    L0, L1 = 1.0 - xi, xi
    z = 0.0 * xi
    N = jnp.array([
        # u   v       w       tx  ty      tz     | u   v       w       tx  ty      tz
        [L0, z,      z,      z,  z,      z,       L1, z,      z,      z,  z,      z],       # u
        [z,  H[0],   z,      z,  z,      H[1],    z,  H[2],   z,      z,  z,      H[3]],    # v
        [z,  z,      H[0],   z,  -H[1],  z,       z,  z,      H[2],   z,  -H[3],  z],       # w
        [z,  z,      z,      L0, z,      z,       z,  z,      z,      L1, z,      z],       # tx
        [z,  z,      -dH[0], z,  dH[1],  z,       z,  z,      -dH[2], z,  dH[3],  z],       # ty = -dw/dx'
        [z,  dH[0],  z,      z,  z,      dH[1],   z,  dH[2],  z,      z,  z,      dH[3]],   # tz =  dv/dx'
    ])  # matrice di interpolazione cinematica N: q(xi)= N(xi) * q_e

    il = 1.0 / l + z
    B = jnp.array([
        [-il, z,       z,       z,   z,       z,       il, z,       z,       z,  z,       z],        # eps assiale
        [z,   z,       z,       -il, z,       z,       z,  z,       z,       il, z,       z],        # k torsione
        [z,   z,       -d2H[0], z,   d2H[1],  z,       z,  z,       -d2H[2], z,  d2H[3],  z],        # k nel piano (EI_piano)
        [z,   d2H[0],  z,       z,   z,       d2H[1],  z,  d2H[2],  z,       z,  z,       d2H[3]],   # k fuori piano (EI_fuori)
    ])  # B è la matrice che lega gli spostamenti alle deformazioni della struttura: \epsilon = B * q_e
    return N, B


def _rotation(x1, x2, ref=DIREZIONE_FUORI_PIANO):
    """Matrice 3x3 le cui righe sono gli assi locali (x', y', z') espressi nel riferimento globale."""
    ex = (x2 - x1) / jnp.linalg.norm(x2 - x1)     # asse della trave
    ey = ref - jnp.dot(ref, ex) * ex              # fuori dal piano del portale
    ey = ey / jnp.linalg.norm(ey)
    ez = jnp.cross(ex, ey)                        # nel piano del portale
    return jnp.stack([ex, ey, ez])


def element_matrices(x1, x2, s_gauss, sec):
    """
    Questa funzione crea le matrici del singolo elemento nel riferimento globale.

    Input: coordinate dei nodi dell'elemento di trave (x1 e x2), s_ gauss (fattore di scala di E nei punti di Gauss dell'elemento), sec (proprietà sezionali)
    Output: Ke_parts (4x12x12, un contributo per tipo di deformazione), Me (12x12)
    """
    l = jnp.linalg.norm(x2 - x1)                                                # Lunghezza di ogni elemento
    D0 = jnp.array([sec["EA"], sec["GJ"], sec["EI_piano"], sec["EI_fuori"]])    # Vettore di 4 elementi che contiene la diagonale della matrice costitutiva
    Ms = jnp.diag(jnp.array([sec["m"], sec["m"], sec["m"],
                             sec["J_polare"], sec["J_piano"], sec["J_fuori"]]))  # massa sezionale (sezione doppiamente simmetrica)

    def at_gauss(xi, w, s):
        N, B = _shape_matrices(xi, l)
        kp = w * l * s * jnp.einsum("ki,k,kj->kij", B, D0, B)   # K del singolo elemento calcolata ai punti di gauss (nota che compare s)
        me = w * l * N.T @ Ms @ N                               # M del singolo elemento calcolata ai punti di gauss (NON compare s)
        return kp, me

    kp, me = jax.vmap(at_gauss)(GAUSS_XI, GAUSS_W, s_gauss)

    Ke_parts, Me = kp.sum(0), me.sum(0)

    R = _rotation(x1, x2)
    T = jnp.kron(jnp.eye(4), R)                                  # 12x12

    Ke_parts = jnp.einsum("ai,kab,bj->kij", T, Ke_parts, T)
    Me = T.T @ Me @ T
    return Ke_parts, Me


# ---------------------------------------------------------------------------
# 5. Assemblaggio
# ---------------------------------------------------------------------------
def assemble(X, conn, s_gauss, sec):
    """
    Output: Matrici K ed M globali della struttura (senza vincoli). K è divisa in base al tipo di deformazione
    """
    conn = np.asarray(conn)
    ndof = 6 * X.shape[0]
    x1, x2 = X[conn[:, 0]], X[conn[:, 1]]
    Ke_parts, Me = jax.vmap(lambda a, b, s: element_matrices(a, b, s, sec))(x1, x2, s_gauss)

    idx = (6 * conn[:, :, None] + np.arange(6)).reshape(len(conn), 12)
    rows, cols = idx[:, :, None], idx[:, None, :]
    K_parts = jnp.zeros((4, ndof, ndof)).at[:, rows, cols].add(jnp.moveaxis(Ke_parts, 1, 0))
    M = jnp.zeros((ndof, ndof)).at[rows, cols].add(Me)
    return K_parts, M   


# ---------------------------------------------------------------------------
# 6. Modello completo
# ---------------------------------------------------------------------------
def build_portale(num_elements: int, scala_E=None, **overrides) -> dict:
    """Costruisce il portale.

    Parametri:
    num_elements : numero di elementi di ciascuna delle 3 travi
    scala_E      : (3 num_elements + 1,) fattori di scala adimensionali di E nei nodi strutturali,
                   E_i = E0 * scala_E[i]. None = struttura integra (tutti 1).
    **overrides  : qualsiasi chiave di PORTALE

    Ritorna un dict con geometria, proprieta', K, M, K_parts e le matrici vincolate
    Ka, Ma, Ka_parts (gdl delle due basi rimossi: dimensione 6 * (3 num_elements - 1)).
    """
    unknown = set(overrides) - set(PORTALE)
    if unknown:
        raise KeyError(f"Parametri sconosciuti: {sorted(unknown)}")
    p = {**PORTALE, **overrides}

    n_nodi = 3 * num_elements + 1
    if scala_E is None:
        scala_E = jnp.ones(n_nodi)
    scala_E = jnp.asarray(scala_E, dtype=jnp.float64)
    if scala_E.shape != (n_nodi,):
        raise ValueError(f"scala_E deve avere dimensione ({n_nodi},), ricevuto {scala_E.shape}")

    geom = build_geometry(num_elements, p["H"], p["L"])                 # geometria
    sec = section_properties(p)                                         # proprieta' nominali della sezione
    s_gauss = scala_E_nei_punti(scala_E, geom["conn"], GAUSS_XI)        # E interpolato nei punti di Gauss
    K_parts, M = assemble(geom["X"], geom["conn"], s_gauss, sec)        # matrici globali
    K = K_parts.sum(0)

    # Vincoli: incastro alle due basi (tutti i 6 gdl dei nodi 0 e 3 n_el)
    dof_vincolati = (6 * geom["nodi_incastrati"][:, None] + np.arange(6)).ravel()
    dof_liberi = np.setdiff1d(np.arange(6 * n_nodi), dof_vincolati)
    free = np.ix_(dof_liberi, dof_liberi)

    # Coordinate dei punti di Gauss (utili per graficare il campo di E)
    x1, x2 = geom["X"][geom["conn"][:, 0]], geom["X"][geom["conn"][:, 1]]
    X_gauss = x1[:, None, :] + GAUSS_XI[None, :, None] * (x2 - x1)[:, None, :]   # n_el_tot x 4 x 3

    return dict(
        params=p, sec=sec, **geom,
        scala_E=scala_E, E_nodi=p["E"] * scala_E,
        X_gauss=X_gauss, scala_E_gauss=s_gauss, E_gauss=p["E"] * s_gauss,
        dof_vincolati=dof_vincolati, dof_liberi=dof_liberi,
        K=K, M=M, K_parts=K_parts,
        Ka=K[free], Ma=M[free], Ka_parts=K_parts[(slice(None),) + free],
    )
