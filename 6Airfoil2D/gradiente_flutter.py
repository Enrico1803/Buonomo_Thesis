"""
Studio della sensibilita' della velocita' di flutter e della frequenza ridotta rispetto ai parametri di progetto
del profilo alare a 2 gdl, con i seguenti quattro metodi:

    1) differenze finite in avanti   : n + 1 ricerche (locali) del flutter
    2) differenze finite centrate    : 2n ricerche (locali) del flutter
    3) AD sul residuo                : Delta(V, k, x) = det D(ik, k, V, x)
    4) metodo aggiunto               : c_s = psi^T (dD/ds) q_hat

L'equazione del moto diventa un sistema algebrico: D = p^2 A_2 + p A_1 + A_0 dove D= D(p,k,V,x)

Al flutter Re(p) = 0 e un sistema Dq=0 ha soluzione non banale solo se il determinate di D è nullo.

Quindi al flutter si può definire delta: delta = det D(ik, k, V, x) = 0

AD e aggiunto usano la stessa formula finale:
    dV_F/dx = (a12 b2 - a22 b1) / (a11 a22 - a12 a21),   dk_F/dx = (a21 b1 - a11 b2) / (a11 a22 - a12 a21)

    
Parametri adimensionali:  x = (sigma, mu, a, x_theta, r2, zeta_h, zeta_theta)
x                               Parametri di progetto
V = U / (b w_theta)             Velocità adimensionale
k = wb / U                      Frequenza ridotta
D                               Matrice dinamica 2x2 complessa del sistema (Dq=0)
Delta = det D                   Residuo. =0 solo al flutter
V_f, k_f                        Velocità e frequenza ridotta di flutter
psi                             Vettore aggiunto: psi^ T D = 0
"""

import numpy as np
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from scipy.special import kv
from scipy.optimize import brentq

from flutter_pk_mac import (theodorsen, matrici_strutturali, matrici_aero,
                            pk_una_velocita, studio_flutter, divergenza)
from mac_complex import matrice_mac

jax.config.update("jax_enable_x64", True)                                   # Precisione doppia. Serve per AD con JAX

# -----------------------------------------------------------------------------------------------------

NOMI = ["sigma", "mu", "a", "x_theta", "r2", "zeta_h", "zeta_theta"]        # Viene creata una lista di nome "NOMI". Ogni elemento è una stringa di testo

# SCALA_TIPICA è un dizionario. Ad ogni chiave viene associato un valore.
# Scala usata per il passo delle differenze finite quando il valore nominale della grandezza che va studiata è nullo
SCALA_TIPICA = {"sigma": 0.5, "mu": 10.0, "a": 0.5, "x_theta": 0.1, "r2": 0.25, "zeta_h": 0.05, "zeta_theta": 0.05}

# -----------------------------------------------------------------------------------------------------

# flutter_pk_mac richiede i parametri in un dizionario. AD e jacobiano richiedono vettori numerici.
# Queste 2 funzioni trasformano da vettore a dizionario e viceversa

def x_da_par(par):
    """Dizionario dei parametri -> vettore x (ordine di NOMI)"""
    return np.array([par[n] for n in NOMI], dtype=float)


def par_da_x(x, par_base):
    """Vettore x -> dizionario dei parametri (le eventuali altre chiavi di par_base restano invariate)"""
    par = dict(par_base)
    par.update({n: float(v) for n, v in zip(NOMI, x)})
    return par


# ---------------------------------------------------------------------------
# 0. Analisi nominale
# Questa sezione effettua lo studio del flutter del caso nominale.
# ---------------------------------------------------------------------------
def flutter_nominale(par, V_vec):
    """
    Studio completo del flutter.

    Input: parametri nominali e vettore delle velocità che vengono scorse per il calcolo del flutter
    Output: Dizionario con V_F, k_F, indice del modo in flutter, k e forme di entrambi i modi al flutter
            (riferimento per il p-k e il MAC delle ricerche locali), forma al flutter q_hat, intervallo
            [V_i, V_i+1] del cambio di segno, velocita' di divergenza
    """
    ris = studio_flutter(par, V_vec, verbose=False)         # Viene effettato lo studio del flutter e vengono salvati i risultati nel dizionario ris
    if not ris["flutter"]:
        raise RuntimeError("Nessun flutter nell'intervallo di velocita': il gradiente di V_F non esiste")

    primo = ris["flutter"][0]                               # Il primo elemento viene salvato. Questo è il flutter critico della struttura
    V_F, j = primo["V_F"], primo["modo"]                    # V_F è la velocità di flutter e j è l'indice del modo che va in flutter 

    div = divergenza(par)                                   # Viene calcolata se la divergenza esiste per questa configurazione
    V_D = div["V_D"] if div is not None else np.inf         # V_D è la velocità di divergenza

    if V_D <= V_F:
        raise RuntimeError(f"La divergenza (V_D = {V_D:.4f}) precede il flutter (V_F = {V_F:.4f})")         # Viene studiato se avviene prima divergenza o flutter

    i = np.searchsorted(ris["V"], V_F) - 1                  # Questo comando restituisce la poszione in cui V_F andrebbe inserito nell'array V
   
    Ms, Ks, Cs = matrici_strutturali(par)                   # Vengono calcolate le matrici strutturali della configurazione
    p, phi, k, _, _ = pk_una_velocita(V_F, ris["k"][i], ris["phi"][i], par, Ms, Ks, Cs)   # Viene effettuato di nuovo il PK ma solo alla velocità di flutter. Si salvono i valori degli autovalori, le forme, le frequenze ridotte e V_F

    return {"V_F": V_F, "k_F": k[j], "modo": j,
            "k_rif": k, "phi_rif": phi,             # k e forme di entrambi i modi a V_F
            "q_hat": phi[:, j],                     # forma modale al flutter (2x1 complessa)
            "re_p_altro": p[1 - j].real,            # Re(p) dell'altro modo a V_F (deve essere < 0)
            "intervallo": (ris["V"][i], ris["V"][i + 1]), 
            "V_D": V_D}


# ---------------------------------------------------------------------------
# 1-2. Differenze finite
# ---------------------------------------------------------------------------
def flutter_locale(par, rif, delta=0.02, tol_pk=1e-12, xtol=1e-13, max_allarga=8):
    """
    Questa funzione serve ad identificare la velocità di flutter della configurazione perturbata senza che venga effettuato l'intero studio.

    Viene perturbata la configurazione, definito un intervallo intorno alla velocità di flutter iniziale ([V_F - delta, V_F + delta]) tale che 
    all'interno ci deve esser lo 0 e poi viene cercata la velocità di flutter in questo intervallo usando Brentq.
    Se Re(p_j) non cambia segno agli estremi, delta viene raddoppiato.

    Input: parametri (perturbati), dizionario del caso nominale, delta e tolleranze
    Output: dizionario con V_F, k_F, forma al flutter, MAC con la forma nominale, Re(p) dell'altro modo, V_D
    """
    Ms, Ks, Cs = matrici_strutturali(par)               # Calcolo delle matrici strutturali della configurazione perturbata
    j = rif["modo"]                                     # Si considera sempre lo stesso modo come critico

    def pk(V):
        return pk_una_velocita(V, rif["k_rif"], rif["phi_rif"], par, Ms, Ks, Cs, tol=tol_pk)

    def re_p(V):
        return pk(V)[0][j].real

    for _ in range(max_allarga):                    # In questo ciclo cerchiamo quale è il valore di delta che ci permette di avere a un estremo parte reale negativa e dall'altro parte reale positiva
        V_a, V_b = max(rif["V_F"] - delta, 1e-3), rif["V_F"] + delta
        if re_p(V_a) < 0.0 <= re_p(V_b):            # Richiesta che la parte reale sia di segno opposto da una parte e dall'altra 
            break
        delta *= 2.0                                # Altrimenti il delta viene raddoppiato
    else:
        raise RuntimeError("Re(p) non cambia segno attorno a V_F nominale")

    V_F = brentq(re_p, V_a, V_b, xtol=xtol)         # Brentq identifica all'interno dell'intervallo il valore in cui la parte reale diventa nulla (e quindi la velocità di flutter)
    p, phi, k, _, _ = pk(V_F)                       # Brentq trova solo la velocità. Per trovare k e forma si rifa il PK a quella velocità

    div = divergenza(par)                           # Viene anche calcolata la velocità di divergenza. Serve per verificare quale dei 2 avvenga prima
    mac = matrice_mac(rif["q_hat"][:, None], phi[:, [j]])[0, 0]      # MAC tra forma nominale e perturbata
    return {"V_F": V_F, "k_F": k[j], "q_hat": phi[:, j], "mac": float(mac),
            "re_p_altro": p[1 - j].real, "V_D": div["V_D"] if div is not None else np.inf}


def _controlla(pert, nome, mac_minimo=0.95):
    """
    Questa funzione effettua 3 controlli ad ogni perturbazione della confugurazione:
        1. Verifica che il MAC non scenda sotto 0.95 per esser sicuro che il modo che va in flutter è sempre lo stesso
        2. Se la parte reale dell' autovalore dell'altro modo è positiva allora il progetto ha un'instabilità più bassa che la ricerca "efficiente" non vede
        3. Viene verificata se avviene prima divergenza o flutter. Questo serve per capire quale dei 2 modi è quello effettivamente critico 
    """
    if pert["mac"] < mac_minimo:
        print(f"  attenzione ({nome}): MAC con la forma nominale = {pert['mac']:.4f} -> modo diverso?")
    if pert["re_p_altro"] >= 0.0:
        print(f"  attenzione ({nome}): l'altro modo e' instabile a V_F -> instabilita' critica cambiata")
    if pert["V_D"] <= pert["V_F"]:
        print(f"  attenzione ({nome}): la divergenza precede il flutter")


def passi(x0, eps):
    """
    Questa funzione serve per definire il passo usato nelle differenze finite. 
    Dato che i parametri hanno ordini di grandezza diversi usare lo stesso valore del passo per tutti non avrebbe senso.
    
    Si definisce il passo come: h_j = eps |x0_j|.

    Input: parametro che va perturbato, epsilon
    Output: passo h_j = parametro * epsilon
    """
    scala = np.array([abs(v) if v != 0.0 else SCALA_TIPICA[n] for n, v in zip(NOMI, x0)])
    return eps * scala


def gradiente_df_avanti(par, rif, eps=1e-6, controlli=True, **opz):
    """
    Formula: dV_F/dx_j ~ (V_F(x0 + h_j e_j) - V_F(x0)) / h_j

    V_F(x0) è ricalcolato con flutter_locale, cioè con lo stesso procedimento e le stesse tolleranze dei valori perturbati.

    Input: parametri, configurazione di riferimento, epsilon (per ottenere il passo delle diff. finite) e i controlli visti prima che vanno effettuati
    Output: Sensibilità della velocità e frequenza ridotta al variare del parametro in questione: dV_F/dx, dk_F/dx
    """
    x0 = x_da_par(par)                              # Configurazione con parametri nominali
    h = passi(x0, eps)                              # Viene definito il passo delle differenze finite
    nom = flutter_locale(par, rif, **opz)           # Viene ricalcolata la velocità di flutter con la funzione "intelligente" che viene usata per identificare la velocità di flutter della config. deformata

    dV, dk = np.zeros(len(x0)), np.zeros(len(x0))   # Vengono preparati 2 arrays di 7 elementi (tutti 0) da riempire

    for j, nome in enumerate(NOMI):                 # Ciclo (7 volte in totale) sui parametri
        x = x0.copy()                               # Viene creata una copia della configuraz. di riferimento
        x[j] += h[j]                                # Viene perturbata la componente j dei parametri
        piu = flutter_locale(par_da_x(x, par), rif, **opz)      # piu è il dizionario con i risultati della configurazione deformata

        if controlli:
            _controlla(piu, nome)                   # Vengono effettuati i 3 controlli già spiegati

        dV[j] = (piu["V_F"] - nom["V_F"]) / h[j]    # Viene calcolato il gradiente di velocità
        dk[j] = (piu["k_F"] - nom["k_F"]) / h[j]    # Viene calcolato il gradiente della frequenza ridotta
    return dV, dk


def gradiente_df_centrate(par, rif, eps=1e-4, controlli=True, **opz):
    """
    Stessa funzione delle df all'avanti.
    Differenze: epsilon è più grande, vengono chiaramente calcolati 2 punti anzichè solo 1

    Funzione: dV_F/dx_j ~ (V_F(x0 + h_j e_j) - V_F(x0 - h_j e_j)) / (2 h_j)

    Output: Sensibilità della velocità e frequenza ridotta al variare del parametro in questione: dV_F/dx, dk_F/dx
    """
    x0 = x_da_par(par)
    h = passi(x0, eps)
    dV, dk = np.zeros(len(x0)), np.zeros(len(x0))

    for j, nome in enumerate(NOMI):
        x_piu, x_meno = x0.copy(), x0.copy()
        x_piu[j] += h[j]
        x_meno[j] -= h[j]
        piu = flutter_locale(par_da_x(x_piu, par), rif, **opz)
        meno = flutter_locale(par_da_x(x_meno, par), rif, **opz)
        if controlli:
            _controlla(piu, nome)
            _controlla(meno, nome)
        dV[j] = (piu["V_F"] - meno["V_F"]) / (2.0 * h[j])
        dk[j] = (piu["k_F"] - meno["k_F"]) / (2.0 * h[j])
    return dV, dk


# ---------------------------------------------------------------------------
# 3. Formula comune sia per AD che per metodo aggiunto
# ---------------------------------------------------------------------------
def cramer(J):
    """
    Cramer dice che se si può scrivere un sistema come Ax = b allora, se det A esiste ed è diverso da 0, 
    si può scrivere la soluzione come: x = det (A_x) / det (A) e y = det (A_y) / det (A).
    Dove: A_x si ottiene sostituendo la prima colonna di A con il vettore dei termini noti b e A_y si ottiene sostituendo la seconda colonna con b.

    Al flutter det(D)=0 ---> Re (det(D))=0, Im(det(D))=0.
    Il sistema si scrive allora: [[a11, a12], [a21, a22]] [dV; dk] = -[b1; b2] dx 

    Si ottiene:
        dV / dx = det [-b1, a12 ; -b2, a22] / a11a22 - a12a21 = (a12b2 - a22b1) / (a11a22 - a12a21)
        dk /dx =  det [a11, -b1 ; a21, -b2] / a11a22 - a12a21 = (a21b1 - a11b2) / (a11a22 - a12a21)

    Dove: a11 = sensibilità della parte reale rispetto a V
          a12 = sensibilità della parte reale rispetto a k
          a21 = sensibilità della parte immaginaria rispetto a V
          a22 = sensibilità della parte immaginaria rispetto a k

    I valori di a e b li devo trovare con AD o aggiunto

    Output: formule di cramer riguardanti la sensibilità
    """
    a11, a12, a21, a22 = J[0, 0], J[0, 1], J[1, 0], J[1, 1]
    b1, b2 = J[0, 2:], J[1, 2:]
    den = a11 * a22 - a12 * a21
    return (a12 * b2 - a22 * b1) / den, (a21 * b1 - a11 * b2) / den, den


# ---------------------------------------------------------------------------
# 4. Differenziazione automatica sul residuo
# ---------------------------------------------------------------------------
def derivata_theodorsen(k):
    """
    La derivata della funzione di theodorsen si può calcolare a mano. è pari a:
    C'(k) = i (K1^2 - K0^2 - K0 K1 / z) / (K0 + K1)^2   dove   z = ik
    
    Si ricava a partire da C = K1/(K0 + K1)
    """
    z = 1j * k
    K0, K1 = kv(0, z), kv(1, z)
    return 1j * (K1**2 - K0**2 - K0 * K1 / z) / (K0 + K1)**2


_COMPLESSO = jax.ShapeDtypeStruct((), jnp.complex128)   # Questa riga (che viene poi richiamata nelle 2 prossime funzioni) serve per dire che la funzione è uno scalare complesso


@jax.custom_jvp
def theodorsen_jax(k):
    """  per JAX: il valore lo calcola SciPy (theodorsen di flutter_pk_mac), la derivata e' data esatta"""
    return jax.pure_callback(lambda k: np.asarray(theodorsen(float(k)), dtype=np.complex128),
                             _COMPLESSO, k, vmap_method="sequential")


@theodorsen_jax.defjvp
def _theodorsen_jvp(primali, tangenti):
    k, = primali
    dk, = tangenti
    dC = jax.pure_callback(lambda k: np.asarray(derivata_theodorsen(float(k)), dtype=np.complex128),
                           _COMPLESSO, k, vmap_method="sequential")
    return theodorsen_jax(k), dC * dk


def matrice_D_jax(V, k, x):
    """
    Input: velocità V, frequenza k e parametri x
    Output: funzione D(ik, k, V, x) = p^2 A2 + p A1 + A0 con p = ik. 
    
    Stesse matrici di flutter_pk_mac, scritte in JAX:
        A2 = Ms - Ma2/mu,  A1 = Cs/V - Ma1(k)/mu,  A0 = Ks/V^2 - Ma0(k)/mu
    """
    sigma, mu, a, x_theta, r2, zeta_h, zeta_theta = x       # Il vettore x viene scompattato nelle 7 componenti
    p = 1j * k                                              # Essendo al flutter viene richiesto che p = 0 + jk
    C = theodorsen_jax(k)                                   # Viene definita la funzione C di theodorsen
    e, f = 0.5 - a, a + 0.5                                 # Vengono definite e ed f

    # Le varie matrici vengono calcolate a mano
    Ms = jnp.array([[1.0, x_theta], [x_theta, r2]])
    Ks = jnp.array([[sigma**2, 0.0], [0.0, r2]])
    Cs = jnp.array([[2.0 * zeta_h * sigma, 0.0], [0.0, 2.0 * zeta_theta * r2]])

    Ma2 = jnp.array([[-1.0, a], [a, -(1.0 / 8.0 + a**2)]])
    Ma1 = jnp.array([[-2.0 * C, -1.0 - 2.0 * C * e], [2.0 * f * C, -e + 2.0 * f * C * e]])
    Ma0 = jnp.array([[0.0, -2.0 * C], [0.0, 2.0 * f * C]])

    A2 = Ms - Ma2 / mu
    A1 = Cs / V - Ma1 / mu
    A0 = Ks / V**2 - Ma0 / mu
    return p**2 * A2 + p * A1 + A0


def residuo(y):
    """
    Input: vettore y (il vettore è costituito da 9 componenti: V, k, x_1, ... , x_7)
    Output: Parte reale ed immaginaria del determinante di D
    """
    D = matrice_D_jax(y[0], y[1], y[2:])            # Viene costruita la matrice D
    Delta = D[0, 0] * D[1, 1] - D[0, 1] * D[1, 0]   # Viene definito delta ( = det D)
    return jnp.array([Delta.real, Delta.imag])


jacobiano_residuo = jax.jit(jax.jacfwd(residuo))     # tabella 2 x (2 + n), modalita' forward (dipende dal numero di input)
# jax.jacfwd(residuo) è una nuova funzione che prende in ingresso y e calcola lo Jacobiano di y con la modalità forward.
# Lo Jacobiano è costituito da 1 riga per ogni uscita e da una colonna per ogni ingresso
# jax.jit serve a compilare questa funzione così che dopo il primo richiamo sia più veloce
# Nota che l'AD è applicato al residuo. Questo è una funzione con 9 parametri di input (V, k e i 7 parametri) e 2 di output (Re delta e Im delta).

def gradiente_ad(par, rif):
    """
    Output: dV_F/dx, dk_F/dx, info (residuo relativo in (V_F, k_F, x0), Jacobiano, denominatore di Cramer)
    """
    y0 = jnp.asarray(np.concatenate([[rif["V_F"], rif["k_F"]], x_da_par(par)])) # Viene definito un array di 9 elementi (V_f, k_f, x1,...., x7)

    D = np.asarray(matrice_D_jax(y0[0], y0[1], y0[2:]))                         # Viene costruita la matrice D al flutter
    res = np.asarray(residuo(y0))                                               # Viene calcolato il residuo. Dovrebbe esser (0,0)
    scala = abs(D[0, 0] * D[1, 1]) + abs(D[0, 1] * D[1, 0])                     # Vengono sommati i moduli dei 2 prodotto di cui delta è la differenza. Serve a misurare il modulo di delta in modo relativo
    
    J = np.asarray(jacobiano_residuo(y0))                                       # Viene calcolato lo Jacobiano. è qui che l' AD funziona veramente

    dV, dk, den = cramer(J)                                                     # Con i termini a e b calcolati viene richiamata la funzione di Cramer che può risolvere il sistema e calcola dV, dk, den.
    return dV, dk, {"residuo_rel": np.hypot(*res) / scala, "J": J, "den": den}


# ---------------------------------------------------------------------------
# 5. Metodo aggiunto

# Al flutter Dq = 0 -->  dD*q+ D*dq = 0
# Si vuole togliere D*dq. Per farlo si sceglie un vettore psi tale che psi^T*D = 0.
# Si moltiplica a sx per psi^T e si trova: c_v*dV + c_k*dk + c_x*dx = 0 dove c_s = psi^T * dD * q

# c_s è un numero complesso e parte reale ed immaginaria permettono di identificare i coefficienti visti prima necessari per il calcolo di Cramer

# psi è il vettore aggiunto
# ---------------------------------------------------------------------------
def matrice_D(V, k, par):
    """
    Viene costruita la matrice D = D(ik, k, V, par) che era stata costruita prima con JAX. 
    La differenza è che prima, essendo necessaria la differenziazione automatica, le matrici erano state scritte a mano perchè servono in maniera simbolica e l'AD non funziona se non vengono fornite in maniera numerica.
    Non si poteva usare matrici_strutturali perchè questa è una funzione che ha come oputput le matrici numeriche e non simboliche. 
    In questo caso invece vengono usate le funzioni di flutter_pk_mac. 
    
    Output: D, A2, A1, A0
    """
    p = 1j * k
    mu = par["mu"]
    Ms, Ks, Cs = matrici_strutturali(par)
    Ma2, Ma1, Ma0 = matrici_aero(k, par["a"])
    A2 = Ms - Ma2 / mu
    A1 = Cs / V - Ma1 / mu
    A0 = Ks / V**2 - Ma0 / mu
    return p**2 * A2 + p * A1 + A0, A2, A1, A0


def derivate_D(V, k, par):
    """
    Questa funzione effettua il calcolo dello Jacobiano di D A MANO.

    Output: dD/dV, dD/dk, lista delle dD/dx_j
    """
    p = 1j * k
    mu, a, sigma, r2 = par["mu"], par["a"], par["sigma"], par["r2"]
    zeta_h, zeta_theta = par["zeta_h"], par["zeta_theta"]
    C, dC = theodorsen(k), derivata_theodorsen(k)
    e, f = 0.5 - a, a + 0.5

    _, Ks, Cs = matrici_strutturali(par)
    Ma2, Ma1, Ma0 = matrici_aero(k, a)
    _, A2, A1, _ = matrice_D(V, k, par)

    B1 = np.array([[-2.0, -2.0 * e], [2.0 * f, 2.0 * f * e]])
    B0 = np.array([[0.0, -2.0], [0.0, 2.0 * f]])
    E11 = np.array([[1.0, 0.0], [0.0, 0.0]])
    E22 = np.array([[0.0, 0.0], [0.0, 1.0]])

    dD_dV = -p / V**2 * Cs - 2.0 / V**3 * Ks                        # V , in D, compare solo in Cs / V e Ks / V^2 quindi di può derivare e si trovare dD / dV
    dD_dk = 1j * (2.0 * p * A2 + A1) - dC / mu * (p * B1 + B0)      # k entra in D sia attraverso p = jk che attraverso C(k)

    dD_dx = {
        "sigma": (2.0 * sigma / V**2 + 2.0 * zeta_h * p / V) * E11,
        "mu": (p**2 * Ma2 + p * Ma1 + Ma0) / mu**2,
        "a": -(p**2 * np.array([[0.0, 1.0], [1.0, -2.0 * a]])
               + p * np.array([[0.0, 2.0 * C], [2.0 * C, 1.0 - 4.0 * a * C]])
               + np.array([[0.0, 0.0], [0.0, 2.0 * C]])) / mu,       # con x_theta e r2 fissi
        "x_theta": p**2 * np.array([[0.0, 1.0], [1.0, 0.0]]),
        "r2": (p**2 + 2.0 * zeta_theta * p / V + 1.0 / V**2) * E22,
        "zeta_h": 2.0 * sigma * p / V * E11,
        "zeta_theta": 2.0 * r2 * p / V * E22,
    }
    return dD_dV, dD_dk, [dD_dx[n] for n in NOMI]


def vettori_2x2(D):
    """
    Per D 2x2 singolare:
        q_hat       : [D22, -D21] oppure [-D12, D11]
        psi         : [D22, -D12] oppure [D21, -D11]
    Tra le due scelte si prende quella di norma maggiore (l'altra puo' essere quasi nulla).
    """
    q = max([np.array([D[1, 1], -D[1, 0]]), np.array([-D[0, 1], D[0, 0]])], key=np.linalg.norm)
    psi = max([np.array([D[1, 1], -D[0, 1]]), np.array([D[1, 0], -D[0, 0]])], key=np.linalg.norm)
    return q, psi


def aggiunto_stato(V, k, par):
    """
    Questa funzione calcola il vettore aggiunto psi nel caso generale: autovettore y = [y1; y2] di A^T con autovalore ~ ik,
    psi = A2^-T y2.
    Nel caso di matrici 2x2 questo non serve e si può usare la funzione come controllo
    """
    _, A2, A1, A0 = matrice_D(V, k, par)
    A2inv = np.linalg.inv(A2)
    A = np.block([[np.zeros((2, 2)), np.eye(2)],
                  [-A2inv @ A0, -A2inv @ A1]])                       # stessa matrice di stato di flutter_pk_mac
    lam, Y = np.linalg.eig(A.T)
    i = np.argmin(abs(lam - 1j * k))
    return np.linalg.solve(A2.T, Y[2:, i])


def gradiente_aggiunto(par, rif):
    """
    c_s = psi^T (dD/ds) q per s = V, k, x_j
    a11 = Re c_V, a21 = Im c_V, a12 = Re c_k, a22 = Im c_k,
    b1 = Re c_xj, b2 = Im c_xj

    Output: dV_F/dx, dk_F/dx, info (controlli D q ~ 0, D^T psi ~ 0, det D ~ 0, denominatore)
    """
    V, k = rif["V_F"], rif["k_F"]
    D, _, _, _ = matrice_D(V, k, par)
    q = rif["q_hat"]                                                 # forma al flutter dal p-k
    _, psi = vettori_2x2(D)

    nD = np.linalg.norm(D)
    info = {"Dq_rel": np.linalg.norm(D @ q) / (nD * np.linalg.norm(q)),
            "DTpsi_rel": np.linalg.norm(D.T @ psi) / (nD * np.linalg.norm(psi)),
            "det_rel": abs(np.linalg.det(D)) / (abs(D[0, 0] * D[1, 1]) + abs(D[0, 1] * D[1, 0]))}

    dD_dV, dD_dk, dD_dx = derivate_D(V, k, par)
    c = np.array([psi @ M @ q for M in [dD_dV, dD_dk] + dD_dx])     # "@" su vettori 1D: trasposta semplice
    J = np.vstack([c.real, c.imag])                                  # stessa disposizione del Jacobiano dell'AD

    dV, dk, info["den"] = cramer(J)
    return dV, dk, info









# ---------------------------------------------------------------------------
# 6. Quantita' derivate
# ---------------------------------------------------------------------------
def quantita_derivate(dV, dk, V_F, k_F, x0):
    """
    Questa funzione permette il calcolo della sensibilità normalizzata.
    La sensibilità normalizzata è utile perchè permette di confrontare la sensibilità di parametri che hanno ordini di grandezza diversi

    Output: sensibilita' normalizzata S_j = (x0_j / V_F) dV_F/dx_j  e sensibilità del rapporto tra pulsazioni rispetto ad x: d(w_f / w_theta) / dx = V_f + ....

    """
    return x0 / V_F * dV, V_F * dk + k_F * dV


def gradiente_U_rigidezze(dV_dsigma, V_F, sigma, b, omega_theta, K_h, K_theta):
    """
    Regola della catena verso i parametri fisici (sezione 0.4), con U_F = b omega_theta V_F, zeta e r2 fissi:
        dU_F/dK_h     = b omega_theta dV_F/dsigma  sigma / (2 K_h)
        dU_F/dK_theta = b omega_theta / (2 K_theta) [V_F - sigma dV_F/dsigma]
    """
    dU_dKh = b * omega_theta * dV_dsigma * sigma / (2.0 * K_h)
    dU_dKtheta = b * omega_theta / (2.0 * K_theta) * (V_F - sigma * dV_dsigma)
    return dU_dKh, dU_dKtheta








# ----------------------------------------------------------------------------------------------
# ESEMPIO E VERIFICA INCROCIATA

# Questo blocco applica il codice ad un caso concreto e confronta i 4 metodi per il calcolo della sensibilità.
# ----------------------------------------------------------------------------------------------
if __name__ == "__main__":
    par = {
        "mu": 20.0,
        "a": -1.0 / 5.0,
        "x_theta": 1.0 / 10.0,
        "r2": 6.0 / 25.0,
        "sigma": 2.0 / 5.0,
        "zeta_h": 0.0,
        "zeta_theta": 0.0,
    }
    V_vec = np.arange(0.05, 3.0, 0.01)
    x0 = x_da_par(par)

    # Analisi nominale ----------------
    rif = flutter_nominale(par, V_vec)
    print(f"Flutter nominale (modo {rif['modo'] + 1}): V_F = {rif['V_F']:.10f}, k_F = {rif['k_F']:.10f}, "
          f"intervallo [{rif['intervallo'][0]:.2f}, {rif['intervallo'][1]:.2f}], V_D = {rif['V_D']:.4f}, "
          f"Re(p) altro modo = {rif['re_p_altro']:.4f}")

    # Controllo della derivata di Theodorsen ----------------
    # Viene confrontata la derivata di C(k) data dalla formula analitica (derivata_theodorsen) con una differenza finita centrata in k e passo 1e-6
    # Serve perchè sia AD che aggiunto usano questa formula quindi bisogna verificare che sia corretta.
    k_F = rif["k_F"]
    hk = 1e-6
    dC_df = (theodorsen(k_F + hk) - theodorsen(k_F - hk)) / (2 * hk)
    print(f"Confronto C'(k_F): formula = {derivata_theodorsen(k_F):.10f},  diff. finite = {dC_df:.10f}")


    # AD e aggiunto ----------------
    dV_ad, dk_ad, info_ad = gradiente_ad(par, rif)
    dV_agg, dk_agg, info_agg = gradiente_aggiunto(par, rif)


    # Controllo delle derivate di D scritte a mano contro l'AD di D ----------------
    y0 = jnp.asarray(np.concatenate([[rif["V_F"], k_F], x0]))
    jac_D = np.asarray(jax.jacfwd(lambda y: jnp.stack([matrice_D_jax(y[0], y[1], y[2:]).real,
                                                       matrice_D_jax(y[0], y[1], y[2:]).imag]))(y0))
    jac_D = jac_D[0] + 1j * jac_D[1]                                 # (2, 2, 2 + n) complesso
    dD_dV, dD_dk, dD_dx = derivate_D(rif["V_F"], k_F, par)
    print("Confronto tra derivate di D scritte a mano e AD (errore relativo):")
    for i, (nome, M) in enumerate(zip(["V", "k"] + NOMI, [dD_dV, dD_dk] + dD_dx)):
        print(f"  dD/d{nome:<10s} {np.linalg.norm(M - jac_D[:, :, i]) / max(np.linalg.norm(M), 1e-300):.2e}")


    # Controllo di psi (caso generale) e del fattore tra AD e aggiunto (sezione 5.4) ----------------
    D, _, _, _ = matrice_D(rif["V_F"], k_F, par)
    _, psi2 = vettori_2x2(D)
    psi_gen = aggiunto_stato(rif["V_F"], k_F, par)
    print(f"Confronto tra il psi calcolato per sistemi 2x2 e psi estratto come autovettore di A^T (per effettuare il confronto viene usato il MAC) = {matrice_mac(psi2[:, None], psi_gen[:, None])[0, 0]:.12f}")
    dDelta = info_ad["J"][0] + 1j * info_ad["J"][1]                  # dDelta/ds dall'AD
    q_a, psi_a = np.array([D[1, 1], -D[1, 0]]), np.array([D[1, 1], -D[0, 1]])   # prime formule 2x2: q psi^T = D22 adj(D)
    c_a = np.array([psi_a @ M @ q_a for M in [dD_dV, dD_dk] + dD_dx])
    print(f"psi^T dD/ds q / (dDelta/ds) con q = [D22, -D21], psi = [D22, -D12] (deve valere D22 = {D[1, 1]:.6f}):")
    print(f"  {np.round(c_a / dDelta, 6)}")

    # Differenze finite ----------------
    eps_av, eps_ce = 1e-6, 1e-4
    dV_av, dk_av = gradiente_df_avanti(par, rif, eps=eps_av)
    dV_ce, dk_ce = gradiente_df_centrate(par, rif, eps=eps_ce)

    # Confronto ----------------
    print(f"\ndV_F/dx   (avanti eps = {eps_av:.0e}, centrate eps = {eps_ce:.0e})")
    print(f"  {'parametro':<11s} {'avanti':>16s} {'centrate':>16s} {'AD':>16s} {'aggiunto':>16s}   |agg-AD|/|AD|")
    for j, nome in enumerate(NOMI):
        print(f"  {nome:<11s} {dV_av[j]:16.10f} {dV_ce[j]:16.10f} {dV_ad[j]:16.10f} {dV_agg[j]:16.10f}   "
              f"{abs(dV_agg[j] - dV_ad[j]) / abs(dV_ad[j]):.1e}")
    print("dk_F/dx")
    for j, nome in enumerate(NOMI):
        print(f"  {nome:<11s} {dk_av[j]:16.10f} {dk_ce[j]:16.10f} {dk_ad[j]:16.10f} {dk_agg[j]:16.10f}")

    S, dOmega = quantita_derivate(dV_ad, dk_ad, rif["V_F"], k_F, x0)
    print("\nSensibilita' normalizzata S_j (%V_F per +1% di x_j) e d(omega_F/omega_theta)/dx  [AD]")
    for j, nome in enumerate(NOMI):
        effetto = "stabilizzante" if dV_ad[j] > 0 else "destabilizzante"
        if nome in ("a", "zeta_h", "zeta_theta"):          # origine arbitraria o valore nominale nullo
            print(f"  {nome:<11s} dV_F/dx = {dV_ad[j]:+9.4f}   d(omega_F)/dx = {dOmega[j]:+10.5f}   ({effetto})")
        else:
            print(f"  {nome:<11s} S       = {S[j]:+9.4f}   d(omega_F)/dx = {dOmega[j]:+10.5f}   ({effetto})")

    # Studio di convergenza sul passo ---------------------
    eps_vec = 10.0 ** np.arange(-2, -9, -1)
    err_av = np.zeros((len(eps_vec), len(NOMI)))
    err_ce = np.zeros((len(eps_vec), len(NOMI)))
    for i, eps in enumerate(eps_vec):
        dV_a, _ = gradiente_df_avanti(par, rif, eps=eps, controlli=False)
        dV_c, _ = gradiente_df_centrate(par, rif, eps=eps, controlli=False)
        err_av[i] = abs(dV_a - dV_ad) / abs(dV_ad)
        err_ce[i] = abs(dV_c - dV_ad) / abs(dV_ad)
    print("\nStudio sul passo: errore relativo rispetto all'AD (avanti | centrate)")
    print("  eps     " + "".join(f"{n:>22s}" for n in NOMI))
    for i, eps in enumerate(eps_vec):
        print(f"  {eps:.0e}  " + "".join(f"   {err_av[i, j]:8.1e} | {err_ce[i, j]:8.1e}" for j in range(len(NOMI))))

    fig, axs = plt.subplots(1, 2, figsize=(13, 5), layout="constrained", sharey=True)
    for ax, err, titolo in zip(axs, [err_av, err_ce], ["Forward Finite Differences", "Central Finite Differences"]):
        for j, nome in enumerate(NOMI):
            ax.loglog(eps_vec, np.maximum(err[:, j], 1e-16), "o-", ms=4, label=nome)
        ax.set_xlabel(r"$\varepsilon$  ($h_j = \varepsilon\,|x_{0,j}|$)")
        ax.set_title(titolo)
        ax.invert_xaxis()
    axs[0].set_ylabel(
    r"$\frac{|dV_F/dx_j^{DF} - dV_F/dx_j^{AD}|}"
    r"{|dV_F/dx_j^{AD}|}$"
    )
    axs[1].legend()
    plt.show()
