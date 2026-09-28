"""
gradienti.py - Tre modi di calcolare le derivate della funzione obiettivo e dei vincoli
rispetto alle variabili di progetto x.

Il problema ha:
    f(x)  : funzione obiettivo (1 valore)          (df/dx è un vettore di n_var valori)
    g(x)  : vincoli (N frequenze + 1 massa)        c(dg/dx  è una matrice (N+1) x n_var, lo "Jacobiano")

Metodi:
    1) gradiente_df        : differenze finite centrali
    2) gradiente_ad        : differenziazione automatica di JAX (reverse): circa (1 + N + 1) passaggi all'indietro, indipendente da n_var
                             funziona SOLO se K e M sono scritte in JAX
    3) gradiente_aggiunto  : Richiede dK/dx e dM/dx!!!
                             costo: 1 analisi modale + N sistemi lineari (uno per modo), indipendente da n_var
"""

import numpy as np
import scipy.linalg
import jax
import jax.numpy as jnp

from mac import calcola_mac


# =============================================================================
# 1) DIFFERENZE FINITE CENTRALI
# =============================================================================
def gradiente_df(valuta, x, h):
    """
    valuta : funzione x -> (f, g, aux)   (la stessa usata dall'ottimizzatore)
    x      : punto in cui calcolare le derivate
    h      : passo delle differenze finite

    Per ogni variabile k:   df/dx_k ~ [f(x + h e_k) - f(x - h e_k)] / (2h)     (e_k = versore k)
    """
    n_var = len(x)                      # len() = numero di elementi di un vettore
    f0, g0, _ = valuta(x)               # "_" = valore restituito che non ci serve
    df = np.zeros(n_var)
    dg = np.zeros((len(g0), n_var))
    for k in range(n_var):
        e_k = np.zeros(n_var)
        e_k[k] = h                      # perturbazione solo sulla variabile k
        f_piu, g_piu, _ = valuta(x + e_k)
        f_meno, g_meno, _ = valuta(x - e_k)
        df[k] = (f_piu - f_meno) / (2 * h)
        dg[:, k] = (g_piu - g_meno) / (2 * h)     # colonna k dello Jacobiano dei vincoli
    return df, dg

# =============================================================================
# 2) DIFFERENZE FINITE IN AVANTI
# =============================================================================
def gradiente_df(valuta, x, h):
    """
    valuta : funzione x -> (f, g, aux)   (la stessa usata dall'ottimizzatore)
    x      : punto in cui calcolare le derivate
    h      : passo delle differenze finite

    Per ogni variabile k:   df/dx_k ~ [f(x + h e_k) - f(x - h e_k)] / (2h)     (e_k = versore k)
    """
    n_var = len(x)                      # len() = numero di elementi di un vettore
    f0, g0, _ = valuta(x)               # "_" = valore restituito che non ci serve
    df = np.zeros(n_var)
    dg = np.zeros((len(g0), n_var))
    for k in range(n_var):
        e_k = np.zeros(n_var)
        e_k[k] = h                      # perturbazione solo sulla variabile k
        f_piu, g_piu, _ = valuta(x + e_k)
        df[k] = (f_piu - f0) / ( h)
        dg[:, k] = (g_piu - g0) / h     # colonna k dello Jacobiano dei vincoli
    return df, dg

# =============================================================================
# 3) DIFFERENZIAZIONE AUTOMATICA (JAX)
# =============================================================================
def crea_gradiente_ad(f_e_g_jax):
    """
    f_e_g_jax : funzione x -> vettore [f, g_1, ..., g_{N+1}] scritta interamente in JAX.

    Restituisce una funzione x -> (df, dg).
    jax.jacrev calcola lo Jacobiano con l'AD in modo "reverse": un passaggio all'indietro per ogni uscita
    (qui 1 + N + 1 = 7), qualunque sia il numero di variabili.
    jax.jit compila il tutto: la prima chiamata e' lenta, le successive veloci.
    """
    jacobiano = jax.jit(jax.jacrev(f_e_g_jax))

    def gradiente_ad(x):
        Jac = np.asarray(jacobiano(jnp.asarray(x)))    # matrice (1 + N + 1) x n_var
        return Jac[0], Jac[1:]                          # prima riga = df/dx, righe successive = dg/dx
    return gradiente_ad


# =============================================================================
# 4) METODO AGGIUNTO
# =============================================================================
def gradiente_aggiunto(K, M, dK, dM, rif, dof_liberi, n_modi_rif, m_modi):
    """
    K, M     : matrici globali 33x33 nel punto x (non vincolate)
    dK, dM   : derivate delle matrici, array n_var x 33 x 33  (dK[k] = dK/dx_k)
    rif      : dizionario con phi, omega, massa del riferimento
    dof_liberi, n_modi_rif (N), m_modi (M): come nel main

    Derivata dell'autovalore: dlambda/dx_k = phi^T (dK_k - lambda dM_k) phi

    Derivata di una funzione f(phi) che dipende dall'autovettore (il MAC):
       le equazioni che definiscono (phi, lambda) sono
           R1 = (K - lambda M) phi       = 0
           R2 = 1/2 (1 - phi^T M phi)    = 0
       Invece di calcolare dphi/dx_k per ogni variabile (n_var sistemi), si risolve UN solo sistema
       aggiunto per modo:
           | K - lambda M    -M phi |  | psi1 |       | df/dphi    |
           |                        |  |      |  = -  |            |
           | -(M phi)^T        0    |  | psi2 |       | df/dlambda |
       e poi, per ogni variabile (solo prodotti matrice-vettore, economici):
           df/dx_k = psi1^T (dK_k - lambda dM_k) phi  -  1/2 psi2 phi^T dM_k phi
    """
    N = n_modi_rif
    n_var = dK.shape[0]

    # --- tolgo i vincoli (anche dalle derivate delle matrici)
    Kr = K[np.ix_(dof_liberi, dof_liberi)]
    Mr = M[np.ix_(dof_liberi, dof_liberi)]
    dKr = dK[:, dof_liberi][:, :, dof_liberi]            # n_var x 30 x 30
    dMr = dM[:, dof_liberi][:, :, dof_liberi]

    # --- analisi modale: solo i primi m_modi modi (come farebbe un solutore per matrici grandi)
    #     scipy.linalg.eigh(K, M) risolve K phi = lambda M phi e normalizza i modi alla massa
    lam, phi = scipy.linalg.eigh(Kr, Mr, subset_by_index=[0, m_modi - 1])

    # --- mode tracking, identico a quello usato nell'analisi
    mac_tracciato, idx = calcola_mac(rif["phi"], phi)
    idx = np.asarray(idx)
    phi_rif = np.asarray(rif["phi"])
    omega_rif = np.asarray(rif["omega"])

    df = np.zeros(n_var)
    dg = np.zeros((N + 1, n_var))

    for i in range(N):                                   # ciclo sui modi di riferimento
        l_i = lam[idx[i]]                                # autovalore del modo abbinato
        p = phi[:, idx[i]]                               # autovettore del modo abbinato
        om_i = np.sqrt(l_i)

        # matrici "dK_k - lambda dM_k" per tutte le variabili insieme: n_var x 30 x 30
        dA = dKr - l_i * dMr

        # --- a) vincolo sulla frequenza: g_i = (omega_i - omega_rif_i) / omega_rif_i
        # np.einsum("i,kij,j->k", p, dA, p) calcola p^T dA[k] p per ogni k (una riga di codice per n_var prodotti)
        dlam = np.einsum("i,kij,j->k", p, dA, p)
        dg[i] = dlam / (2 * om_i * omega_rif[i])         # domega/dlambda = 1/(2 omega)

        # --- b) obiettivo f = (N - sum MAC_i) / N  ->  contributo del modo i
        pr = phi_rif[:, i]
        a = pr @ p                                       # prodotto scalare phi_rif^T phi
        b = pr @ pr
        c = p @ p
        # derivata di MAC = a^2 / (b c) rispetto a phi, poi del termine -MAC/N
        dMAC_dphi = 2 * a * pr / (b * c) - 2 * a**2 * p / (b * c**2)
        df_dphi = -dMAC_dphi / N
        df_dlam = 0.0                                    # il MAC non dipende dall'autovalore

        # sistema aggiunto (matrice "bordata", simmetrica, non singolare se l'autovalore e' semplice)
        Mp = Mr @ p
        n = len(p)
        A = np.zeros((n + 1, n + 1))
        A[:n, :n] = Kr - l_i * Mr
        A[:n, n] = -Mp
        A[n, :n] = -Mp
        termine_noto = -np.concatenate([df_dphi, [df_dlam]])
        psi = np.linalg.solve(A, termine_noto)           # risolve A psi = termine_noto
        psi1, psi2 = psi[:n], psi[n]

        df += np.einsum("i,kij,j->k", psi1, dA, p) - 0.5 * psi2 * np.einsum("i,kij,j->k", p, dMr, p)

    # --- vincolo sulla massa: g_m = (m - m_rif) / m_rif, con m = r^T M r (r = traslazione rigida lungo x)
    r = np.zeros(M.shape[0])
    r[0::3] = 1.0
    dg[N] = np.einsum("i,kij,j->k", r, dM, r) / float(rif["massa"])

    return df, dg
