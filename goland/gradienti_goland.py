"""
gradienti_goland.py - Copia di gradienti.py adattata alla Goland wing (6 gdl per nodo).

Differenze rispetto a gradienti.py:
    - le due differenze finite hanno nomi distinti (in gradienti.py avevano lo stesso nome e la
      seconda, in avanti, sovrascriveva la prima, centrale);
    - nel metodo aggiunto il vettore r usato per la massa (m = r^T M r) viene passato dal main,
      invece di essere fisso a r[0::3] (valido solo per 3 gdl per nodo).

Il problema ha:
    f(x)  : funzione obiettivo (1 valore)          (df/dx e' un vettore di n_var valori)
    g(x)  : vincoli (N frequenze + 1 massa)        (dg/dx e' una matrice (N+1) x n_var, lo "Jacobiano")

Metodi:
    1) gradiente_df_centrali : differenze finite centrali  (2 n_var analisi)
    2) gradiente_df_avanti   : differenze finite in avanti (n_var + 1 analisi)
    3) crea_gradiente_ad     : differenziazione automatica di JAX (reverse), funziona SOLO se K e M sono scritte in JAX
    4) gradiente_aggiunto    : richiede dK/dx e dM/dx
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
def gradiente_df_centrali(valuta, x, h):
    """
    valuta : funzione x -> (f, g, aux)   (la stessa usata dall'ottimizzatore)
    x      : punto in cui calcolare le derivate
    h      : passo delle differenze finite

    Per ogni variabile k:   df/dx_k ~ [f(x + h e_k) - f(x - h e_k)] / (2h)     (e_k = versore k)
    """
    n_var = len(x)
    f0, g0, _ = valuta(x)
    df = np.zeros(n_var)
    dg = np.zeros((len(g0), n_var))
    for k in range(n_var):
        e_k = np.zeros(n_var)
        e_k[k] = h
        f_piu, g_piu, _ = valuta(x + e_k)
        f_meno, g_meno, _ = valuta(x - e_k)
        df[k] = (f_piu - f_meno) / (2 * h)
        dg[:, k] = (g_piu - g_meno) / (2 * h)
    return df, dg


# =============================================================================
# 2) DIFFERENZE FINITE IN AVANTI
# =============================================================================
def gradiente_df_avanti(valuta, x, h):
    """
    Come gradiente_df_centrali, ma:   df/dx_k ~ [f(x + h e_k) - f(x)] / h
    """
    n_var = len(x)
    f0, g0, _ = valuta(x)
    df = np.zeros(n_var)
    dg = np.zeros((len(g0), n_var))
    for k in range(n_var):
        e_k = np.zeros(n_var)
        e_k[k] = h
        f_piu, g_piu, _ = valuta(x + e_k)
        df[k] = (f_piu - f0) / h
        dg[:, k] = (g_piu - g0) / h
    return df, dg


# =============================================================================
# 3) DIFFERENZIAZIONE AUTOMATICA (JAX)
# =============================================================================
def crea_gradiente_ad(f_e_g_jax):
    """
    f_e_g_jax : funzione x -> vettore [f, g_1, ..., g_{N+1}] scritta interamente in JAX.

    Restituisce una funzione x -> (df, dg).
    jax.jacrev calcola lo Jacobiano con l'AD in modo "reverse": un passaggio all'indietro per ogni uscita
    (qui 1 + N + 1), qualunque sia il numero di variabili.
    """
    jacobiano = jax.jit(jax.jacrev(f_e_g_jax))

    def gradiente_ad(x):
        Jac = np.asarray(jacobiano(jnp.asarray(x)))    # matrice (1 + N + 1) x n_var
        return Jac[0], Jac[1:]                          # prima riga = df/dx, righe successive = dg/dx
    return gradiente_ad


# =============================================================================
# 4) METODO AGGIUNTO
# =============================================================================
def gradiente_aggiunto(K, M, dK, dM, rif, dof_liberi, n_modi_rif, m_modi, r_massa, abbinamento_unico=False):
    """
    K, M     : matrici globali n_gdl_tot x n_gdl_tot nel punto x (non vincolate)
    dK, dM   : derivate delle matrici, array n_var x n_gdl_tot x n_gdl_tot  (dK[k] = dK/dx_k)
    rif      : dizionario con phi, omega, massa del riferimento
    dof_liberi, n_modi_rif (N), m_modi (M): come nel main
    r_massa  : vettore n_gdl_tot di traslazione rigida (1 sui gdl di una traslazione, 0 altrove),
               tale che la massa totale sia m = r^T M r
    abbinamento_unico : come in mac.calcola_mac (deve essere uguale a quello usato nell'analisi)

    Derivata dell'autovalore: dlambda/dx_k = phi^T (dK_k - lambda dM_k) phi

    Derivata di una funzione f(phi) che dipende dall'autovettore (il MAC):
       le equazioni che definiscono (phi, lambda) sono
           R1 = (K - lambda M) phi       = 0
           R2 = 1/2 (1 - phi^T M phi)    = 0
       Si risolve UN solo sistema aggiunto per modo:
           | K - lambda M    -M phi |  | psi1 |       | df/dphi    |
           |                        |  |      |  = -  |            |
           | -(M phi)^T        0    |  | psi2 |       | df/dlambda |
       e poi, per ogni variabile:
           df/dx_k = psi1^T (dK_k - lambda dM_k) phi  -  1/2 psi2 phi^T dM_k phi
    """
    N = n_modi_rif
    n_var = dK.shape[0]

    # --- tolgo i vincoli (anche dalle derivate delle matrici)
    Kr = K[np.ix_(dof_liberi, dof_liberi)]
    Mr = M[np.ix_(dof_liberi, dof_liberi)]
    dKr = dK[:, dof_liberi][:, :, dof_liberi]            # n_var x n_liberi x n_liberi
    dMr = dM[:, dof_liberi][:, :, dof_liberi]

    # --- analisi modale: solo i primi m_modi modi
    lam, phi = scipy.linalg.eigh(Kr, Mr, subset_by_index=[0, m_modi - 1])

    # --- mode tracking, identico a quello usato nell'analisi
    mac_tracciato, idx = calcola_mac(rif["phi"], phi, abbinamento_unico)
    idx = np.asarray(idx)
    phi_rif = np.asarray(rif["phi"])
    omega_rif = np.asarray(rif["omega"])

    df = np.zeros(n_var)
    dg = np.zeros((N + 1, n_var))

    for i in range(N):                                   # ciclo sui modi di riferimento
        l_i = lam[idx[i]]
        p = phi[:, idx[i]]
        om_i = np.sqrt(l_i)

        dA = dKr - l_i * dMr                             # n_var x n_liberi x n_liberi

        # --- a) vincolo sulla frequenza: g_i = (omega_i - omega_rif_i) / omega_rif_i
        dlam = np.einsum("i,kij,j->k", p, dA, p)
        dg[i] = dlam / (2 * om_i * omega_rif[i])         # domega/dlambda = 1/(2 omega)

        # --- b) obiettivo f = (N - sum MAC_i) / N  ->  contributo del modo i
        pr = phi_rif[:, i]
        a = pr @ p
        b = pr @ pr
        c = p @ p
        dMAC_dphi = 2 * a * pr / (b * c) - 2 * a**2 * p / (b * c**2)
        df_dphi = -dMAC_dphi / N
        df_dlam = 0.0                                    # il MAC non dipende dall'autovalore

        # sistema aggiunto (matrice "bordata", non singolare se l'autovalore e' semplice)
        Mp = Mr @ p
        n = len(p)
        A = np.zeros((n + 1, n + 1))
        A[:n, :n] = Kr - l_i * Mr
        A[:n, n] = -Mp
        A[n, :n] = -Mp
        termine_noto = -np.concatenate([df_dphi, [df_dlam]])
        psi = np.linalg.solve(A, termine_noto)
        psi1, psi2 = psi[:n], psi[n]

        df += np.einsum("i,kij,j->k", psi1, dA, p) - 0.5 * psi2 * np.einsum("i,kij,j->k", p, dMr, p)

    # --- vincolo sulla massa: g_m = (m - m_rif) / m_rif, con m = r^T M r (matrice NON vincolata)
    dg[N] = np.einsum("i,kij,j->k", r_massa, dM, r_massa) / float(rif["massa"])

    return df, dg
