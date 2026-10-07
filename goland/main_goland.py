"""
Problema:
    min   f(x) = (N - sum_i MAC_i) / N
     x
    con   g_i(x) = (omega_i - omega_rif_i) / omega_rif_i = 0     i = 1..N   (frequenze)
          g_m(x) = (m - m_rif) / m_rif = 0                                  (massa)
          x_min <= x <= x_max                                               (limiti)

Variabili di progetto: fattori di scala adimensionali delle proprieta' dentro l'array VARIABILI

Configurazione di riferimento: Goland wing nominale (x = 1 ovunque).
Configurazione iniziale: valori casuali per elemento attorno a X0_INIZIALE (DISPERSIONE_X0, SEME_X0)."""

import time

import jax                  # Libreria per derivazione automatica e calcoli
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from goland_fem import GOLAND, build_goland, modal_analysis, mode_labels
from mac import calcola_mac
from mac import matrice_mac
import matplotlib.pyplot as plt
from gradienti_goland import gradiente_df_centrali, gradiente_df_avanti, crea_gradiente_ad, gradiente_aggiunto
from ottimizzatore import ottimizza, ottimizza_sqp

# ============================================
# DATI DEL PROBLEMA
# ============================================

METODO_GRADIENTE = "ad"                 # "ad", "aggiunto", "differenze_finite" (centrali), "differenze_finite_avanti"
DERIVATE_MATRICI = "ad"                 # solo per il metodo aggiunto: dK/dx e dM/dx con "ad" (jax.jacfwd) o "differenze_finite"
ALGORITMO = "interior_point"            # "interior_point" oppure "sqp"
VERIFICA_GRADIENTI = True               # confronta tutti i metodi di gradiente nel punto iniziale

H_DF = 1e-5                             # passo delle differenze finite su tutta la catena (variabili adimensionali)
H_MATRICI = 1e-4                        # passo delle differenze finite sulle sole matrici (metodo aggiunto)

# Modello ----------------------------------------------------
n_el = 20                               # Numero di elementi lungo l'apertura
n_gdl_nodo = 6                          # Numero gdl per nodo [ux, uy, uz, rx, ry, rz]
n_nodi = n_el + 1                       # Numero di nodi del modello
n_gdl_tot = n_nodi * n_gdl_nodo         # Numero di gdl totali del modello (vanno tolti quelli vincolati)
DOF_LIBERI = np.arange(n_gdl_nodo, n_gdl_tot)     # radice (nodo 0) incastrata

# Variabili di progetto ---------------------------------------
PROPRIETA_PER_ELEMENTO = ("EA", "GJ", "EI_flap", "EI_chord", "m", "I_alpha")
VARIABILI = ("EI_flap", "GJ", "m")      # un fattore di scala per elemento per ciascuna proprieta'
n_var = len(VARIABILI) * n_el           # Definizione del numero di varibiali del problema

X0_INIZIALE = {"EI_flap": 0.8, "GJ": 1.2, "m": 0.9}     # Valore MEDIO iniziale per ciascun gruppo
DISPERSIONE_X0 = 0.3    # ogni elemento parte da X0_INIZIALE * U(1 - DISPERSIONE_X0, 1 + DISPERSIONE_X0)
SEME_X0 = 0             # seme del generatore casuale (None = punto diverso a ogni esecuzione)

# Parametri del problema modale -------------------------------
N_MODI_RIF = 15                 # Modi di riferimento da inseguire
M_MODI = 40                     # Modi estratti a ogni iterazione (M > N, M <= gdl liberi)

# Mode tracking:
# False (come nel paper): 2 modi di riferimento possono essere abbinati allo stesso modo: i loro vincoli diventano identici e SLSQP si ferma
# True: ogni modo si usa una sola volta.
ABBINAMENTO_UNICO = True

# Criteri di ottimizzazione -----------------------------------
MAX_ITER = 300
TOL = 1e-8

LIMITE_MIN, LIMITE_MAX = 0.2, 3.0   # limiti sulle variabili adimensionali (le proprieta' devono restare positive)
BARRIERA_INIZIALE = 1e-4            # parametro di barriera iniziale dell'Interior Point
TOL_SQP = 1e-10                     # tolleranza di arresto di SLSQP su f

# Massa totale: m = r^T M r
R_MASSA = np.zeros(n_gdl_tot)
R_MASSA[1::n_gdl_nodo] = 1.0

#############################################
# FUNZIONI
#############################################

def da_x_a_proprieta(x):
    """x (n_var) -> dizionario {proprieta': array per elemento} da passare a build_goland."""
    return {nome: GOLAND[nome] * x[i * n_el:(i + 1) * n_el] for i, nome in enumerate(VARIABILI)}


def calcola_matrici(x):
    """x -> K, M globali (non vincolate), n_gdl_tot x n_gdl_tot. Scritta in JAX: derivabile."""
    modello = build_goland(num_elements=n_el, **da_x_a_proprieta(x))
    return modello["K"], modello["M"]


calcola_matrici_jit = jax.jit(calcola_matrici)
derivate_matrici_jax = jax.jit(jax.jacfwd(calcola_matrici))

def imposta_numero_elementi(n):
    """Cambia il numero di elementi e aggiorna tutto cio' che ne dipende. Da chiamare PRIMA di prepara()."""
    global n_el, n_nodi, n_gdl_tot, DOF_LIBERI, n_var, R_MASSA, calcola_matrici_jit, derivate_matrici_jax
    n_el = int(n)
    n_nodi = n_el + 1
    n_gdl_tot = n_nodi * n_gdl_nodo
    DOF_LIBERI = np.arange(n_gdl_nodo, n_gdl_tot)
    n_var = len(VARIABILI) * n_el
    R_MASSA = np.zeros(n_gdl_tot)
    R_MASSA[1::n_gdl_nodo] = 1.0
    calcola_matrici_jit = jax.jit(calcola_matrici)
    derivate_matrici_jax = jax.jit(jax.jacfwd(calcola_matrici))


def derivate_matrici(x):
    """dK/dx, dM/dx come array n_var x n_gdl_tot x n_gdl_tot. Nota che sono matrici 3D!!""" 
    if DERIVATE_MATRICI == "differenze_finite":
        dK = np.zeros((n_var, n_gdl_tot, n_gdl_tot))
        dM = np.zeros((n_var, n_gdl_tot, n_gdl_tot))
        for k in range(n_var):
            e_k = np.zeros(n_var)
            e_k[k] = H_MATRICI
            K_piu, M_piu = calcola_matrici_jit(x + e_k)
            K_meno, M_meno = calcola_matrici_jit(x - e_k)
            dK[k] = (np.asarray(K_piu) - np.asarray(K_meno)) / (2 * H_MATRICI)
            dM[k] = (np.asarray(M_piu) - np.asarray(M_meno)) / (2 * H_MATRICI)
    else:
        dK, dM = derivate_matrici_jax(jnp.asarray(x))
        # np.moveaxis sposta l'ultimo asse (le variabili) in prima posizione
        dK = np.moveaxis(np.asarray(dK), -1, 0)
        dM = np.moveaxis(np.asarray(dM), -1, 0)
    return dK, dM


def riduci(A):
    return A[jnp.ix_(DOF_LIBERI, DOF_LIBERI)]    # Elimina righe e colonne dei DOF vincolati


def massa_totale(M):
    return R_MASSA @ M @ R_MASSA


def analisi(K, M, rif):

    # 1) Tolgo i vincoli
    Kr = riduci(K)
    Mr = riduci(M)

    lam, phi = modal_analysis(Kr, Mr, num_modes=M_MODI)     # 2) Analisi modale: tengo solo i primi M_MODI modi

    mac_tracciato, idx = calcola_mac(rif["phi"], phi, ABBINAMENTO_UNICO)    # 3) MAC + mode tracking

    # 4) Funzione obiettivo e vincoli
    omega = jnp.sqrt(lam[idx])
    f = (N_MODI_RIF - jnp.sum(mac_tracciato)) / N_MODI_RIF

    g_freq = (omega - rif["omega"]) / rif["omega"]           # N valori
    massa = massa_totale(M)
    g_massa = (massa - rif["massa"]) / rif["massa"]          # 1 valore
    g = jnp.concatenate([g_freq, g_massa[None]])

    aux = dict(lam=lam, phi=phi, idx=idx, mac=mac_tracciato, omega=omega, massa=massa)
    return f, g, aux


def stampa_variabili(titolo, x, x_rif=None):
    print(titolo)
    for i, nome in enumerate(VARIABILI):
        blocco = slice(i * n_el, (i + 1) * n_el)
        print(f"  {nome + '/' + nome + '0':18s}:", np.round(x[blocco], 4))
        if x_rif is not None:
            print(f"  {'  rif.':18s}:", np.round(x_rif[blocco], 4))


def prepara(verbose=True):
    """
    Costruisce riferimento, funzioni per l'ottimizzatore, x0 e limiti.
    Restituisce un dizionario "ctx" usato da verifica_gradienti() ed esegui_ottimizzazione().
    """
    for nome in VARIABILI:
        if nome not in PROPRIETA_PER_ELEMENTO:
            raise ValueError(f"'{nome}' non puo' essere una variabile per elemento. Le variabili ammesse: {PROPRIETA_PER_ELEMENTO}")
    if M_MODI > len(DOF_LIBERI):
        raise ValueError(f"M_MODI = {M_MODI} maggiore dei gdl liberi ({len(DOF_LIBERI)})")

    # -------------------------------------------------------------------------
    # Configurazione di RIFERIMENTO: Goland wing
    # -------------------------------------------------------------------------
    x_rif = np.ones(n_var)                                                      # Creazione di un vettore di 0 e dimensione pari alle variabili del problema
    K, M = calcola_matrici_jit(jnp.asarray(x_rif))                              # Creazione di M e K della configurazione di riferimento
    lam_rif, phi_rif = modal_analysis(riduci(K), riduci(M), num_modes=M_MODI)
    rif = dict(phi=phi_rif[:, :N_MODI_RIF],
               omega=jnp.sqrt(lam_rif[:N_MODI_RIF]),
               massa=massa_totale(M))

    analisi_jit = jax.jit(analisi)

    # contatore delle analisi modali fatte tramite valuta() (comprese quelle delle differenze finite;
    # AD e aggiunto fanno la loro analisi modale internamente e non sono contate qui)
    conta = {"analisi": 0}

    def valuta(x):
        """x -> (f, g, aux)."""
        conta["analisi"] += 1
        K, M = calcola_matrici_jit(jnp.asarray(x))
        f, g, aux = analisi_jit(K, M, rif)
        return float(f), np.asarray(g), aux

    def f_e_g_jax(x):
        """Catena x -> [f, g] interamente in JAX (serve all'AD)."""
        K, M = calcola_matrici(x)
        f, g, _ = analisi(K, M, rif)
        return jnp.concatenate([f[None], g])

    def grad_aggiunto(x):
        K, M = calcola_matrici_jit(jnp.asarray(x))
        dK, dM = derivate_matrici(x)
        return gradiente_aggiunto(np.asarray(K), np.asarray(M), dK, dM, rif, DOF_LIBERI,
                                  N_MODI_RIF, M_MODI, R_MASSA, ABBINAMENTO_UNICO)

    gradienti_disponibili = {
        "ad": crea_gradiente_ad(f_e_g_jax),
        "aggiunto": grad_aggiunto,
        "differenze_finite": lambda x: gradiente_df_centrali(valuta, x, H_DF),
        "differenze_finite_avanti": lambda x: gradiente_df_avanti(valuta, x, H_DF),
    }

    # -------------------------------------------------------------------------
    # Configurazione INIZIALE (punto di partenza)
    # -------------------------------------------------------------------------
    rng = np.random.default_rng(SEME_X0)
    x0 = np.concatenate([X0_INIZIALE[nome] * rng.uniform(1 - DISPERSIONE_X0, 1 + DISPERSIONE_X0, n_el)
                         for nome in VARIABILI])
    x0 = np.clip(x0, LIMITE_MIN, LIMITE_MAX)            # resta dentro i limiti
    limiti = (LIMITE_MIN * np.ones(n_var), LIMITE_MAX * np.ones(n_var))

    if verbose:
        print(f"Goland wing: {n_el} elementi, {len(DOF_LIBERI)} gdl liberi, "
              f"{n_var} variabili di progetto {VARIABILI}")
        etichette, _ = mode_labels(rif["phi"], build_goland(num_elements=n_el)["Ka_parts"])
        print("Modi di riferimento:")
        for i, (lab, om) in enumerate(zip(etichette, np.asarray(rif["omega"]))):
            print(f"  {i + 1:3d} {lab:>4s} {om / (2 * np.pi):10.3f} Hz")
        print(f"Massa di riferimento: {float(rif['massa']):.3f} kg")
        stampa_variabili("\nConfigurazione iniziale x0:", x0)
        f0, g0, _ = valuta(x0)
        print(f"  f(x0) = {f0:.3e} | max|g(x0)| = {np.max(np.abs(g0)):.2e}")

    return dict(rif=rif, x_rif=x_rif, x0=x0, limiti=limiti, valuta=valuta,
                gradienti=gradienti_disponibili, conta=conta)


def verifica_gradienti(ctx, x, ripetizioni=1, riferimento="ad"):
    """
    Calcola (df, dg) con tutti i metodi nel punto x e li confronta con il metodo "riferimento".
    Il tempo e' la mediana su "ripetizioni" chiamate, esclusa la prima (compilazione JIT).
    Restituisce {nome: dict(df, dg, tempo, analisi, err_f, err_g)}.
    """
    risultati = {}
    for nome, funzione in ctx["gradienti"].items():
        funzione(x)                                     # prima chiamata: esclusa dal tempo (compilazione JIT)
        tempi = []
        for _ in range(ripetizioni):
            ctx["conta"]["analisi"] = 0
            t = time.perf_counter()
            df, dg = funzione(x)
            tempi.append(time.perf_counter() - t)
        risultati[nome] = dict(df=df, dg=dg, tempo=float(np.median(tempi)), analisi=ctx["conta"]["analisi"])
    df_r, dg_r = risultati[riferimento]["df"], risultati[riferimento]["dg"]
    for r in risultati.values():
        r["err_f"] = np.linalg.norm(r["df"] - df_r) / np.linalg.norm(df_r)
        r["err_g"] = np.linalg.norm(r["dg"] - dg_r) / np.linalg.norm(dg_r)
    return risultati


def esegui_ottimizzazione(ctx, algoritmo, metodo, verbose=True, bfgs="normale"):
    """Lancia l'ottimizzatore scelto con il gradiente scelto. Restituisce (risultato, storico, contatori)."""
    ctx["conta"]["analisi"] = 0
    gradiente = ctx["gradienti"][metodo]
    if algoritmo == "interior_point":
        risultato, storico, contatori = ottimizza(ctx["valuta"], gradiente, ctx["x0"], ctx["limiti"],
                                                  max_iter=MAX_ITER, tol=TOL,
                                                  barriera_iniziale=BARRIERA_INIZIALE, verbose=verbose, bfgs=bfgs)
    elif algoritmo == "sqp":
        risultato, storico, contatori = ottimizza_sqp(ctx["valuta"], gradiente, ctx["x0"], ctx["limiti"],
                                                      max_iter=MAX_ITER, tol=TOL_SQP, verbose=verbose)
    else:
        raise ValueError(f"ALGORITMO sconosciuto: {algoritmo}")
    contatori["analisi_totali"] = ctx["conta"]["analisi"]
    return risultato, storico, contatori

def matrici_mac_storico(ctx, storico):
    """Matrice MAC (N_MODI_RIF x M_MODI) per x0 e per ogni iterazione salvata in storico."""
    matrici = []
    for x in [ctx["x0"]] + [d["x"] for d in storico]:
        _, _, aux = ctx["valuta"](x)
        matrici.append(np.asarray(matrice_mac(ctx["rif"]["phi"], aux["phi"])))
    return np.array(matrici)                    # (n_iterazioni + 1) x 15 x 40


#############################################
#   MAIN
#############################################
def main():
    ctx = prepara()

    if VERIFICA_GRADIENTI:
        print("\nVerifica dei gradienti in x0:")
        for nome, r in verifica_gradienti(ctx, ctx["x0"]).items():
            print(f"  {nome:25s} err. rel. vs ad: df = {r['err_f']:.1e}, dg = {r['err_g']:.1e} | "
                  f"tempo = {r['tempo'] * 1e3:8.2f} ms")

    print(f"\nOttimizzazione con algoritmo '{ALGORITMO}' e gradiente '{METODO_GRADIENTE}':")
    risultato, storico, contatori = esegui_ottimizzazione(ctx, ALGORITMO, METODO_GRADIENTE)
    print(f"Analisi modali totali (comprese quelle per le differenze finite): {contatori['analisi_totali']}")

    # -------------------------------------------------------------------------
    # RISULTATI
    # -------------------------------------------------------------------------
    rif = ctx["rif"]
    x = risultato.x
    f, g, aux = ctx["valuta"](x)
    print("\nRisultato finale:")
    print(f"  f = {f:.3e} | MAC dei modi abbinati = {np.round(np.asarray(aux['mac']), 6)}")
    print(f"  vincoli g = {np.array2string(g, precision=2)}")
    print("  freq. finali [Hz]:", np.round(np.asarray(aux["omega"]) / (2 * np.pi), 3))
    print("  freq. rif.   [Hz]:", np.round(np.asarray(rif["omega"]) / (2 * np.pi), 3))
    print(f"  massa finale = {float(aux['massa']):.3f} kg | rif. = {float(rif['massa']):.3f} kg")
    stampa_variabili("  Variabili di progetto:", x, ctx["x_rif"])

    np.save("storico_goland.npy", storico, allow_pickle=True)

    matrici = matrici_mac_storico(ctx, storico)
    ultima = len(matrici) - 1
    np.save("mac_storico.npy", matrici)
if __name__ == "__main__":
    main()
