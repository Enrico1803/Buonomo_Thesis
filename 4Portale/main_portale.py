"""
SHM del portale.

---------------------------------------------------------------------------------------

Problema:
    min   f(x) = (N - sum_i MAC_i) / N
     x
    con   g_i(x) = (omega_i - omega_rif_i) / omega_rif_i = 0     i = 1..N   (frequenze)
          x_min <= x <= x_max                                               (limiti)

---------------------------------------------------------------------------------------

Variabili: fattori di scala adimensionali di E nei nodi strutturali (3 n_el + 1).
All'interno di ogni elemento E è interpolato linearmente.

NO vincolo sulla massa: il danno modifica solo la rigidezza, la massa e' costante.

Configurazione di riferimento: portale danneggiato (DANNI_RIF) è quella da ritrovare.
Configurazione iniziale: valori casuali per nodo attorno a X0_INIZIALE.
"""

import time
import csv

import jax                  # libreria per derivazione automatica e calcoli
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
from jax.scipy.linalg import solve_triangular

import portale_fem as pf
from portale_fem import build_portale
from mac import calcola_mac
from mac import matrice_mac
from gradienti_goland import gradiente_df_centrali, gradiente_df_avanti, crea_gradiente_ad, gradiente_aggiunto
from ottimizzatore import ottimizza, ottimizza_sqp

# ============================================
# DATI DEL PROBLEMA
# ============================================

METODO_GRADIENTE = "ad"                 # "ad", "aggiunto", "differenze_finite" (centrali), "differenze_finite_avanti"
DERIVATE_MATRICI = "differenze_finite"  # solo per il metodo aggiunto: dK/dx e dM/dx con "ad" (jax.jacfwd) o "differenze_finite"
ALGORITMO = "sqp"                       # "interior_point" oppure "sqp"
VERIFICA_GRADIENTI = False              # confronta tutti i metodi di gradiente nel punto iniziale. "True" o "False"
bfgs_type = "normale"                   # "normale", "damped"
CHOLESKY = False                        # True: Cholesky di M e L^-1 calcolati una volta in prepara() (M costante: il danno cambia solo E)
                                        # False: Cholesky di M e L^-1 ricalcolati a ogni analisi modale

H_DF = 1e-5                             # passo delle differenze finite su tutta la catena (variabili adimensionali)
H_MATRICI = 1e-4                        # passo delle differenze finite sulle sole matrici (metodo aggiunto)

# Modello ----------------------------------------------------
n_el = 10                               # Numero di elementi di ciascuna trave

n_gdl_nodo = 6                          # Numero gdl per nodo [ux, uy, uz, rx, ry, rz]
n_nodi = 3 * n_el + 1
n_gdl_tot = n_nodi * n_gdl_nodo
DOF_LIBERI = np.arange(n_gdl_nodo, n_gdl_tot - n_gdl_nodo)    # basi incastrate: primo e ultimo nodo

# Variabili di progetto ---------------------------------------
n_var = n_nodi                          # un fattore di scala di E per nodo

# Qui scrivi il danneggiamento della configurazione di RIFERIMENTO (da trovare)--------------------
# Nella "posizione" avviene la riduzione di E della quantità ampiezza. Intorno a quel punto c'è una diminuzione che segue una curva gaussiana ma a testa in giù
#     x(s) = 1 - ampiezza * exp(-((s - s_centro) / larghezza)^2)

#   trave     : "montante sx", "traversa", "montante dx"
#   posizione : in [0, 1]; montanti: 0 = base, 1 = angolo; traversa: 0 = angolo sx, 1 = angolo dx
#   ampiezza  : riduzione massima di E (0.3 = -30%)
#   larghezza : estensione del danno [m]
DANNI_RIF = (
    dict(trave="montante sx", posizione=0.4, ampiezza=0.4, larghezza=0.3),
    dict(trave="traversa", posizione=0.7, ampiezza=0.3, larghezza=0.4),
    dict(trave="montante dx", posizione=0.4, ampiezza=0.6, larghezza=0.3)
)

# Configurazione iniziale da cui comincia la ricerca ---------------------------------------
X0_INIZIALE = 1.0        # Valore MEDIO iniziale (1 = struttura integra)
DISPERSIONE_X0 = 0.30    # Ogni nodo parte da X0_INIZIALE * U(1 - DISPERSIONE_X0, 1 + DISPERSIONE_X0)
SEME_X0 = 0              # seme del generatore casuale (None = punto diverso a ogni esecuzione)

# Parametri del problema modale -------------------------------
N_MODI_RIF = 10                 # Modi di riferimento da inseguire
M_MODI = 30                     # Modi estratti a ogni iterazione

# Mode tracking:
# False: 2 modi di riferimento possono essere abbinati allo stesso modo (i loro vincoli diventano identici e SLSQP si ferma)
# True: ogni modo si usa una sola volta.
ABBINAMENTO_UNICO = True

# Criteri di ottimizzazione -----------------------------------
MAX_ITER = 400
TOL = 1e-8

LIMITE_MIN, LIMITE_MAX = 0.2, 1.5   # limiti sulle variabili adimensionali per far sì che E resti positivo
BARRIERA_INIZIALE = 1e-4            # parametro di barriera iniziale dell'Interior Point
TOL_SQP = 1e-10                     # tolleranza di arresto di SLSQP su f

#############################################
# ANALISI MODALE
#############################################
def inversa_cholesky(Ma):
    """L^-1, con Ma = L L^T (Cholesky). Ma deve essere simmetrica e definita positiva."""
    Lc = jnp.linalg.cholesky(Ma)                            # Con Cholesky se una matrice è definita positiva si puo riscrivere come A=L*L^T
    return solve_triangular(Lc, jnp.eye(Ma.shape[0]), lower=True)

def modal_analysis(Ka, Ma, num_modes=None, Linv=None):
    """
    Questa funzione risolve il problema agli autovalori generalizzato: K phi = omega^2 M phi.

    Per farlo trasforma il problema agli autovalori da generalizzato a standard con Cholesky.
    Lo fa perchè JAX non supporta il problema agli autovalori generalizzato. 
    I modi vengono normalizzati rispetto la massa (phi^T M phi = I).

    Linv : None -> L^-1 viene calcolata qui da Ma (Cholesky a ogni chiamata)
           array -> L^-1 gia' calcolata fuori (M costante), Ma non viene usata
    
    Input: Matrici M e K della struttura
    Output: Autovalori ed autovettori del problema agli autovalori
    """
    if Linv is None:
        Linv = inversa_cholesky(Ma)
    A = Linv @ Ka @ Linv.T
    A = 0.5 * (A + A.T)                                     # Rende la matrice perfettamente simmetrica. Serve perchè ne ha bisogno eigh per funzionare
    w2, V = jnp.linalg.eigh(A)                              # Calcolo di autovalori ed autovettori
    if num_modes is not None:                               # tronco PRIMA di tornare in coordinate fisiche (meno prodotti)
        w2, V = w2[:num_modes], V[:, :num_modes]
    phi = Linv.T @ V
    imax = jnp.argmax(jnp.abs(phi), axis=0)
    phi = phi * jnp.sign(phi[imax, jnp.arange(phi.shape[1])])   # segno fissato: componente di modulo massimo positiva
    return w2, phi


def strain_energy_fractions(phi, Ka_parts):
    """
    Questa funzione calcola, per ogni modo, la frazione di energia di deformazione legata alla deformazione: assiale, torsione, flessione nel piano, flessione fuori piano].
    
    Per funzionare ha bisogno della matrice dei modi (phi) e delle parti della matrice di rigidezza
    
    A sinistra della freccia ci sono gli indici di ciascun ingresso: phi → im, Ka_parts → kij, phi → jm.
    A destra della freccia ci sono gli indici dell'uscita: mk.
    E[m, k] = Σᵢ Σⱼ phi[i, m] · Ka_parts[k, i, j] · phi[j, m] = φₘᵀ Kₖ φₘ

    Quindi la riga calcola per ogni modo m e ogni tipo di deformazione k, la forma quadratica del modo con quella parte di rigidezza.
    """
    E = jnp.einsum("im,kij,jm->mk", phi, Ka_parts, phi)

    return E / E.sum(1, keepdims=True)


def mode_labels(phi, Ka_parts):
    """
    Questa funzione in base all'energia di deformazione calcolata attribuisce un etichetta del tipo: 'F1', 'P1', 'T1'
    
    Input: Matrice di rigidezza della struttura e autovettori
    Output: etichetta e frazione di energia legata a flessione, torsione,...
    """
    frac = np.asarray(strain_energy_fractions(phi, Ka_parts))
    counts = {c: 0 for c in pf.STRAIN_CODES}
    labels = []
    for f in frac:
        c = pf.STRAIN_CODES[int(np.argmax(f))]
        counts[c] += 1
        labels.append(f"{c}{counts[c]}")
    return labels, frac

#############################################
# FUNZIONI
#############################################

def configurazione_danneggiata(danni):
    """Fattori di scala nodali (n_var) del portale con i danni in DANNI_RIF."""
    H, L = pf.PORTALE["H"], pf.PORTALE["L"]
    X = np.asarray(pf.build_geometry(n_el, H, L)["X"])
    s_nodi = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))])   # ascissa curvilinea dei nodi
    x = np.ones(n_nodi) # Array con soli 1 grande come il numero di nodi della struttura che poi verrà modificato aggiungendo il "danneggiamento"
    for d in danni:
        if d["trave"] == "montante sx":
            s_c = d["posizione"] * H
        elif d["trave"] == "traversa":
            s_c = H + d["posizione"] * L
        elif d["trave"] == "montante dx":
            s_c = H + L + (1.0 - d["posizione"]) * H          # il montante dx e' percorso dall'angolo alla base
        x = x * (1.0 - d["ampiezza"] * np.exp(-((s_nodi - s_c) / d["larghezza"]) ** 2))
        # Nota che s_nodi è un vettore con le coordinate nodali di tutto il modello. 
        # Quindi noi stiamo definendo la gaussiana come una funzione continua ma la stiamo valutando solo ai nodi
        # x possiede dunque un valore solo ai nodi del modello. x diventa x_rif, che arriva a build_portale come scala_E.
    return x # Array con il danneggiamento della struttura


def calcola_matrici(x):
    modello = build_portale(num_elements=n_el, scala_E=x) # A partire dalla configurazione x la funzione calcola le matricio M e K globali e NON vincolate
    return modello["K"], modello["M"]


calcola_matrici_jit = jax.jit(calcola_matrici)
derivate_matrici_jax = jax.jit(jax.jacfwd(calcola_matrici))

def derivate_matrici(x):
    """dK/dx, dM/dx come array n_var x n_gdl_tot x n_gdl_tot. Nota che sono matrici 3D!! (dM/dx = 0)"""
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


def analisi(K, M, rif):

    lam, phi = modal_analysis(riduci(K), riduci(M), num_modes=M_MODI, Linv=rif["Linv"])     # Analisi modale con matrici ridotte. Tengo solo i primi M_MODI modi
    mac_tracciato, idx = calcola_mac(rif["phi"], phi, ABBINAMENTO_UNICO)    # MAC + mode tracking

    # Funzione obiettivo e vincoli (solo frequenze)
    omega = jnp.sqrt(lam[idx])
    f = (N_MODI_RIF - jnp.sum(mac_tracciato)) / N_MODI_RIF
    g = (omega - rif["omega"]) / rif["omega"]               # N valori

    aux = dict(lam=lam, phi=phi, idx=idx, mac=mac_tracciato, omega=omega)
    return f, g, aux


def stampa_variabili(titolo, x, x_rif=None):
    """Stampa i fattori di scala nodali trave per trave (i nodi d'angolo compaiono in entrambe le travi)."""
    print(titolo)
    for i, nome in enumerate(pf.TRAVI):
        blocco = slice(i * n_el, (i + 1) * n_el + 1)
        print(f"  {nome:18s}:", np.round(x[blocco], 4))
        if x_rif is not None:
            print(f"  {'  rif.':18s}:", np.round(x_rif[blocco], 4))


def prepara(verbose=True):
    """
    Costruisce riferimento, funzioni per l'ottimizzatore, x0 e limiti.
    Restituisce un dizionario "ctx" usato da verifica_gradienti() ed esegui_ottimizzazione().
    """
    if M_MODI > len(DOF_LIBERI):
        raise ValueError(f"M_MODI = {M_MODI} maggiore dei gdl liberi ({len(DOF_LIBERI)})")
    if N_MODI_RIF > M_MODI:
        raise ValueError(f"N_MODI_RIF = {N_MODI_RIF} maggiore di M_MODI = {M_MODI}")

    # -------------------------------------------------------------------------
    # Configurazione di RIFERIMENTO: portale danneggiato
    # -------------------------------------------------------------------------
    x_rif = configurazione_danneggiata(DANNI_RIF)

    if x_rif.min() < LIMITE_MIN or x_rif.max() > LIMITE_MAX:
        raise ValueError("La configurazione di riferimento e' fuori dai limiti LIMITE_MIN, LIMITE_MAX")
    
    K, M = calcola_matrici_jit(jnp.asarray(x_rif))                              # M e K della configurazione di riferimento
    # M non dipende dalle variabili (il danno cambia solo E): se richiesto, L^-1 si calcola UNA volta qui
    Linv = inversa_cholesky(riduci(M)) if CHOLESKY else None
    lam_rif, phi_rif = modal_analysis(riduci(K), riduci(M), num_modes=M_MODI, Linv=Linv)
    rif = dict(phi=phi_rif[:, :N_MODI_RIF],
               omega=jnp.sqrt(lam_rif[:N_MODI_RIF]),
               Linv=Linv)                                   # None se CHOLESKY_UNA_VOLTA = False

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
        rif_aggiunto = dict(rif, massa=1.0)     # gradiente_aggiunto calcola sempre anche la riga della massa: non usata
        df, dg = gradiente_aggiunto(np.asarray(K), np.asarray(M), dK, dM, rif_aggiunto, DOF_LIBERI,
                                    N_MODI_RIF, M_MODI, ABBINAMENTO_UNICO)
        return df, dg       # tengo solo le righe delle frequenze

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
    x0 = X0_INIZIALE * rng.uniform(1 - DISPERSIONE_X0, 1 + DISPERSIONE_X0, n_var)
    x0 = np.clip(x0, LIMITE_MIN, LIMITE_MAX)            # resta dentro i limiti
    limiti = (LIMITE_MIN * np.ones(n_var), LIMITE_MAX * np.ones(n_var))

    if verbose:
        print(f"Portale: {n_el} elementi per trave, {len(DOF_LIBERI)} gdl liberi, "
              f"{n_var} variabili di progetto (E nei nodi)")
        etichette, _ = mode_labels(rif["phi"], build_portale(num_elements=n_el, scala_E=x_rif)["Ka_parts"])
        print("Modi di riferimento (A = assiale, T = torsione, P = flessione nel piano, F = flessione fuori piano):")
        for i, (lab, om) in enumerate(zip(etichette, np.asarray(rif["omega"]))):
            print(f"  {i + 1:3d} {lab:>4s} {om / (2 * np.pi):10.3f} Hz")
        stampa_variabili("\nConfigurazione di riferimento x_rif:", x_rif)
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


def esegui_ottimizzazione(ctx, algoritmo, metodo, verbose=True, bfgs=bfgs_type):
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
    return np.array(matrici)                    # (n_iterazioni + 1) x N_MODI_RIF x M_MODI


#############################################
#   SALVATAGGIO IN FILE CSV
#############################################
def vettore_in_colonne(riga, nome, vettore, n=None, primo=0):
    """Aggiunge alla riga (dizionario) le colonne nome_primo, nome_primo+1, ... con i valori del vettore.
    Se n e' maggiore della lunghezza del vettore, le colonne in piu' restano vuote."""
    valori = np.asarray(vettore).tolist()        # tolist(): numeri Python, scritti con tutte le cifre necessarie
    for k in range(n if n is not None else len(valori)):
        riga[f"{nome}_{k + primo}"] = valori[k] if k < len(valori) else ""
    return riga


def righe_storico(storico, n_x=None, **colonne_iniziali):
    """Storico di un'ottimizzazione (lista di dizionari) -> una riga per iterazione.
    Colonne: it, f, violazione, analisi, gradienti, freq_Hz_1..N, g_1..N, idx_1..N (1 = primo modo di riferimento),
             x_0 ... (0 = nodo 0). colonne_iniziali: colonne fisse messe davanti (es. algoritmo, metodo, n_el)."""
    righe = []
    for d in storico:
        riga = dict(colonne_iniziali, it=int(d["it"]), f=float(d["f"]), violazione=float(d["violazione"]),
                    analisi=int(d["analisi"]), gradienti=int(d["gradienti"]))
        vettore_in_colonne(riga, "freq_Hz", d["freq_Hz"], primo=1)
        vettore_in_colonne(riga, "g", d["g"], primo=1)
        vettore_in_colonne(riga, "idx", d["idx"], primo=1)
        vettore_in_colonne(riga, "x", d["x"], n_x)
        righe.append(riga)
    return righe


def scrivi_csv(nome_file, righe):
    """Scrive una lista di dizionari in un file CSV: prima riga = nomi delle colonne, poi una riga per dizionario."""
    if not righe:
        print("Niente da salvare in", nome_file)
        return
    with open(nome_file, "w", newline="") as file:
        scrittore = csv.DictWriter(file, fieldnames=list(righe[0].keys()))
        scrittore.writeheader()
        scrittore.writerows(righe)
    print("Salvato:", nome_file)






#############################################
#   MAIN
#############################################
def main():
    ctx = prepara() # ctx è il dizionario della configurazione di riferimento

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
    print(f"  max|x - x_rif| = {np.max(np.abs(x - ctx['x_rif'])):.2e}")
    stampa_variabili("  Variabili di progetto:", x, ctx["x_rif"])

    scrivi_csv("storico_portale.csv", righe_storico(storico))

    matrici = matrici_mac_storico(ctx, storico)
    righe = []
    for it, matrice in enumerate(matrici):
        for i, riga_mac in enumerate(matrice):
            righe.append(vettore_in_colonne(dict(it=it, modo_rif=i + 1), "mac", riga_mac, primo=1))
    scrivi_csv("mac_storico_portale.csv", righe)
    
if __name__ == "__main__":
    main()
