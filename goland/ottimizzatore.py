"""
Problema:
    min   f(x) = (N - sum_i MAC_i) / N
     x
    con   g_i(x) = (omega_i - omega_rif_i) / omega_rif_i = 0     i = 1..N   (frequenze)
          g_m(x) = (m - m_rif) / m_rif = 0                                  (massa)
          x_min <= x <= x_max                                               (limiti)

"""

import time                 # Necessario per misurare il tempo impiegato dal codice
import numpy as np          # Per effettuare calcoli matriciali
from scipy.optimize import minimize, NonlinearConstraint, Bounds, BFGS
# Minimize esegue l'ottimizzazione; Nonlinearconsr definisce un vincolo non lineare; Bounds definisce limiti sulle variabili e BFGS è un'approssimaz dell'Hessiana

# =================================================================================================
# INTERIOR POINT
# =================================================================================================
def ottimizza(valuta, gradiente, x0, limiti, max_iter=200, tol=1e-8, barriera_iniziale=1e-4, verbose=True):
    """
    valuta    : funzione x (f, g, aux)
    gradiente : funzione x (df, dg)
    x0        : configurazione iniziale
    limiti    : (x_min, x_max)
    max_iter  : numero massimo di iterazioni
    tol       : tolleranza
    barriera_iniziale : valore iniziale del parametro di barriera dell'Interior Point
    verbose   : Se True stampa info durante l'ottimizzazione; Se False non lo fa
    """

    # -------------------------------------------------------------------------
    # MEMORIA (cache)
    # scipy chiama separatamente: obiettivo, gradiente dell'obiettivo, vincoli, Jacobiano dei vincoli,
    # spesso nello stesso punto x. Senza memoria ripeteremmo 2 volte l'analisi modale e 2 volte il gradiente.
    # Qui si ricorda l'ultimo x calcolato: se scipy chiede lo stesso punto, si riusa il risultato.
    # -------------------------------------------------------------------------
    memoria = {"x_val": None, "val": None, "x_grad": None, "grad": None}        
    # Creo un dizionario Py in cui salvo: ultimo x per cui ho calcolato valuta(x), risultato di valuta(x), ultimo x per cui ho calcolato gradiente (x), risultato di gradiente(x)
    contatori = {"analisi": 0, "gradienti": 0, "tempo_analisi": 0.0, "tempo_gradienti": 0.0}

    def valuta_con_memoria(x):
        # Questa funzione prende la config x e se non è già stata valutata lo fa. Se è già nella memoria no.
        if memoria["x_val"] is None or not np.array_equal(x, memoria["x_val"]):
            t = time.perf_counter()                       # Misuro quanto ci mette valuta (x)
            memoria["val"] = valuta(x)                    # Effettuo valuta(x)
            memoria["x_val"] = np.array(x)                # Salvo il valore di valuta(x) nella memoria
            contatori["analisi"] += 1                     # Segno che è stata svolta un'analisi nel contatore
            contatori["tempo_analisi"] += time.perf_counter() - t
        return memoria["val"]

    def gradiente_con_memoria(x):
        # Questa funzione prende la config x e ne calcola il gradiente se non è già stato fatto. Se è già nella memoria no.
        if memoria["x_grad"] is None or not np.array_equal(x, memoria["x_grad"]):
            t = time.perf_counter()
            memoria["grad"] = gradiente(x)
            memoria["x_grad"] = np.array(x)
            contatori["gradienti"] += 1
            contatori["tempo_gradienti"] += time.perf_counter() - t
        return memoria["grad"]

    # Le quattro funzioni che servono all'algoritmo di ottimizzazione:
    obiettivo = lambda x: valuta_con_memoria(x)[0]               # f
    grad_obiettivo = lambda x: gradiente_con_memoria(x)[0]       # df/dx
    vincoli = lambda x: valuta_con_memoria(x)[1]                 # g
    jac_vincoli = lambda x: gradiente_con_memoria(x)[1]          # dg/dx

    # -------------------------------------------------------------------------
    # DEFINIZIONE DEL PROBLEMA PER SCIPY
    # NonlinearConstraint(g, basso, alto): impone basso <= g(x) <= alto. Con basso = alto = 0 -> g(x) = 0.
    # Bounds(x_min, x_max): limiti sulle variabili.
    # -------------------------------------------------------------------------
    n_vincoli = len(vincoli(x0))                                                    # Numero di vincoli presenti nel problema
    vincolo = NonlinearConstraint(vincoli, np.zeros(n_vincoli), np.zeros(n_vincoli), # Usando 0 sia come valore min che max impogno che il vincolo debba esser verificato (è un'uguaglianza)
                                  jac=jac_vincoli, hess=BFGS())
    limiti_scipy = Bounds(limiti[0], limiti[1])                 # Questa riga fornisce i limiti inf e sup all'interno di cui la variabile può variare

    # -------------------------------------------------------------------------
    # CALLBACK
    # -------------------------------------------------------------------------
    storico = []                # In storico vengono salvati tutti i risultati dell'ottimizzazione

    def callback(intermediate_result):
        # Questa è una funzione richiamata alla fine di ogni iterazione. Mi permette di salvare il valore di obiettivo e vincoli dell'iterazione corrente
        # it=numero ierazione; x=variabili di progetto; f=funz. obiettivo; g=vincoli; violazione=max.violaz.vincoli; idx=abbinamento modi; freq_hez= valore frequenze; analisi e gradienti=num di analisi e gradienti effettuati
        x = intermediate_result.x
        f, g, aux = valuta_con_memoria(x)
        storico.append(dict(it=intermediate_result.nit, x=np.array(x), f=float(f), g=np.array(g),
                            violazione=float(np.max(np.abs(g))),
                            idx=np.asarray(aux["idx"]),
                            freq_Hz=np.asarray(aux["omega"]) / (2 * np.pi),
                            analisi=contatori["analisi"], gradienti=contatori["gradienti"]))
        if verbose:
            print(f"it {intermediate_result.nit:4d} | f = {float(f):.3e} | max|g| = {np.max(np.abs(g)):.2e} | "
                  f"modi abbinati = {np.asarray(aux['idx'])}")

    # -------------------------------------------------------------------------
    # OTTIMIZZAZIONE VERA E PROPRIA
    # -------------------------------------------------------------------------
    t0 = time.perf_counter()                                            # Cronometro ottimizzazione
    risultato = minimize(obiettivo, x0, method="trust-constr",          # Minimizza obiettivo, partendo da x0, usando trust-constr (interior point)
                         jac=grad_obiettivo, hess=BFGS(),               # Serve per dire alla funzione di usare il gradiente fornito da me e di non calcolarselo da solo
                         constraints=[vincolo], bounds=limiti_scipy,    # Valori di vincoli e limiti sulle variabili
                         callback=callback,                             # Serve per dire di chiamare callback alla fine di ogni iterazione
                         options=dict(maxiter=max_iter,                 # Numero massimo di iterazioni
                                      gtol=tol,                         # Tolleranza sulla condizione di ottimo (gradiente della Lagrangiana)
                                      xtol=tol,                         # Tolleranza sulla variazione di x
                                      # Parametro di barriera: il metodo minimizza f - mu * sum(log(distanza dai limiti))
                                      # e riduce mu a ogni passo.
                                      initial_barrier_parameter=barriera_iniziale,  # Parametro iniziale della barriera dell'Interior Point
                                      initial_barrier_tolerance=barriera_iniziale,
                                      verbose=0))
    contatori["tempo_totale"] = time.perf_counter() - t0

    if verbose:
        print(f"\nAlgoritmo usato: {risultato.method}")
        print(f"Messaggio: {risultato.message}")
        print(f"Iterazioni: {risultato.nit} | valutazioni di f e g richieste da scipy: {contatori['analisi']} | "
              f"gradienti: {contatori['gradienti']}")
        print(f"Tempo: totale {contatori['tempo_totale']:.2f} s, di cui analisi {contatori['tempo_analisi']:.2f} s "
              f"e gradienti {contatori['tempo_gradienti']:.2f} s")

    return risultato, storico, contatori
    # Risultato (sol di ottimo trovata, val finale della f obiett, successo sì o no), Storico (storia di tutte le iterazioni), Contatori (informazioni: numero di analisi, gradienti, tempo,...)

# =================================================================================================
# SQP
# =================================================================================================
def ottimizza_sqp(valuta, gradiente, x0, limiti, max_iter=200, tol=1e-12, verbose=True):
    """
    Stesso problema e stessi argomenti di ottimizza(), ma con SQP
    """

    # -------------------------------------------------------------------------
    # MEMORIA (cache): identica a quella di ottimizza()
    # -------------------------------------------------------------------------
    memoria = {"x_val": None, "val": None, "x_grad": None, "grad": None}
    contatori = {"analisi": 0, "gradienti": 0, "tempo_analisi": 0.0, "tempo_gradienti": 0.0}

    def valuta_con_memoria(x):
        if memoria["x_val"] is None or not np.array_equal(x, memoria["x_val"]):
            t = time.perf_counter()
            memoria["val"] = valuta(x)
            memoria["x_val"] = np.array(x)
            contatori["analisi"] += 1
            contatori["tempo_analisi"] += time.perf_counter() - t
        return memoria["val"]

    def gradiente_con_memoria(x):
        if memoria["x_grad"] is None or not np.array_equal(x, memoria["x_grad"]):
            t = time.perf_counter()
            memoria["grad"] = gradiente(x)
            memoria["x_grad"] = np.array(x)
            contatori["gradienti"] += 1
            contatori["tempo_gradienti"] += time.perf_counter() - t
        return memoria["grad"]

    obiettivo = lambda x: valuta_con_memoria(x)[0]               # f
    grad_obiettivo = lambda x: gradiente_con_memoria(x)[0]       # df/dx
    vincoli = lambda x: valuta_con_memoria(x)[1]                 # g
    jac_vincoli = lambda x: gradiente_con_memoria(x)[1]          # dg/dx

    # -------------------------------------------------------------------------
    # DEFINIZIONE DEL PROBLEMA PER SLSQP
    # I vincoli si scrivono come dizionario: "eq" = uguaglianza, cioe' g(x) = 0
    # ("ineq" sarebbe una disuguaglianza g(x) >= 0).
    # -------------------------------------------------------------------------
    vincolo = {"type": "eq", "fun": vincoli, "jac": jac_vincoli}
    limiti_scipy = Bounds(limiti[0], limiti[1])

    # -------------------------------------------------------------------------
    # CALLBACK: 
    # -------------------------------------------------------------------------
    storico = []

    def callback(xk):
        f, g, aux = valuta_con_memoria(xk)
        it = len(storico) + 1                                   # iterazione corrente (1, 2, 3, ...)
        storico.append(dict(it=it, x=np.array(xk), f=float(f), g=np.array(g),
                            violazione=float(np.max(np.abs(g))),
                            idx=np.asarray(aux["idx"]),
                            freq_Hz=np.asarray(aux["omega"]) / (2 * np.pi),
                            analisi=contatori["analisi"], gradienti=contatori["gradienti"]))
        if verbose:
            print(f"it {it:4d} | f = {float(f):.3e} | max|g| = {np.max(np.abs(g)):.2e} | "
                  f"modi abbinati = {np.asarray(aux['idx'])}")

    # -------------------------------------------------------------------------
    # OTTIMIZZAZIONE
    # -------------------------------------------------------------------------
    t0 = time.perf_counter()
    risultato = minimize(obiettivo, x0, method="SLSQP",
                         jac=grad_obiettivo,
                         constraints=[vincolo], bounds=limiti_scipy,
                         callback=callback,
                         options=dict(maxiter=max_iter,   # numero massimo di iterazioni
                                      ftol=tol,           # tolleranza di arresto su f
                                      disp=False))
    contatori["tempo_totale"] = time.perf_counter() - t0

    if verbose:
        print("\nAlgoritmo usato: SQP")
        print(f"Messaggio: {risultato.message}")
        print(f"Iterazioni: {risultato.nit} | valutazioni di f e g richieste da scipy: {contatori['analisi']} | "
              f"gradienti: {contatori['gradienti']}")
        print(f"Tempo: totale {contatori['tempo_totale']:.2f} s, di cui analisi {contatori['tempo_analisi']:.2f} s "
              f"e gradienti {contatori['tempo_gradienti']:.2f} s")

    return risultato, storico, contatori
