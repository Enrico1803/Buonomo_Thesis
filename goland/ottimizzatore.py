"""
Problema:
    min   f(x) = (N - sum_i MAC_i) / N
     x
    con   g_i(x) = (omega_i - omega_rif_i) / omega_rif_i = 0     i = 1..N   (frequenze, eq. 3)
          g_m(x) = (m - m_rif) / m_rif = 0                                  (massa, eq. 6)
          x_min <= x <= x_max                                               (limiti)

"""

import time
import numpy as np
from scipy.optimize import minimize, NonlinearConstraint, Bounds, BFGS


def ottimizza(valuta, gradiente, x0, limiti, max_iter=200, tol=1e-8, barriera_iniziale=1e-4, verbose=True):
    """
    valuta    : funzione x (f = obiettivo (numero), g = vincoli (vettore), aux = dizionario)
    gradiente : funzione x (df = gradiente di f, dg = Jacobiano dei vincoli)
    x0        : configurazione iniziale
    limiti    : (x_min, x_max)
    max_iter  : numero massimo di iterazioni
    tol       : tolleranza di convergenza
    barriera_iniziale : valore iniziale del parametro di barriera dell'Interior Point (vedi sotto)

    Restituisce il risultato di scipy (risultato.x = design ottimo) e lo storico delle iterazioni.
    """

    # -------------------------------------------------------------------------
    # MEMORIA (cache)
    # scipy chiama separatamente: obiettivo, gradiente dell'obiettivo, vincoli, Jacobiano dei vincoli,
    # spesso nello stesso punto x. Senza memoria ripeteremmo 2 volte l'analisi modale e 2 volte il gradiente.
    # Qui si ricorda l'ultimo x calcolato: se scipy chiede lo stesso punto, si riusa il risultato.
    # -------------------------------------------------------------------------
    memoria = {"x_val": None, "val": None, "x_grad": None, "grad": None}
    contatori = {"analisi": 0, "gradienti": 0, "tempo_analisi": 0.0, "tempo_gradienti": 0.0}

    def valuta_con_memoria(x):
        # np.array_equal controlla se due array sono identici
        if memoria["x_val"] is None or not np.array_equal(x, memoria["x_val"]):
            t = time.perf_counter()                       # tempo attuale (per misurare i tempi di calcolo)
            memoria["val"] = valuta(x)
            memoria["x_val"] = np.array(x)                # np.array(x) crea una COPIA di x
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

    # Le quattro funzioni che scipy vuole, ciascuna estrae il pezzo giusto dalla memoria.
    # "lambda x: ..." e' una funzione scritta su una riga: prende x e restituisce l'espressione dopo i ":"
    obiettivo = lambda x: valuta_con_memoria(x)[0]               # f
    grad_obiettivo = lambda x: gradiente_con_memoria(x)[0]       # df/dx
    vincoli = lambda x: valuta_con_memoria(x)[1]                 # g
    jac_vincoli = lambda x: gradiente_con_memoria(x)[1]          # dg/dx

    # -------------------------------------------------------------------------
    # DEFINIZIONE DEL PROBLEMA PER SCIPY
    # NonlinearConstraint(g, basso, alto): impone basso <= g(x) <= alto. Con basso = alto = 0 -> g(x) = 0.
    # Bounds(x_min, x_max): limiti sulle variabili.
    # -------------------------------------------------------------------------
    n_vincoli = len(vincoli(x0))
    vincolo = NonlinearConstraint(vincoli, np.zeros(n_vincoli), np.zeros(n_vincoli),
                                  jac=jac_vincoli, hess=BFGS())
    limiti_scipy = Bounds(limiti[0], limiti[1])

    # -------------------------------------------------------------------------
    # CALLBACK: scipy la chiama alla fine di ogni iterazione
    # -------------------------------------------------------------------------
    storico = []

    def callback(intermediate_result):
        # intermediate_result contiene lo stato dell'iterazione: .x, .fun, .nit, .constr_violation, ...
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
    # OTTIMIZZAZIONE
    # -------------------------------------------------------------------------
    t0 = time.perf_counter()
    risultato = minimize(obiettivo, x0, method="trust-constr",
                         jac=grad_obiettivo, hess=BFGS(),
                         constraints=[vincolo], bounds=limiti_scipy,
                         callback=callback,
                         options=dict(maxiter=max_iter,   # numero massimo di iterazioni
                                      gtol=tol,           # tolleranza sulla condizione di ottimo (gradiente della Lagrangiana)
                                      xtol=tol,           # tolleranza sulla variazione di x
                                      # Parametro di barriera: il metodo minimizza f - mu * sum(log(distanza dai limiti))
                                      # e riduce mu a ogni passo. Il valore di default di scipy (0.1) e' troppo
                                      # grande rispetto alla nostra f (che parte da ~5e-3): la barriera domina
                                      # e la convergenza diventa lentissima. Deve essere piccolo rispetto a f.
                                      initial_barrier_parameter=barriera_iniziale,
                                      initial_barrier_tolerance=barriera_iniziale,
                                      verbose=0))
    contatori["tempo_totale"] = time.perf_counter() - t0

    if verbose:
        print(f"\nAlgoritmo usato da scipy: {risultato.method}")
        print(f"Messaggio: {risultato.message}")
        print(f"Iterazioni: {risultato.nit} | valutazioni di f e g richieste da scipy: {contatori['analisi']} | "
              f"gradienti: {contatori['gradienti']}")
        print(f"Tempo: totale {contatori['tempo_totale']:.2f} s, di cui analisi {contatori['tempo_analisi']:.2f} s "
              f"e gradienti {contatori['tempo_gradienti']:.2f} s")

    return risultato, storico, contatori


# =================================================================================================
# SQP (Sequential Quadratic Programming) - scipy SLSQP
# =================================================================================================
def ottimizza_sqp(valuta, gradiente, x0, limiti, max_iter=200, tol=1e-12, verbose=True):
    """
    Stesso problema e stessi argomenti di ottimizza(), ma con l'algoritmo SQP di scipy (method="SLSQP").

    Come funziona SQP: a ogni iterazione si costruisce un sottoproblema "facile" attorno al punto corrente
        - approssimazione QUADRATICA della Lagrangiana L = f - sum(mu_i * g_i)
          (la matrice delle derivate seconde si approssima con BFGS, come nell'Interior Point)
        - vincoli LINEARIZZATI:  g(x) + dg/dx * dx = 0,  x_min <= x + dx <= x_max
      si risolve il sottoproblema (programmazione quadratica) per trovare la direzione dx,
      e si fa un passo lungo dx (ricerca lineare su una funzione di merito che combina f e vincoli).
    I limiti sulle variabili sono gestiti direttamente, senza barriera.

    tol : tolleranza di arresto di SLSQP ("ftol"): l'algoritmo si ferma quando la variazione di f
          tra due iterazioni e' minore di tol. Deve essere piccola RISPETTO A f: la nostra f parte da
          ~1e-2 e all'ottimo vale ~0, quindi con tol = 1e-8 si fermerebbe troppo presto.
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
    # CALLBACK: per SLSQP scipy passa solo il punto corrente xk,
    # quindi il numero di iterazione lo contiamo noi.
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
                                      ftol=tol,           # tolleranza di arresto su f (vedi docstring)
                                      disp=False))
    contatori["tempo_totale"] = time.perf_counter() - t0

    if verbose:
        print("\nAlgoritmo usato da scipy: SLSQP (SQP)")
        print(f"Messaggio: {risultato.message}")
        print(f"Iterazioni: {risultato.nit} | valutazioni di f e g richieste da scipy: {contatori['analisi']} | "
              f"gradienti: {contatori['gradienti']}")
        print(f"Tempo: totale {contatori['tempo_totale']:.2f} s, di cui analisi {contatori['tempo_analisi']:.2f} s "
              f"e gradienti {contatori['tempo_gradienti']:.2f} s")

    return risultato, storico, contatori
