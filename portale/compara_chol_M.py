"""
Confronto CHOLESKY_UNA_VOLTA = True / False sul portale (SHM).

Stesso problema, stesso x0, stesso algoritmo e stesso gradiente: cambia solo se Cholesky di M
(e L^-1) si calcola una volta in prepara() o a ogni analisi modale.
Confronta tempi (totale, gradienti, per analisi) e risultati (f, g, x finale, iterazioni).

Richiede main_portale.py con il flag CHOLESKY_UNA_VOLTA.
"""

import time

import jax
import numpy as np

import main_portale as mp
from confronto_portale import imposta_numero_elementi

N_EL = 10                                    # elementi per trave
ALGORITMO = "interior_point"
METODO = "differenze_finite"                # differenze finite centrali
BFGS = "damped"
CASI = (False, True)                        # valori di CHOLESKY_UNA_VOLTA da confrontare


def esegui_caso(cholesky_una_volta):
    mp.CHOLESKY = cholesky_una_volta
    imposta_numero_elementi(N_EL)           # ricrea le funzioni jit: nessuna compilazione condivisa tra i casi
    ctx = mp.prepara(verbose=False)

    # Riscaldamento: la compilazione JIT avviene qui e non entra nei tempi dell'ottimizzazione
    ctx["valuta"](ctx["x0"])
    ctx["gradienti"][METODO](ctx["x0"])

    # Tempo medio di UNA analisi modale (valuta) in x0
    n_rip = 50
    t = time.perf_counter()
    for _ in range(n_rip):
        ctx["valuta"](ctx["x0"])
    t_analisi = (time.perf_counter() - t) / n_rip

    df0, dg0 = ctx["gradienti"][METODO](ctx["x0"])

    risultato, storico, contatori = mp.esegui_ottimizzazione(ctx, ALGORITMO, METODO, verbose=False, bfgs=BFGS)
    f, g, aux = ctx["valuta"](risultato.x)
    return dict(ctx=ctx, risultato=risultato, storico=storico, contatori=contatori,
                t_analisi=t_analisi, df0=df0, dg0=dg0, f=f, g=g, aux=aux,
                errore_x=float(np.max(np.abs(risultato.x - ctx["x_rif"]))))


def main():
    print(f"Portale: {N_EL} elementi per trave | {ALGORITMO} ({BFGS}) + {METODO} | "
          f"H_DF = {mp.H_DF:.0e}, MAX_ITER = {mp.MAX_ITER}")
    r = {}
    for caso in CASI:
        print(f"\nCHOLESKY_UNA_VOLTA = {caso} ...", flush=True)
        r[caso] = esegui_caso(caso)

    # -------------------------------------------------------------------------
    # TEMPI
    # -------------------------------------------------------------------------
    print(f"\n{'':32s}" + "".join(f"{'Chol. ' + ('1 volta' if c else 'ogni analisi'):>22s}" for c in CASI))
    righe = [
        ("successo", lambda d: "si" if d["risultato"].success else "no"),
        ("iterazioni", lambda d: d["risultato"].nit),
        ("valutazioni f,g (scipy)", lambda d: d["contatori"]["analisi"]),
        ("gradienti", lambda d: d["contatori"]["gradienti"]),
        ("analisi modali totali", lambda d: d["contatori"]["analisi_totali"]),
        ("tempo 1 analisi [ms]", lambda d: f"{d['t_analisi'] * 1e3:.3f}"),
        ("tempo totale [s]", lambda d: f"{d['contatori']['tempo_totale']:.2f}"),
        ("  di cui gradienti [s]", lambda d: f"{d['contatori']['tempo_gradienti']:.2f}"),
        ("  di cui analisi f,g [s]", lambda d: f"{d['contatori']['tempo_analisi']:.2f}"),
        ("f finale", lambda d: f"{d['f']:.3e}"),
        ("max|g| finale", lambda d: f"{np.max(np.abs(d['g'])):.2e}"),
        ("max|x - x_rif|", lambda d: f"{d['errore_x']:.2e}"),
    ]
    for nome, fun in righe:
        print(f"  {nome:30s}" + "".join(f"{str(fun(r[c])):>22s}" for c in CASI))

    a, b = r[CASI[0]], r[CASI[1]]
    t_a, t_b = a["contatori"]["tempo_totale"], b["contatori"]["tempo_totale"]
    print(f"\n  Rapporto tempi totali ({CASI[0]} / {CASI[1]}): {t_a / t_b:.2f}")
    print(f"  Rapporto tempi per analisi ({CASI[0]} / {CASI[1]}): {a['t_analisi'] / b['t_analisi']:.2f}")

    # -------------------------------------------------------------------------
    # RISULTATI: stessi numeri?
    # -------------------------------------------------------------------------
    print("\nDifferenze tra i due casi:")
    print(f"  gradiente in x0 : max|df| = {np.max(np.abs(a['df0'] - b['df0'])):.1e}, "
          f"max|dg| = {np.max(np.abs(a['dg0'] - b['dg0'])):.1e}")
    print(f"  x finale        : max|x_a - x_b| = {np.max(np.abs(a['risultato'].x - b['risultato'].x)):.1e}")
    print(f"  f finale        : |f_a - f_b| = {abs(a['f'] - b['f']):.1e}")
    print(f"  frequenze [Hz]  : max diff = "
          f"{np.max(np.abs(np.asarray(a['aux']['omega']) - np.asarray(b['aux']['omega']))) / (2 * np.pi):.1e}")
    n_comuni = min(len(a["storico"]), len(b["storico"]))
    if n_comuni:
        dx = [np.max(np.abs(a["storico"][k]["x"] - b["storico"][k]["x"])) for k in range(n_comuni)]
        k_div = next((k for k, d in enumerate(dx) if d > 1e-8), None)
        print(f"  traiettoria     : max|x_a - x_b| sulle prime {n_comuni} iterazioni = {max(dx):.1e}"
              + ("" if k_div is None else f" (prima differenza > 1e-8 all'iterazione {a['storico'][k_div]['it']})"))
    for c in CASI:
        if not r[c]["risultato"].success:
            print(f"  CHOLESKY_UNA_VOLTA = {c}: {r[c]['risultato'].message}")

    mp.stampa_variabili("\nVariabili finali (Cholesky 1 volta) e riferimento:", r[True]["risultato"].x, r[True]["ctx"]["x_rif"])

    np.save("confronto_cholesky_risultati.npy",
            {c: dict(x=np.array(r[c]["risultato"].x), storico=r[c]["storico"], contatori=r[c]["contatori"],
                     t_analisi=r[c]["t_analisi"], f=r[c]["f"], g=r[c]["g"], errore_x=r[c]["errore_x"])
             for c in CASI}, allow_pickle=True)


if __name__ == "__main__":
    main()