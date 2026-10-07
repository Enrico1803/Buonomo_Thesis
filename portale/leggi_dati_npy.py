import numpy as np

uni = np.load("confronto_portale_risultatiUNI.npy", allow_pickle=True)
pc = np.load("confronto_portale_risultatipersonale.npy", allow_pickle=True)

print("Chiavi di una run:   ", list(uni[0].keys()))
print("Chiavi di un'iterazione:", list(uni[0]["storico"][0].keys()))
print("\nRun disponibili:")
for r in uni:
    print(f"  {r['algoritmo']:26s} {r['metodo']:26s} n_el = {r['n_el']:2d}  iterazioni = {r['iterazioni']}")

# =============================================================================
# 2) TROVARE UNA RUN
# algoritmo: "sqp", "interior_point (normale)", "interior_point (damped)"
# metodo:    "ad", "aggiunto", "differenze_finite", "differenze_finite_avanti"
# =============================================================================
def trova(risultati, algoritmo, metodo, n_el):
    for r in risultati:
        if r["algoritmo"] == algoritmo and r["metodo"] == metodo and r["n_el"] == n_el:
            return r
    raise ValueError(f"Run non trovata: {algoritmo}, {metodo}, n_el = {n_el}")


# =============================================================================
# 3) CONFRONTO ITERAZIONE PER ITERAZIONE TRA I DUE PC
# =============================================================================
def confronta(algoritmo, metodo, n_el, ogni=20):
    u = trova(uni, algoritmo, metodo, n_el)
    p = trova(pc, algoritmo, metodo, n_el)
    su, sp = u["storico"], p["storico"]

    print(f"\n===== {algoritmo} + {metodo}, n_el = {n_el} =====")
    print(f"UNI: {len(su)} iterazioni | {u['messaggio']}")
    print(f"PC : {len(sp)} iterazioni | {p['messaggio']}")
    print(f"Differenza tra le x_rif dei due PC: {np.max(np.abs(u['x_rif'] - p['x_rif'])):.1e}")

    n = min(len(su), len(sp))
    print(f"\n{'it':>4s} {'f UNI':>11s} {'f PC':>11s} {'|x_UNI-x_PC|':>13s} "
          f"{'err UNI':>9s} {'err PC':>9s}  abbinamento uguale")
    for k in range(n):
        a, b = su[k], sp[k]
        dx = np.max(np.abs(a["x"] - b["x"]))               # distanza tra i due percorsi
        err_u = np.max(np.abs(a["x"] - u["x_rif"]))        # errore di identificazione UNI
        err_p = np.max(np.abs(b["x"] - p["x_rif"]))        # errore di identificazione PC
        stesso = np.array_equal(a["idx"], b["idx"])        # stessi modi abbinati?
        if k < 5 or (k + 1) % ogni == 0 or k >= n - 4:     # stampo solo alcune righe
            print(f"{a['it']:4d} {a['f']:11.3e} {b['f']:11.3e} {dx:13.1e} "
                  f"{err_u:9.1e} {err_p:9.1e}  {stesso}")

    # Variazione di f nelle ultime iterazioni (serve per capire il criterio di arresto)
    for nome, s in (("UNI", su), ("PC", sp)):
        f = np.array([d["f"] for d in s])
        print(f"{nome}: |f_k - f_(k-1)| nelle ultime 6 iterazioni:",
              ", ".join(f"{v:.1e}" for v in np.abs(np.diff(f))[-6:]))
    return su, sp


# =============================================================================
# 4) I DUE CASI CRITICI
# =============================================================================
su_A, sp_A = confronta("sqp", "ad", 10)
su_B, sp_B = confronta("interior_point (normale)", "differenze_finite_avanti", 5)

# Dettaglio del caso B: lo "sblocco" del PC tra le iterazioni 340 e 362
print("\nCaso B, PC, iterazioni 340-362:")
for d in sp_B[339:362]:
    print(f"  it {d['it']:4d}  f = {d['f']:.2e}")
print("Caso B, UNI, ultime iterazioni:")
for d in su_B[-6:]:
    print(f"  it {d['it']:4d}  f = {d['f']:.2e}")