"""
Confronto tra metodi di gradiente e algoritmi di ottimizzazione sul portale (SHM).

Parte 1: accuratezza e costo dei gradienti (AD, aggiunto, differenze finite centrali e in avanti)
         nel punto iniziale x0 e in un punto casuale. Riferimento: AD.
Parte 2: errore delle differenze finite al variare del passo h
         (troncamento per h grande, cancellazione numerica per h piccolo).
Parte 3: ottimizzazione con ogni combinazione algoritmo (SQP, Interior Point con BFGS normale e damped) x gradiente.
Riepilogo finale: le stesse combinazioni messe a confronto al variare del numero di elementi.

Tutti i dati del problema (danni di riferimento, x0, modi, limiti, tolleranze, H_DF, ...) sono quelli
di main_portale.py: questo file cambia solo il numero di elementi per trave e lancia le prove.
"""

import jax
import numpy as np

import main_portale as mp
from gradienti_goland import gradiente_df_centrali, gradiente_df_avanti

NUMERI_ELEMENTI = (5, 10)               # Numero di elementi PER TRAVE (il portale ne ha 3 n_el in totale)
CONFIGURAZIONI = (("sqp", None),
                  ("interior_point", "normale"),
                  ("interior_point", "damped"))
METODI = ("ad", "aggiunto", "differenze_finite", "differenze_finite_avanti")
RIPETIZIONI_TEMPO = 5                        # Numero di chiamate per la mediana del tempo dei gradienti
PASSI_H = 10.0 ** np.arange(-1, -12, -1)     # Quantità del passo per studiare le diff finite
SEME = 0                                     # Seme per il punto casuale della parte 1


def imposta_numero_elementi(n):
    """
    Cambia il numero di elementi per trave in main_portale e aggiorna tutto cio' che ne dipende.
    Da chiamare PRIMA di mp.prepara(). (Equivalente di imposta_numero_elementi() di main_goland,
    scritta qui per non modificare main_portale.py.)
    """
    mp.n_el = int(n)
    mp.n_nodi = 3 * mp.n_el + 1
    mp.n_gdl_tot = mp.n_nodi * mp.n_gdl_nodo
    mp.DOF_LIBERI = np.arange(mp.n_gdl_nodo, mp.n_gdl_tot - mp.n_gdl_nodo)     # basi incastrate
    mp.n_var = mp.n_nodi                                                       # un fattore di E per nodo
    mp.calcola_matrici_jit = jax.jit(mp.calcola_matrici)
    mp.derivate_matrici_jax = jax.jit(jax.jacfwd(mp.calcola_matrici))


def parte_1(ctx):
    rng = np.random.default_rng(SEME)
    x_casuale = np.clip(rng.uniform(0.7, 1.3, mp.n_var), mp.LIMITE_MIN, mp.LIMITE_MAX)
    tempi = {}
    for titolo, x in (("x0", ctx["x0"]), ("punto casuale (seme %d)" % SEME, x_casuale)):
        print(f"\n--- Gradienti in {titolo} (tempo = mediana su {RIPETIZIONI_TEMPO} chiamate) ---")
        print(f"  {'metodo':25s} {'err df':>9s} {'err dg':>9s} {'tempo [ms]':>11s} {'analisi':>8s}")
        for nome, r in mp.verifica_gradienti(ctx, x, ripetizioni=RIPETIZIONI_TEMPO).items():
            print(f"  {nome:25s} {r['err_f']:9.1e} {r['err_g']:9.1e} {r['tempo'] * 1e3:11.2f} {r['analisi']:8d}")
            if titolo == "x0":
                tempi[nome] = r["tempo"]
    print("  (analisi = analisi modali fatte tramite valuta(); AD e aggiunto ne fanno 1 internamente)")
    return tempi


def parte_2(ctx):
    x0 = ctx["x0"]
    df_ad, dg_ad = ctx["gradienti"]["ad"](x0)
    print("\n--- Errore relativo delle differenze finite al variare del passo h (in x0, rif. AD) ---")
    print(f"  {'h':>8s} | {'centrali df':>12s} {'centrali dg':>12s} | {'avanti df':>12s} {'avanti dg':>12s}")
    for h in PASSI_H:
        riga = f"  {h:8.0e} |"
        for funzione in (gradiente_df_centrali, gradiente_df_avanti):
            df, dg = funzione(ctx["valuta"], x0, h)
            err_f = np.linalg.norm(df - df_ad) / np.linalg.norm(df_ad)
            err_g = np.linalg.norm(dg - dg_ad) / np.linalg.norm(dg_ad)
            riga += f" {err_f:12.1e} {err_g:12.1e} |"
        print(riga)
    print(f"  (nelle ottimizzazioni si usa h = H_DF = {mp.H_DF:.0e})")


def parte_3(ctx, tempi_gradienti):
    print("\n--- Ottimizzazioni ---")
    risultati = []
    for algoritmo, bfgs in CONFIGURAZIONI:
        for metodo in METODI:
            nome = algoritmo if bfgs is None else f"{algoritmo} ({bfgs})"
            print(f"  {nome} + {metodo} ...", flush=True)
            risultato, storico, contatori = mp.esegui_ottimizzazione(ctx, algoritmo, metodo, verbose=False,
                                                                     bfgs=bfgs or "damped")
            f, g, _ = ctx["valuta"](risultato.x)
            risultati.append(dict(
                algoritmo=nome, n_el=mp.n_el, n_var=mp.n_var, metodo=metodo, successo=bool(risultato.success),
                messaggio=str(risultato.message), iterazioni=int(risultato.nit),
                valutazioni=contatori["analisi"], gradienti=contatori["gradienti"],
                analisi_totali=contatori["analisi_totali"],
                tempo_totale=contatori["tempo_totale"], tempo_gradienti=contatori["tempo_gradienti"],
                tempo_un_gradiente=tempi_gradienti[metodo],
                f=f, max_g=float(np.max(np.abs(g))),
                errore_x=float(np.max(np.abs(risultato.x - ctx["x_rif"]))),
                x=np.array(risultato.x), x_rif=np.array(ctx["x_rif"]), storico=storico))

    print(f"\n  {'algoritmo':26s} {'gradiente':25s} {'ok':>3s} {'it':>4s} {'f,g':>5s} {'grad':>5s} "
          f"{'analisi':>8s} {'t tot[s]':>9s} {'t grad[s]':>10s} {'f finale':>9s} {'max|g|':>8s} {'max|x-xrif|':>11s}")
    for r in risultati:
        print(f"  {r['algoritmo']:26s} {r['metodo']:25s} {'si' if r['successo'] else 'no':>3s} "
              f"{r['iterazioni']:4d} {r['valutazioni']:5d} {r['gradienti']:5d} {r['analisi_totali']:8d} "
              f"{r['tempo_totale']:9.2f} {r['tempo_gradienti']:10.2f} {r['f']:9.1e} {r['max_g']:8.1e} "
              f"{r['errore_x']:11.1e}")
    print("\n  Legenda: it = iterazioni; f,g = valutazioni di f e g richieste da scipy; grad = gradienti calcolati;")
    print("           analisi = analisi modali totali tramite valuta() (comprese quelle delle differenze finite);")
    print("           max|x-xrif| = errore massimo nell'identificazione del danno (fattori di scala di E nodali)")
    for r in risultati:
        if not r["successo"]:
            print(f"  {r['algoritmo']} + {r['metodo']}: {r['messaggio']}")
    return risultati


def riepilogo(tutti):
    """Stesse combinazioni algoritmo x gradiente messe una sotto l'altra al variare del numero di elementi."""
    print(f"\n{'=' * 80}\n  RIEPILOGO AL VARIARE DEL NUMERO DI ELEMENTI\n{'=' * 80}")
    print(f"  {'algoritmo':26s} {'gradiente':25s} {'n_el':>4s} {'n_var':>5s} {'ok':>3s} {'it':>4s} "
          f"{'t 1 grad[ms]':>12s} {'t tot[s]':>9s} {'f finale':>9s} {'max|g|':>8s} {'max|x-xrif|':>11s}")
    for algoritmo, bfgs in CONFIGURAZIONI:
        nome = algoritmo if bfgs is None else f"{algoritmo} ({bfgs})"
        for metodo in METODI:
            for r in (r for r in tutti if r["algoritmo"] == nome and r["metodo"] == metodo):
                print(f"  {r['algoritmo']:26s} {r['metodo']:25s} {r['n_el']:4d} {r['n_var']:5d} "
                      f"{'si' if r['successo'] else 'no':>3s} {r['iterazioni']:4d} "
                      f"{r['tempo_un_gradiente'] * 1e3:12.2f} {r['tempo_totale']:9.2f} {r['f']:9.1e} "
                      f"{r['max_g']:8.1e} {r['errore_x']:11.1e}")
        print()
    print("  (n_el = elementi per trave; n_var = 3 n_el + 1; t 1 grad = mediana del tempo di UN gradiente in x0)")

def salva_csv(tutti):
    """
    confronto_portale_risultati.csv : una riga per ottimizzazione (dati finali, x finale x_0... e x_rif_0...)
    confronto_portale_storico.csv   : una riga per ogni iterazione di ogni ottimizzazione
    Con numeri di elementi diversi le x hanno lunghezze diverse: le colonne in piu' restano vuote.
    """
    n_x = max(r["n_var"] for r in tutti)
    righe = []
    for r in tutti:
        riga = {c: v for c, v in r.items() if c not in ("x", "x_rif", "storico")}
        mp.vettore_in_colonne(riga, "x", r["x"], n_x)
        mp.vettore_in_colonne(riga, "x_rif", r["x_rif"], n_x)
        righe.append(riga)
    mp.scrivi_csv("confronto_portale_risultati.csv", righe)

    righe = []
    for r in tutti:
        righe += mp.righe_storico(r["storico"], n_x, algoritmo=r["algoritmo"], metodo=r["metodo"], n_el=r["n_el"])
    mp.scrivi_csv("confronto_portale_storico.csv", righe)


def main():
    print(f"Mode tracking con abbinamento unico: {mp.ABBINAMENTO_UNICO}")
    tutti = []
    for n in NUMERI_ELEMENTI:
        print(f"\n{'=' * 80}\n  NUMERO DI ELEMENTI PER TRAVE = {n}\n{'=' * 80}")
        imposta_numero_elementi(n)
        ctx = mp.prepara()
        tempi = parte_1(ctx)
        parte_2(ctx)
        tutti += parte_3(ctx, tempi)
    riepilogo(tutti)
    salva_csv(tutti)

if __name__ == "__main__":
    main()
