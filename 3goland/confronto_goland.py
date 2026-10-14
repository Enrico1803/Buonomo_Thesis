"""
Confronto tra metodi di gradiente e algoritmi di ottimizzazione sulla Goland wing.

Parte 1: accuratezza e costo dei gradienti (AD, aggiunto, differenze finite centrali e in avanti)
         nel punto iniziale x0 e in un punto casuale. Riferimento: AD.
Parte 2: errore delle differenze finite al variare del passo h
         (troncamento per h grande, cancellazione numerica per h piccolo).
Parte 3: ottimizzazione con ogni combinazione algoritmo (SQP, Interior Point) x gradiente.
"""

import numpy as np

import main_goland as mg
from gradienti_goland import gradiente_df_centrali, gradiente_df_avanti

NUMERI_ELEMENTI = (10, 20, 30)
CONFIGURAZIONI = (("sqp", None),
                  ("interior_point", "normale"),
                  ("interior_point", "damped"))
METODI = ("ad", "aggiunto", "differenze_finite", "differenze_finite_avanti")
RIPETIZIONI_TEMPO = 5                        # Numero di chiamate per la mediana del tempo dei gradienti
PASSI_H = 10.0 ** np.arange(-1, -12, -1)     # Quantità del passo per studiare le diff finite
SEME = 0                                     # Seme per il punto casuale della parte 1


def parte_1(ctx):
    rng = np.random.default_rng(SEME)
    x_casuale = rng.uniform(0.7, 1.3, mg.n_var)
    for titolo, x in (("x0", ctx["x0"]), ("punto casuale (seme %d)" % SEME, x_casuale)):
        print(f"\n--- Gradienti in {titolo} (tempo = mediana su {RIPETIZIONI_TEMPO} chiamate) ---")
        print(f"  {'metodo':25s} {'err df':>9s} {'err dg':>9s} {'tempo [ms]':>11s} {'analisi':>8s}")
        for nome, r in mg.verifica_gradienti(ctx, x, ripetizioni=RIPETIZIONI_TEMPO).items():
            print(f"  {nome:25s} {r['err_f']:9.1e} {r['err_g']:9.1e} {r['tempo'] * 1e3:11.2f} {r['analisi']:8d}")
    print("  (analisi = analisi modali fatte tramite valuta(); AD e aggiunto ne fanno 1 internamente)")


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
    print(f"  (nelle ottimizzazioni si usa h = H_DF = {mg.H_DF:.0e})")


def parte_3(ctx):
    print("\n--- Ottimizzazioni ---")
    risultati = []
    for algoritmo, bfgs in CONFIGURAZIONI:
        for metodo in METODI:
            nome = algoritmo if bfgs is None else f"{algoritmo} ({bfgs})"
            print(f"  {nome} + {metodo} ...", flush=True)
            risultato, storico, contatori = mg.esegui_ottimizzazione(ctx, algoritmo, metodo, verbose=False,
                                                                     bfgs=bfgs or "damped")
            f, g, _ = ctx["valuta"](risultato.x)
            risultati.append(dict(
                algoritmo=nome, n_el=mg.n_el, metodo=metodo, successo=bool(risultato.success),
                messaggio=str(risultato.message), iterazioni=int(risultato.nit),
                valutazioni=contatori["analisi"], gradienti=contatori["gradienti"],
                analisi_totali=contatori["analisi_totali"],
                tempo_totale=contatori["tempo_totale"], tempo_gradienti=contatori["tempo_gradienti"],
                f=f, max_g=float(np.max(np.abs(g))),
                errore_x=float(np.max(np.abs(risultato.x - ctx["x_rif"]))),
                x=np.array(risultato.x), storico=storico))

    print(f"\n  {'algoritmo':26s} {'gradiente':25s} {'ok':>3s} {'it':>4s} {'f,g':>5s} {'grad':>5s} "
          f"{'analisi':>8s} {'t tot[s]':>9s} {'t grad[s]':>10s} {'f finale':>9s} {'max|g|':>8s} {'max|x-xrif|':>11s}")
    for r in risultati:
        print(f"  {r['algoritmo']:26s} {r['metodo']:25s} {'si' if r['successo'] else 'no':>3s} "
              f"{r['iterazioni']:4d} {r['valutazioni']:5d} {r['gradienti']:5d} {r['analisi_totali']:8d} "
              f"{r['tempo_totale']:9.2f} {r['tempo_gradienti']:10.2f} {r['f']:9.1e} {r['max_g']:8.1e} "
              f"{r['errore_x']:11.1e}")
    print("\n  Legenda: it = iterazioni; f,g = valutazioni di f e g richieste da scipy; grad = gradienti calcolati;")
    print("           analisi = analisi modali totali tramite valuta() (comprese quelle delle differenze finite)")
    for r in risultati:
        if not r["successo"]:
            print(f"  {r['algoritmo']} + {r['metodo']}: {r['messaggio']}")
    return risultati


def main():
    print(f"Mode tracking con abbinamento unico: {mg.ABBINAMENTO_UNICO}")
    tutti = []
    for n in NUMERI_ELEMENTI:
        print(f"\n{'=' * 80}\n  NUMERO DI ELEMENTI = {n}\n{'=' * 80}")
        mg.imposta_numero_elementi(n)
        ctx = mg.prepara()
        parte_1(ctx)
        parte_2(ctx)
        tutti += parte_3(ctx)
    np.save("confronto_goland_risultati.npy", tutti, allow_pickle=True)

if __name__ == "__main__":
    main()
