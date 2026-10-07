import numpy as np

# =============================================================================
# FILE DA LEGGERE (stessa cartella dello script, altrimenti metti il percorso)
# =============================================================================
FILE_UNI = ("risultati_portale_UNI_5_10.npy", "risultati_portale_UNI_20_30.npy")
FILE_PC = ("risultati_portale_personale.npy",)

# Campi presenti nei file (salvati da confronto_portale.parte_3)
CAMPI_RUN = ("algoritmo", "metodo", "n_el", "n_var", "successo", "messaggio", "iterazioni",
             "valutazioni", "gradienti", "analisi_totali", "tempo_totale", "tempo_gradienti",
             "tempo_un_gradiente", "f", "max_g", "errore_x", "x", "x_rif")
CAMPI_ITER = ("it", "x", "f", "g", "violazione", "idx", "freq_Hz", "analisi", "gradienti")

# Dati di main_portale.py che servono a ricostruire x0 (non salvato nei file)
SEME_X0, X0_INIZIALE, DISPERSIONE_X0 = 0, 1.0, 0.30
LIMITE_MIN, LIMITE_MAX = 0.2, 1.5
TRAVI = ("montante sx", "traversa", "montante dx")


def estrai_npy(files, macchina="", verbose=True):
    """
    Legge uno o piu' file .npy prodotti da confronto_portale.py e restituisce una lista di run.

    Ogni run e' un dizionario con:
      - tutti i campi salvati (CAMPI_RUN), piu' 'file' e 'macchina'
      - 'storico'      : la lista originale di dizionari (una voce per iterazione)
      - 'storia'       : lo storico trasformato in array numpy (una riga per iterazione):
            it (n_it,), x (n_it, n_var), f (n_it,), g (n_it, N), violazione (n_it,),
            idx (n_it, N), freq_Hz (n_it, N), analisi (n_it,), gradienti (n_it,)
        piu' grandezze derivate:
            errore_max (n_it,) = max|x - x_rif|      errore_rms (n_it,) = rms(x - x_rif)
            analisi_per_it, gradienti_per_it        = incrementi dei contatori di scipy
            x_rifiutato (n_it,) bool                = True se x non e' cambiato (passo rifiutato)
            cambio_abbinamento (n_it,) bool         = True se idx e' cambiato rispetto all'iterazione prima
      - 'freq_rif_Hz'  : frequenze di riferimento ricostruite da freq_Hz / (1 + g)  (non salvate nei file)
      - 'x0'           : configurazione iniziale ricostruita col seme di main_portale (non salvata nei file)
      - 'nome'         : etichetta breve "algoritmo + metodo, n_el"

    NB: con trust-constr (interior point) storico[0] e' x0 stesso; con SLSQP storico[0] e' gia'
        dopo la prima iterazione.
    """
    if isinstance(files, str):
        files = (files,)
    runs = []
    for nome_file in files:
        dati = np.load(nome_file, allow_pickle=True)
        for r in dati:
            run = {c: r[c] for c in CAMPI_RUN}
            mancanti = set(r.keys()) - set(CAMPI_RUN) - {"storico"}
            for c in mancanti:                     # eventuali campi aggiunti in futuro
                run[c] = r[c]
            run["file"], run["macchina"] = nome_file, macchina
            run["nome"] = f"{r['algoritmo']} + {r['metodo']}, n_el = {r['n_el']}"
            run["storico"] = s = list(r["storico"])

            # --- storico -> array -------------------------------------------------
            storia = {}
            if len(s):
                for c in CAMPI_ITER:
                    storia[c] = np.array([d[c] for d in s])
                xr = np.asarray(r["x_rif"])
                dx = storia["x"] - xr
                storia["errore_max"] = np.max(np.abs(dx), axis=1)
                storia["errore_rms"] = np.sqrt(np.mean(dx ** 2, axis=1))
                storia["analisi_per_it"] = np.diff(storia["analisi"], prepend=0)
                storia["gradienti_per_it"] = np.diff(storia["gradienti"], prepend=0)
                storia["x_rifiutato"] = np.r_[False, np.all(np.diff(storia["x"], axis=0) == 0, axis=1)]
                storia["cambio_abbinamento"] = np.r_[False, np.any(np.diff(storia["idx"], axis=0) != 0, axis=1)]
                # g = (omega - omega_rif)/omega_rif  ->  omega_rif = omega/(1 + g)
                run["freq_rif_Hz"] = np.median(storia["freq_Hz"] / (1.0 + storia["g"]), axis=0)
            else:
                run["freq_rif_Hz"] = None
            run["storia"] = storia

            # --- x0 ricostruito (stesso codice di main_portale.prepara) ------------
            rng = np.random.default_rng(SEME_X0)
            x0 = X0_INIZIALE * rng.uniform(1 - DISPERSIONE_X0, 1 + DISPERSIONE_X0, r["n_var"])
            run["x0"] = np.clip(x0, LIMITE_MIN, LIMITE_MAX)
            runs.append(run)
        if verbose:
            print(f"Letto {nome_file}: {len(dati)} run")
    return runs


def trova(runs, algoritmo, metodo, n_el):
    """algoritmo: 'sqp', 'interior_point (normale)', 'interior_point (damped)'
       metodo:    'ad', 'aggiunto', 'differenze_finite', 'differenze_finite_avanti'"""
    for r in runs:
        if r["algoritmo"] == algoritmo and r["metodo"] == metodo and r["n_el"] == n_el:
            return r
    raise ValueError(f"Run non trovata: {algoritmo}, {metodo}, n_el = {n_el}")


def stampa_riepilogo(runs):
    """Una riga per run con tutti i campi scalari, piu' le analisi modali 'vere'
    (per AD e aggiunto ogni gradiente fa un'analisi modale interna non contata in analisi_totali)."""
    print(f"\n{'macchina':8s} {'algoritmo':25s} {'metodo':25s} {'n_el':>4s} {'n_var':>5s} {'ok':>3s} {'it':>4s} "
          f"{'f,g':>5s} {'grad':>5s} {'analisi':>7s} {'an.vere':>7s} {'t tot[s]':>9s} {'t grad[s]':>9s} "
          f"{'t 1grad[ms]':>11s} {'f fin':>8s} {'max|g|':>8s} {'err max':>8s} {'err rms':>8s} {'rifiut.':>7s}  messaggio")
    for r in runs:
        vere = r["analisi_totali"] + (r["gradienti"] if r["metodo"] in ("ad", "aggiunto") else 0)
        st = r["storia"]
        rms = np.sqrt(np.mean((np.asarray(r["x"]) - np.asarray(r["x_rif"])) ** 2))
        rif = int(st["x_rifiutato"].sum()) if st else 0
        print(f"{r['macchina']:8s} {r['algoritmo']:25s} {r['metodo']:25s} {r['n_el']:4d} {r['n_var']:5d} "
              f"{'si' if r['successo'] else 'no':>3s} {r['iterazioni']:4d} {r['valutazioni']:5d} {r['gradienti']:5d} "
              f"{r['analisi_totali']:7d} {vere:7d} {r['tempo_totale']:9.2f} {r['tempo_gradienti']:9.2f} "
              f"{r['tempo_un_gradiente'] * 1e3:11.2f} {r['f']:8.1e} {r['max_g']:8.1e} {r['errore_x']:8.1e} "
              f"{rms:8.1e} {rif:7d}  {r['messaggio']}")


def stampa_run(r, ogni=20):
    """Dettaglio di una run: variabili finali vs riferimento, frequenze, storia delle iterazioni."""
    print(f"\n===== {r['nome']} ({r['macchina']}) =====")
    print(f"successo = {r['successo']} | {r['messaggio']}")
    print(f"iterazioni {r['iterazioni']} | valutazioni f,g {r['valutazioni']} | gradienti {r['gradienti']} | "
          f"analisi totali {r['analisi_totali']} | tempo {r['tempo_totale']:.2f} s (gradienti {r['tempo_gradienti']:.2f} s)")
    n = r["n_el"]
    for i, nome in enumerate(TRAVI):
        b = slice(i * n, (i + 1) * n + 1)
        print(f"  {nome:12s} x     :", np.round(r["x"][b], 4))
        print(f"  {'':12s} x_rif :", np.round(r["x_rif"][b], 4))
        print(f"  {'':12s} x0    :", np.round(r["x0"][b], 4))
    st = r["storia"]
    if not st:
        return
    print("  freq. rif. [Hz] :", np.round(r["freq_rif_Hz"], 3))
    print("  freq. fin. [Hz] :", np.round(st["freq_Hz"][-1], 3))
    print("  modi abbinati   :", st["idx"][-1], "| cambi di abbinamento:", int(st["cambio_abbinamento"].sum()))
    print(f"\n  {'it':>4s} {'f':>10s} {'max|g|':>9s} {'err max':>9s} {'err rms':>9s} {'analisi':>8s} {'grad':>6s}")
    k_tot = len(st["it"])
    for k in range(k_tot):
        if k < 5 or (k + 1) % ogni == 0 or k >= k_tot - 3:
            print(f"  {st['it'][k]:4d} {st['f'][k]:10.3e} {st['violazione'][k]:9.1e} {st['errore_max'][k]:9.1e} "
                  f"{st['errore_rms'][k]:9.1e} {st['analisi'][k]:8d} {st['gradienti'][k]:6d}")


def estrai_tutto(file_uni=FILE_UNI, file_pc=FILE_PC, verbose=True):
    """Legge tutti i file e restituisce (uni, pc, tutti)."""
    uni = estrai_npy(file_uni, "UNI", verbose)
    pc = estrai_npy(file_pc, "PC", verbose) if file_pc else []
    tutti = uni + pc
    if verbose:
        stampa_riepilogo(tutti)
        print("\nCampi di una run   :", [c for c in tutti[0] if c != "storico"])
        print("Campi di 'storia'  :", list(tutti[0]["storia"].keys()))
        # controllo: per trust-constr il primo punto dello storico deve essere x0
        ip = [r for r in tutti if r["algoritmo"].startswith("interior") and r["storia"]]
        ok = all(np.allclose(r["storia"]["x"][0], r["x0"]) for r in ip)
        print(f"x0 ricostruito coincide con il primo punto delle run interior point: {ok}")
    return uni, pc, tutti


if __name__ == "__main__":
    uni, pc, tutti = estrai_tutto()

    # Esempi d'uso -------------------------------------------------------------
    r = trova(uni, "interior_point (damped)", "ad", 30)
    stampa_run(r)

    # array pronti per i grafici, ad es.:
    #   r["storia"]["f"], r["storia"]["violazione"], r["storia"]["errore_max"], r["storia"]["freq_Hz"]
    #   r["x"], r["x_rif"], r["x0"], r["freq_rif_Hz"]