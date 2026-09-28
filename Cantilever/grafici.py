"""
Il grafico ha due pannelli:

  (a) SEZIONE 2D dello spazio di progetto: si scelgono due variabili (x_i, x_j), si tengono
      tutte le altre fisse al valore finale e si disegnano le curve di livello della funzione
      obiettivo f. Sopra si disegna il percorso seguito dall'ottimizzatore, proiettato su (x_i, x_j).
      Attenzione: durante l'ottimizzazione cambiano anche le altre 18 variabili, quindi le curve
      di livello sono "esatte" solo per il punto finale; per i punti intermedi sono indicative.

  (b) EVOLUZIONE di tutte le variabili al variare delle iterazioni, con il valore di riferimento
      tratteggiato: mostra il percorso completo nelle 20 dimensioni.
"""

import numpy as np
import matplotlib.pyplot as plt

# Colori (palette categoriale validata; testo e griglia in grigio)
BLU, ARANCIO, VERDE, GIALLO = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
GRIGIO_TESTO, GRIGIO_GRIGLIA = "#52514e", "#e4e3df"


def grafico_spazio_progetto(storico, x0, x_rif, x_fin, valuta, n_el, i=0, j=None, n_griglia=41,
                            nome_file="spazio_progetto.png"):
    """
    storico  : lista di dizionari salvata dall'ottimizzatore (ogni elemento ha la chiave "x")
    x0       : configurazione iniziale
    x_rif    : configurazione di riferimento
    x_fin    : configurazione finale (risultato.x)
    valuta   : funzione x -> (f, g, aux), la stessa usata dall'ottimizzatore
    n_el     : numero di elementi (per separare J e A nei nomi delle variabili)
    i, j     : indici delle due variabili del pannello (a). Default: J del 1o elemento e A del 1o elemento
    n_griglia: numero di punti per lato della griglia delle curve di livello (n_griglia^2 analisi modali)
    """
    if j is None:
        j = n_el                                   # A del primo elemento

    def nome(k):
        """Nome leggibile della variabile k: J_e/J0 oppure A_e/A0."""
        return f"J{k + 1}/J0" if k < n_el else f"A{k - n_el + 1}/A0"

    # Percorso: matrice (n_iterazioni + 1) x n_var, con x0 come primo punto
    # np.vstack impila i vettori uno sotto l'altro (una riga per iterazione)
    percorso = np.vstack([x0] + [d["x"] for d in storico])

    # -------------------------------------------------------------------------
    # Griglia per le curve di livello di f nel piano (x_i, x_j)
    # -------------------------------------------------------------------------
    # estremi della griglia: tutto il percorso + il riferimento, con un margine del 15%
    xi_tutti = np.concatenate([percorso[:, i], [x_rif[i]]])
    xj_tutti = np.concatenate([percorso[:, j], [x_rif[j]]])
    margine_i = 0.15 * (xi_tutti.max() - xi_tutti.min()) + 1e-3
    margine_j = 0.15 * (xj_tutti.max() - xj_tutti.min()) + 1e-3
    asse_i = np.linspace(xi_tutti.min() - margine_i, xi_tutti.max() + margine_i, n_griglia)
    asse_j = np.linspace(xj_tutti.min() - margine_j, xj_tutti.max() + margine_j, n_griglia)

    F = np.zeros((n_griglia, n_griglia))           # F[riga, colonna] = f(x_j[riga], x_i[colonna])
    print(f"Calcolo delle curve di livello: {n_griglia * n_griglia} analisi modali...")
    for a, vj in enumerate(asse_j):                # enumerate da' l'indice (a) e il valore (vj)
        for b, vi in enumerate(asse_i):
            x = np.array(x_fin)                    # copia del punto finale
            x[i], x[j] = vi, vj                    # si cambiano solo le due variabili del grafico
            F[a, b] = valuta(x)[0]

    # -------------------------------------------------------------------------
    # Figura
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

    # (a) curve di livello (in scala logaritmica: f varia di molti ordini di grandezza) + percorso
    livelli = np.linspace(np.log10(F.min() + 1e-16), np.log10(F.max() + 1e-16), 25)
    riemp = ax1.contourf(asse_i, asse_j, np.log10(F + 1e-16), levels=livelli, cmap="Blues_r")
    ax1.contour(asse_i, asse_j, np.log10(F + 1e-16), levels=livelli, colors="white", linewidths=0.4, alpha=0.6)
    fig.colorbar(riemp, ax=ax1, label="log10 f  (sezione con le altre variabili al valore finale)")

    ax1.plot(percorso[:, i], percorso[:, j], "-o", color=ARANCIO, lw=1.8, ms=3.5, label="percorso dell'ottimizzatore")
    ax1.plot(x0[i], x0[j], "s", color=GIALLO, ms=10, mec="black", label="iniziale x0")
    ax1.plot(x_fin[i], x_fin[j], "o", color=VERDE, ms=10, mec="black", label="finale")
    ax1.plot(x_rif[i], x_rif[j], "*", color="white", ms=16, mec="black", label="riferimento")
    ax1.set_xlabel(nome(i))
    ax1.set_ylabel(nome(j))
    ax1.set_title(f"(a) Sezione dello spazio di progetto: {nome(i)} - {nome(j)}")
    ax1.legend(loc="best", fontsize=8, framealpha=0.9)

    # (b) evoluzione di tutte le variabili: J in blu, A in arancio; riferimento tratteggiato
    iterazioni = np.arange(percorso.shape[0])
    for k in range(len(x0)):
        colore = BLU if k < n_el else ARANCIO
        ax2.plot(iterazioni, percorso[:, k], color=colore, lw=1.2, alpha=0.85)
        ax2.axhline(x_rif[k], color=colore, lw=0.8, ls="--", alpha=0.5)
    # voci della legenda (una per gruppo, non 20)
    ax2.plot([], [], color=BLU, label="J_e / J0 (10 elementi)")
    ax2.plot([], [], color=ARANCIO, label="A_e / A0 (10 elementi)")
    ax2.plot([], [], color=GRIGIO_TESTO, ls="--", label="valori di riferimento")
    ax2.set_xscale("symlog", linthresh=10)         # scala lineare fino a 10, poi logaritmica
    ax2.set_xlabel("iterazione")
    ax2.set_ylabel("variabile di progetto (adimensionale)")
    ax2.set_title("(b) Evoluzione delle 20 variabili di progetto")
    ax2.legend(fontsize=8)

    for ax in (ax1, ax2):
        ax.tick_params(colors=GRIGIO_TESTO)
    ax2.grid(color=GRIGIO_GRIGLIA, lw=0.6)
    ax2.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    fig.savefig(nome_file, dpi=150)
    print(f"Grafico salvato in {nome_file}")
    plt.show()                                     # apre la finestra con il grafico
