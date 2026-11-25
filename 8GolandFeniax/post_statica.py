"""
POST-PROCESSING DELLA STATICA (ala di Goland come trave a sbalzo)

Questa funzione legge i risultati salvati da FENIAX in risultati_forza e risultati_coppia
e produce due figure (statica_forza.png, statica_coppia.png) e una tabella a schermo.

Ogni grandezza di FENIAX viene confrontata con tre riferimenti:

    1) TEORIA (trave di Eulero-Bernoulli / torsione di De Saint Venant), formule chiuse:
           forza  P:   w(y)   = P y^2 (3L - y) / (6 EI)        spostamento verticale
                       th_x(y) = P y (2L - y) / (2 EI)         rotazione di flessione (= dw/dy)
                       T(y)   = P                               taglio
                       M(y)   = P (L - y)                       momento flettente
           coppia C:   th_y(y) = C y / GJ                      rotazione di torsione
                       Mt(y)  = C                               momento torcente

    2) FE LINEARE CON TUTTI I MODI:  u = Ka^-1 F  (stesso modello discreto, nessuna approssimazione modale).
       Con elementi di Hermite e un carico in un nodo coincide con la teoria nei nodi (a meno degli arrotondamenti).

    3) FE LINEARE CON N MODI:  u = sum_i phi_i (phi_i^T F) / omega_i^2  con gli stessi N modi usati da FENIAX.
       E' la soluzione che FENIAX dovrebbe dare se il problema fosse lineare.

Come leggere i confronti:
    - FENIAX  ~= FE lineare N modi  -> FENIAX risolve correttamente il problema (per carichi piccoli la non linearita'
                                       geometrica e' trascurabile).
    - FE lineare N modi != teoria   -> errore di TRONCAMENTO MODALE (servono piu' modi), non e' un errore di FENIAX.
    - FENIAX != FE lineare N modi   -> c'e' qualcosa che non va (nodo/componente del carico, segni, solutore...)
                                       oppure il carico e' cosi' grande da rendere importante la non linearita'.

Nota sulle forze interne (X2): gli spostamenti convergono in fretta con il numero di modi (i contributi vanno come
1/omega_i^2), le forze interne molto piu' lentamente, soprattutto vicino a un carico concentrato. Con 80 modi su 240
il taglio vicino alla punta sbaglia di qualche decina di %, con tutti i 240 modi e' esattamente 1000 N.
"""

import pathlib
import numpy as np
import yaml
import matplotlib.pyplot as plt

# -----------------------------------------------------------------------------
# DATI (devono essere gli stessi di goland_fem.py)
# -----------------------------------------------------------------------------
CARTELLA_FEM = pathlib.Path("./FEM_goland")
CASO_FORZA = pathlib.Path("./risultati_forza")
CASO_COPPIA = pathlib.Path("./risultati_coppia")

EI, GJ, L = 9.77e6, 0.99e6, 6.096
CORDA, X_EA = 1.8288, 0.33           # Questi 3 valori servono solo per disegnare la sezione nel caso della coppia

# Colori: ogni "fonte" ha sempre lo stesso colore e anche uno stile di linea/marker diverso
STILE = {
    "feniax":   dict(color="#2a78d6", lw=2.0, marker="o", ms=4, label="FENIAX"),
    "teoria":   dict(color="#eb6834", lw=2.0, ls="--", label="Teoria (formule chiuse)"),
    "fe_tutti": dict(color="#1baf7a", lw=0, marker="s", ms=5, mfc="none", mew=1.2, label="FE lineare, tutti i modi (Ka⁻¹F)"),
    "fe_N":     dict(color="#6250d6", lw=0, marker="x", ms=6, mew=1.2, label="FE lineare, stessi N modi di FENIAX"),
}
GRIGIO = "#9a9890"


# -----------------------------------------------------------------------------
# LETTURA DEI RISULTATI
# -----------------------------------------------------------------------------
def leggi_griglia():
    """
    np.loadtxt serve per leggere un file di testo a colonne.
    usecols=(0, 1, 2) serve per prendere solo x,y e z

    Output: coordinate iniziale dei nodi (lette dal file structuralGrid)
            1 riga per nodo ed 1 colonna per ogni coordinata (x,y e z)
    """
    return np.loadtxt(CARTELLA_FEM / "structuralGrid", usecols=(0, 1, 2))


def leggi_caso(cartella):
    """
    Questa funzione legge i file .npy salvati da FENIAX.

    Forme degli array salvati da FENIAX (analisi statica):
        ra   (n_passi, 3, n_nodi)      posizioni dei nodi in coordinate globali
        Cab  (n_passi, 3, 3, n_nodi)   terna locale di ogni nodo (colonne = assi locali in coord. globali)
        X2   (n_passi, 6, n_nodi)      forze/momenti interni nella terna LOCALE, a meta' di ogni elemento
        X3   (n_passi, 6, n_nodi)      deformazioni e curvature nella terna locale
    Si prende l'ultimo passo di carico ([-1]) = carico pieno.
    """
    sis = cartella / "StaticSystem_s1"                  # Percorso di dove FENIAX ha salvato la soluzione del sistema

    with open(cartella / "config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)                         # Questo comando apre config.yaml e lo trasforma in un dizionario Python

    xl = cfg["systems"]["sett"]["s1"]["xloads"]         # Questo comando scende nel dizionario fino alla sezione dei carichi
    nodo, comp = xl["follower_points"][0]               # Questo comando prende il carico (che trova grazie alla parola follower_points) e lo spacchetta permettendo di capire su quale nodo è applicato e con quale entità

    return dict(
        ra=np.load(sis / "ra.npy")[-1],                 # ra ha forma (n_passi, 3, n_nodi). [-1] prende l'ultimo passo del carico (in questo caso statico quindi sarebbe indifferente)
        Cab=np.load(sis / "Cab.npy")[-1],               # cab ha forma (n_passi, 3, 3, n_nodi)
        X2=np.load(sis / "X2.npy")[-1],                 # Forze e momenti interni. Hanno forma (6, n_nodi)
        X3=np.load(sis / "X3.npy")[-1],                 # Deformazioni e curvature. Hanno forma (6, n_nodi)
        C0=np.load(cartella / "Modes" / "C0ab.npy"),    # C0 è la terna locale iniziale di ogni nodo. Ha forma (3, 3, n_nodi)
        n_modi=cfg["fem"]["num_modes"],                 # Viene estratto anche il numero di modi usati
        nodo=nodo, comp=comp,
        valore=xl["follower_interpolation"][0][-1],     # Viene estratto il valore massimo del carico
    )


def rotazioni(Cab, C0):
    """
    Rotazione di ogni sezione rispetto alla configurazione iniziale: R = Cab @ C0^T (matrice 3x3 per nodo).
    Per piccole rotazioni:
        rotazione attorno a x (flessione nel piano y-z):  th_x = atan2(R[2,1], R[1,1])
        rotazione attorno a y (torsione):                  th_y = atan2(R[0,2], R[0,0])
    (stessa idea usata in static_force.py per la sola punta, qui per tutti i nodi insieme)
    """
    R = np.einsum("ijn,kjn->nik", Cab, C0)              # R[n] = Cab[:,:,n] @ C0[:,:,n].T
    th_x = np.arctan2(R[:, 2, 1], R[:, 1, 1])
    th_y = np.arctan2(R[:, 0, 2], R[:, 0, 0])
    return th_x, th_y


# -----------------------------------------------------------------------------
# RIFERIMENTI LINEARI CON IL MODELLO FE (stesse matrici date a FENIAX)
# -----------------------------------------------------------------------------
def fe_lineare(nodo, comp, valore, n_modi=None):
    """
    Spostamenti nodali (n_nodi, 6) = [ux, uy, uz, rx, ry, rz] della soluzione lineare.
        n_modi=None -> u = Ka^-1 F (tutti i modi, soluzione esatta del modello discreto)
        n_modi=N    -> u = sum_{i<N} phi_i (phi_i^T F) / omega_i^2
    Il nodo 0 (incastro) non e' in Ka: gli si assegna spostamento nullo.
    """
    Ka = np.load(CARTELLA_FEM / "Ka.npy")
    F = np.zeros(Ka.shape[0])
    F[6 * (nodo - 1) + comp] = valore                   # righe del nodo n in Ka: da 6(n-1) a 6(n-1)+5
    if n_modi is None:
        u = np.linalg.solve(Ka, F)
    else:
        w2 = np.load(CARTELLA_FEM / "eigenvals.npy")[:n_modi]
        Phi = np.load(CARTELLA_FEM / "eigenvecs.npy")[:, :n_modi]
        u = Phi @ (Phi.T @ F / w2)
    return np.vstack([np.zeros(6), u.reshape(-1, 6)])


# -----------------------------------------------------------------------------
# UTILITA' PER I GRAFICI
# -----------------------------------------------------------------------------
def scala_comoda(spost_max, frazione=0.15):
    """Fattore di amplificazione 'tondo' (1, 2, 5 x 10^k) tale che la deformata sia circa frazione*L."""
    s = frazione * L / max(spost_max, 1e-30)
    p = 10 ** np.floor(np.log10(s))
    return max(m * p for m in (1, 2, 5) if m * p <= s)


def errore_rel(a, b):
    """max|a - b| / max|b|  (errore relativo riferito al valore massimo della grandezza)."""
    return np.max(np.abs(a - b)) / np.max(np.abs(b))


def stile_assi(ax, titolo, xlabel, ylabel):
    ax.set_title(titolo, fontsize=10, loc="left")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, color="#e6e5e0", lw=0.6)
    for lato in ("top", "right"):
        ax.spines[lato].set_visible(False)


def riga_tabella(nome, v_fen, v_teo, v_tutti, v_N, unita):
    err = 100 * abs(v_fen - v_teo) / abs(v_teo) if v_teo != 0 else float("nan")
    print(f"  {nome:<26}{v_fen:>12.5f}{v_teo:>12.5f}{v_tutti:>12.5f}{v_N:>12.5f}  {unita:<6}{err:>10.2e}")


def intestazione_tabella():
    print(f"  {'grandezza':<26}{'FENIAX':>12}{'teoria':>12}{'FE tutti':>12}{'FE N modi':>12}  {'':<6}{'err % teor.':>10}")


# -----------------------------------------------------------------------------
# CASO 1: FORZA IN PUNTA
# -----------------------------------------------------------------------------
def caso_forza():
    X = leggi_griglia()
    r = leggi_caso(CASO_FORZA)
    P, N = r["valore"], r["n_modi"]
    y = X[:, 1]                                         # coordinata lungo l'apertura dei nodi
    y_mid = 0.5 * (y[1:] + y[:-1])                      # meta' elementi, dove sono definite X2 e X3

    # --- FENIAX
    w_fen = r["ra"][2] - X[:, 2]                        # spostamento verticale = z deformata - z iniziale
    th_x_fen, _ = rotazioni(r["Cab"], r["C0"])
    # X2 nella terna locale: asse x locale = lungo l'apertura, z locale = verso l'alto, y locale = -x globale.
    # Componenti: [0]=sforzo normale, [1],[2]=tagli, [3]=momento torcente, [4],[5]=momenti flettenti.
    # La colonna 0 (nodo di incastro) non corrisponde a nessun elemento e va scartata.
    T_fen = r["X2"][2, 1:]                              # taglio verticale
    M_fen = -r["X2"][4, 1:]                             # momento flettente (segno: y locale = -x globale)

    # --- Teoria
    w_teo = P * y**2 * (3 * L - y) / (6 * EI)
    th_x_teo = P * y * (2 * L - y) / (2 * EI)
    T_teo = P * np.ones_like(y_mid)
    M_teo = P * (L - y_mid)

    # --- FE lineare
    u_tutti = fe_lineare(r["nodo"], r["comp"], P)
    u_N = fe_lineare(r["nodo"], r["comp"], P, N)

    # --- Tabella
    print(f"\n=== STATICA, FORZA P = {P:.0f} N in punta (nodo {r['nodo']}, componente {r['comp']}), {N} modi ===")
    intestazione_tabella()
    riga_tabella("w punta [mm]", 1e3 * w_fen[-1], 1e3 * w_teo[-1], 1e3 * u_tutti[-1, 2], 1e3 * u_N[-1, 2], "mm")
    riga_tabella("rotaz. punta th_x [mrad]", 1e3 * th_x_fen[-1], 1e3 * th_x_teo[-1], 1e3 * u_tutti[-1, 3], 1e3 * u_N[-1, 3], "mrad")
    riga_tabella("taglio 1° elemento [N]", T_fen[0], T_teo[0], np.nan, np.nan, "N")
    riga_tabella("M incastro (1° el.) [Nm]", M_fen[0], M_teo[0], np.nan, np.nan, "Nm")
    print(f"  Errore relativo massimo lungo l'apertura (FENIAX vs teoria):  "
          f"w {100*errore_rel(w_fen, w_teo):.1e} %   th_x {100*errore_rel(th_x_fen, th_x_teo):.1e} %   "
          f"T {100*errore_rel(T_fen, T_teo):.1f} %   M {100*errore_rel(M_fen, M_teo):.2f} %")
    print(f"  FENIAX vs FE lineare con {N} modi:  w {100*errore_rel(w_fen, u_N[:, 2]):.1e} %"
          f"  (se ~0 FENIAX e' corretto; la differenza residua con la teoria e' troncamento modale)")
    print(f"  Accorciamento della punta (effetto non lineare): dy = {1e6*(r['ra'][1, -1] - L):.3f} µm"
          f"  (teoria per piccoli spostamenti: -3/5 w^2/L = {-1e6*0.6*w_teo[-1]**2/L:.3f} µm)")

    # --- Figura
    fig, axs = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle(f"Statica – forza P = {P:.0f} N in punta – FENIAX con {N} modi", fontsize=13)

    # (a) deformata 2D, vista laterale y-z, spostamenti amplificati
    k = scala_comoda(np.max(np.abs(w_teo)))
    ax = axs[0, 0]
    ax.plot(y, X[:, 2], color=GRIGIO, lw=3, alpha=0.6, label="indeformata")
    ax.plot(y, X[:, 2] + k * w_teo, **STILE["teoria"])
    ax.plot(r["ra"][1], X[:, 2] + k * w_fen, **{**STILE["feniax"], "ms": 3})
    zt = k * w_fen[-1]
    ax.annotate("", xy=(L, zt + 0.25 * zt), xytext=(L, zt),           # freccia verso l'alto: P e' diretta come +z
                arrowprops=dict(arrowstyle="-|>", color="k", lw=1.2))
    ax.text(L + 0.1, zt + 0.2 * zt, "P", ha="left", va="center")
    ax.set_ylim(-0.3 * zt, 1.4 * zt)
    stile_assi(ax, f"(a) Deformata, spostamenti amplificati ×{k:g} (assi non in scala)", "y [m]", "z [m]")
    ax.legend(fontsize=8, loc="upper left")

    # (b) spostamento verticale lungo l'apertura (scala reale)
    ax = axs[0, 1]
    ax.plot(y, 1e3 * w_teo, **STILE["teoria"])
    ax.plot(y, 1e3 * u_tutti[:, 2], **STILE["fe_tutti"])
    ax.plot(y, 1e3 * w_fen, **{**STILE["feniax"], "lw": 1.2})
    stile_assi(ax, "(b) Spostamento verticale w(y)", "y [m]", "w [mm]")
    ax.legend(fontsize=8)

    # (c) rotazione di flessione
    ax = axs[0, 2]
    ax.plot(y, 1e3 * th_x_teo, **STILE["teoria"])
    ax.plot(y, 1e3 * u_tutti[:, 3], **STILE["fe_tutti"])
    ax.plot(y, 1e3 * th_x_fen, **{**STILE["feniax"], "lw": 1.2})
    stile_assi(ax, "(c) Rotazione di flessione θx(y) = dw/dy", "y [m]", "θx [mrad]")

    # (d) taglio
    ax = axs[1, 0]
    ax.plot(y_mid, T_teo, **STILE["teoria"])
    ax.plot(y_mid, T_fen, **{**STILE["feniax"], "lw": 1.2})
    ax.set_ylim(0, 1.5 * P)
    stile_assi(ax, f"(d) Taglio T(y) – errore max {100*errore_rel(T_fen, T_teo):.0f} %", "y [m]", "T [N]")
    ax.text(0.02, 0.04, f"{N} modi su {6*(len(y)-1)}: le forze interne convergono lentamente\n"
            "vicino al carico concentrato (con tutti i modi T = P esatto)",
            transform=ax.transAxes, fontsize=8, color="#52514e")

    # (e) momento flettente
    ax = axs[1, 1]
    ax.plot(y_mid, M_teo, **STILE["teoria"])
    ax.plot(y_mid, M_fen, **{**STILE["feniax"], "lw": 1.2})
    stile_assi(ax, f"(e) Momento flettente M(y) – errore max {100*errore_rel(M_fen, M_teo):.2f} %", "y [m]", "M [N m]")

    # (f) da dove viene l'errore su w: non linearita'/solutore vs troncamento modale
    ax = axs[1, 2]
    rif = np.max(np.abs(w_teo))
    e_fen_N = np.abs(w_fen - u_N[:, 2])[1:] / rif
    e_N_teo = np.abs(u_N[:, 2] - w_teo)[1:] / rif
    e_tutti = np.abs(u_tutti[:, 2] - w_teo)[1:] / rif
    pav = 1e-17                                         # "pavimento" per poter usare la scala log con valori nulli
    ax.semilogy(y[1:], e_fen_N + pav, color="#2a78d6", marker="o", ms=3, lw=1.2,
                label="FENIAX − FE lineare N modi  (non linearità + solutore)")
    ax.semilogy(y[1:], e_N_teo + pav, color="#6250d6", marker="x", ms=5, lw=1.2,
                label="FE lineare N modi − teoria  (troncamento modale)")
    ax.semilogy(y[1:], e_tutti + pav, color="#1baf7a", marker="s", ms=4, mfc="none", lw=1.2,
                label="FE tutti i modi − teoria  (discretizzazione)")
    stile_assi(ax, "(f) Scomposizione dell'errore su w", "y [m]", "|errore| / w_punta")
    ax.set_ylim(1e-16, 1)
    ax.legend(fontsize=7.5, loc="upper right")

    fig.tight_layout()
    fig.savefig("statica_forza.png", dpi=150)
    return fig


# -----------------------------------------------------------------------------
# CASO 2: COPPIA IN PUNTA
# -----------------------------------------------------------------------------
def caso_coppia():
    X = leggi_griglia()
    r = leggi_caso(CASO_COPPIA)
    C, N = r["valore"], r["n_modi"]
    y = X[:, 1]
    y_mid = 0.5 * (y[1:] + y[:-1])

    # --- FENIAX
    # La torsione non si vede in ra: i nodi stanno sull'asse elastico e restano dove sono.
    # Si legge dalla rotazione delle terne locali (Cab).
    _, th_y_fen = rotazioni(r["Cab"], r["C0"])
    w_fen = r["ra"][2] - X[:, 2]                        # dovrebbe essere ~0: in rigidezza flessione e torsione
    Mt_fen = r["X2"][3, 1:]                             # sono disaccoppiate (l'accoppiamento S_theta e' solo in massa)
    k_fen = r["X3"][3, 1:]                              # angolo di torsione per unita' di lunghezza

    # --- Teoria
    th_y_teo = C * y / GJ
    Mt_teo = C * np.ones_like(y_mid)

    # --- FE lineare
    u_tutti = fe_lineare(r["nodo"], r["comp"], C)
    u_N = fe_lineare(r["nodo"], r["comp"], C, N)

    print(f"\n=== STATICA, COPPIA C = {C:.0f} N m in punta (nodo {r['nodo']}, componente {r['comp']}), {N} modi ===")
    intestazione_tabella()
    riga_tabella("th_y punta [mrad]", 1e3 * th_y_fen[-1], 1e3 * th_y_teo[-1], 1e3 * u_tutti[-1, 4], 1e3 * u_N[-1, 4], "mrad")
    riga_tabella("Mt 1° elemento [Nm]", Mt_fen[0], Mt_teo[0], np.nan, np.nan, "Nm")
    riga_tabella("torsione unitaria [mrad/m]", 1e3 * k_fen[0], 1e3 * C / GJ, np.nan, np.nan, "mrad/m")
    print(f"  w punta (dovrebbe essere 0): FENIAX {1e6*w_fen[-1]:.4f} µm, FE tutti {1e6*u_tutti[-1,2]:.4f} µm, "
          f"FE {N} modi {1e6*u_N[-1,2]:.4f} µm  -> il valore non nullo e' troncamento modale")
    print(f"  Errore relativo massimo (FENIAX vs teoria): th_y {100*errore_rel(th_y_fen, th_y_teo):.1e} %"
          f"   Mt {100*errore_rel(Mt_fen, Mt_teo):.2e} %")

    fig, axs = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle(f"Statica – coppia C = {C:.0f} N m in punta (attorno a y) – FENIAX con {N} modi", fontsize=13)

    # (a) sezioni viste di fronte (piano x-z), rotazioni amplificate
    ax = axs[0, 0]
    k = scala_comoda(np.max(np.abs(th_y_teo)) * CORDA, frazione=0.1)
    xs = np.array([-X_EA, 1 - X_EA]) * CORDA            # bordo d'attacco e d'uscita rispetto all'asse elastico
    blu = {0.5: "#86b6ef", 1.0: "#1c5cab"}
    ax.plot(xs, [0, 0], color=GRIGIO, lw=4, alpha=0.6, label="indeformata (incastro)")
    for frac, col in blu.items():
        i = int(round(frac * (len(y) - 1)))
        th = k * th_y_fen[i]
        ax.plot(xs * np.cos(th), -xs * np.sin(th), color=col, lw=2.5,
                label=f"FENIAX, y = {y[i]:.2f} m  (θ = {1e3*th_y_fen[i]:.2f} mrad)")
        th_t = k * th_y_teo[i]
        ax.plot(xs * np.cos(th_t), -xs * np.sin(th_t), color=STILE["teoria"]["color"], lw=1.2, ls="--")
    ax.plot([], [], **{**STILE["teoria"], "lw": 1.2})
    ax.plot(0, 0, "k+", ms=10)
    ax.text(xs[0], 0.02, "BA", ha="center", va="bottom", fontsize=8)
    ax.text(xs[1], 0.02, "BU", ha="center", va="bottom", fontsize=8)
    ax.set_aspect("equal", adjustable="datalim")        # stessa scala su x e z: la sezione non viene deformata
    stile_assi(ax, f"(a) Sezioni viste da y, rotazioni amplificate ×{k:g}", "x [m] (verso il bordo d'uscita)", "z [m]")
    ax.legend(fontsize=7.5, loc="upper right")

    # (b) rotazione di torsione lungo l'apertura
    ax = axs[0, 1]
    ax.plot(y, 1e3 * th_y_teo, **STILE["teoria"])
    ax.plot(y, 1e3 * u_tutti[:, 4], **STILE["fe_tutti"])
    ax.plot(y, 1e3 * th_y_fen, **{**STILE["feniax"], "lw": 1.2})
    stile_assi(ax, "(b) Rotazione di torsione θy(y)", "y [m]", "θy [mrad]")
    ax.legend(fontsize=8)

    # (c) momento torcente
    ax = axs[1, 0]
    ax.plot(y_mid, Mt_teo, **STILE["teoria"])
    ax.plot(y_mid, Mt_fen, **{**STILE["feniax"], "lw": 1.2})
    ax.set_ylim(0, 1.5 * C)
    stile_assi(ax, "(c) Momento torcente Mt(y)", "y [m]", "Mt [N m]")

    # (d) spostamento verticale spurio
    ax = axs[1, 1]
    ax.axhline(0, **{**STILE["teoria"], "label": "Teoria e FE tutti i modi (= 0)"})
    ax.plot(y, 1e6 * u_N[:, 2], **STILE["fe_N"])
    ax.plot(y, 1e6 * w_fen, **{**STILE["feniax"], "lw": 1.2})
    stile_assi(ax, "(d) Spostamento verticale w(y) (dovrebbe essere nullo)", "y [m]", "w [µm]")
    ax.legend(fontsize=8)
    ax.text(0.02, 0.04, "w ≠ 0 solo per troncamento modale: i modi sono accoppiati\n"
            "flesso-torsionali (S_θ nella massa), la rigidezza no",
            transform=ax.transAxes, fontsize=8, color="#52514e")

    fig.tight_layout()
    fig.savefig("statica_coppia.png", dpi=150)
    return fig


if __name__ == "__main__":
    caso_forza()
    caso_coppia()
    plt.show()
