"""
POST-PROCESSING DELLA DINAMICA (ala di Goland, carico a gradino in punta, senza aerodinamica e senza smorzamento)

Da lanciare DOPO dynamic_step.py, nella stessa cartella. Legge i risultati salvati da FENIAX in
    risultati_dinamica_forza/    (forza verticale a gradino)
    risultati_dinamica_coppia/   (coppia a gradino attorno a y)
e produce due figure (dinamica_forza.png, dinamica_coppia.png), due animazioni GIF (opzionali) e una tabella a schermo.

Controlli fatti (dal piu' severo al piu' "fisico"):

    1) SOLUZIONE LINEARE ESATTA con gli stessi N modi (come riferimento_lineare in dynamic_step.py):
           u(t) = sum_i phi_i (phi_i^T F) / omega_i^2 * (1 - cos(omega_i t))
       Per carichi piccoli FENIAX deve coincidere con questa curva. La differenza residua e' dovuta
       a) all'integratore RK4 (errore di fase che cresce linearmente nel tempo, soprattutto sui modi alti)
       b) alla non linearita' geometrica (trascurabile per 1 kN).

    2) VALORE MEDIO = SOLUZIONE STATICA. Senza smorzamento la risposta oscilla attorno alla statica.
       La media nel tempo deve valere circa P L^3 / (3 EI) (forza) e C L / GJ (coppia).
       (La media su 2 s non e' esattamente la statica perche' i cicli non sono interi: errore ~ 1/(omega_1 T).)

    3) MASSIMO ~ 2 VOLTE LA STATICA (coefficiente di amplificazione dinamica di un carico a gradino).
       Non e' esattamente 2: i modi hanno periodi diversi e i loro massimi non coincidono.

    4) FREQUENZE: lo spettro (FFT) della risposta deve avere i picchi alle frequenze proprie omega_i / 2 pi
       calcolate da FENIAX (Modes/omega.npy). Si misura anche il periodo dominante dagli attraversamenti
       dello zero e lo si confronta con il primo modo.

    5) ACCOPPIAMENTO FLESSO-TORSIONALE: con la coppia l'ala si muove anche in z, perche' il baricentro non
       sta sull'asse elastico (S_theta nella matrice di massa). In statica questo spostamento e' nullo,
       in dinamica no: si confronta con la soluzione lineare esatta.

Nota sulla memoria: i file della dinamica sono grandi (Cab.npy circa 120 MB). Si caricano con mmap_mode="r",
cosi' numpy legge dal disco solo le parti che servono (per esempio solo il nodo di punta).
"""

import pathlib
import numpy as np
import yaml
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

# -----------------------------------------------------------------------------
# DATI
# -----------------------------------------------------------------------------
CARTELLA_FEM = pathlib.Path("./FEM_goland")
CASO_FORZA = pathlib.Path("./risultati_dinamica_forza")
CASO_COPPIA = pathlib.Path("./risultati_dinamica_coppia")

EI, GJ, L = 9.77e6, 0.99e6, 6.096
CORDA, X_EA = 1.8288, 0.33

ANIMAZIONE = True           # False per non generare le GIF (ci vogliono circa 20-30 s)
FOTOGRAMMI = 150            # numero di fotogrammi delle GIF
T_ANIMAZIONE = 0.5          # [s] intervallo animato: 150 fotogrammi su 0.5 s = ~20 fotogrammi per periodo di torsione
F_MAX_SPETTRO = 120.0       # [Hz] frequenza massima mostrata nello spettro

STILE = {
    "feniax":  dict(color="#2a78d6", lw=1.3, label="FENIAX"),
    "rif":     dict(color="#6250d6", lw=1.3, ls="--", label="Lineare esatta, stessi N modi"),
    "statica": dict(color="#eb6834", lw=1.5, ls=":", label="Statica (teoria)"),
    "doppia":  dict(color="#eb6834", lw=1.0, ls="-.", label="2 × statica"),
}
GRIGIO = "#9a9890"
BLU_RAMPA = ["#b7d3f6", "#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#0d366b"]   # chiaro -> scuro = tempo


# -----------------------------------------------------------------------------
# LETTURA
# -----------------------------------------------------------------------------
def leggi_griglia():
    return np.loadtxt(CARTELLA_FEM / "structuralGrid", usecols=(0, 1, 2))


def leggi_caso(cartella):
    """
    Forme degli array (analisi dinamica):
        t    (n_t,)                 istanti
        ra   (n_t, 3, n_nodi)       posizioni dei nodi
        Cab  (n_t, 3, 3, n_nodi)    terne locali  -> qui si tiene solo il nodo di punta
    """
    sis = cartella / "DynamicSystem_s1"
    with open(cartella / "config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    xl = cfg["systems"]["sett"]["s1"]["xloads"]
    nodo, comp = xl["follower_points"][0]
    Cab = np.load(sis / "Cab.npy", mmap_mode="r")      # non viene caricato tutto in memoria
    return dict(
        t=np.load(sis / "t.npy"),
        ra=np.load(sis / "ra.npy", mmap_mode="r"),
        Cab_tip=np.array(Cab[:, :, :, -1]),             # (n_t, 3, 3) solo il nodo di punta
        C0_tip=np.load(cartella / "Modes" / "C0ab.npy")[:, :, -1],
        omega=np.load(cartella / "Modes" / "omega.npy"),
        n_modi=cfg["fem"]["num_modes"],
        nodo=nodo, comp=comp,
        valore=xl["follower_interpolation"][0][-1],
    )


def rotazione_tip(Cab_tip, C0_tip):
    """Rotazioni della sezione di punta nel tempo: R = Cab @ C0^T  ->  (th_x, th_y)."""
    R = np.einsum("tij,kj->tik", Cab_tip, C0_tip)
    return np.arctan2(R[:, 2, 1], R[:, 1, 1]), np.arctan2(R[:, 0, 2], R[:, 0, 0])


# -----------------------------------------------------------------------------
# RIFERIMENTO LINEARE ESATTO (sovrapposizione modale, nessuna integrazione numerica)
# -----------------------------------------------------------------------------
def rif_lineare(t, nodo, comp_carico, valore, n_modi, comp_uscita):
    """
    Come riferimento_lineare di dynamic_step.py, ma
      - il gdl caricato e quello osservato possono essere diversi (serve per l'accoppiamento flesso-torsionale)
      - restituisce la storia temporale di TUTTI i nodi: array (n_t, n_nodi), nodo 0 (incastro) = 0
    Restituisce anche il valore statico modale (la media attorno a cui si oscilla).
    """
    w2 = np.load(CARTELLA_FEM / "eigenvals.npy")[:n_modi]
    Phi = np.load(CARTELLA_FEM / "eigenvecs.npy")[:, :n_modi]
    F = np.zeros(Phi.shape[0])
    F[6 * (nodo - 1) + comp_carico] = valore
    eta_stat = Phi.T @ F / w2                                   # coordinate modali statiche
    eta = eta_stat[None, :] * (1.0 - np.cos(np.outer(t, np.sqrt(w2))))   # (n_t, N)
    righe = 6 * np.arange(Phi.shape[0] // 6) + comp_uscita      # stessa componente per tutti i nodi
    U = eta @ Phi[righe, :].T                                   # (n_t, n_nodi - 1)
    U_stat = Phi[righe, :] @ eta_stat
    return np.hstack([np.zeros((len(t), 1)), U]), np.concatenate([[0.0], U_stat])


# -----------------------------------------------------------------------------
# CONTROLLI SUI SEGNALI
# -----------------------------------------------------------------------------
def spettro(t, x):
    """Spettro d'ampiezza di x(t) - media, con finestra di Hann (riduce le 'code' dovute ai cicli non interi)."""
    dt = t[1] - t[0]
    xw = (x - x.mean()) * np.hanning(len(x))
    A = np.abs(np.fft.rfft(xw)) * 2 / np.sum(np.hanning(len(x)))
    f = np.fft.rfftfreq(len(x), dt)
    return f, A


def attraversamenti(x):
    """Indici in cui x - media attraversa lo zero verso l'alto."""
    y = x - x.mean()
    return np.where((y[:-1] < 0) & (y[1:] >= 0))[0]


def frequenza_dominante(t, x):
    """Frequenza media misurata dagli attraversamenti dello zero (verso l'alto) di x - media."""
    y = x - x.mean()
    i = attraversamenti(x)
    tz = t[i] - y[i] * (t[i + 1] - t[i]) / (y[i + 1] - y[i])     # interpolazione lineare dello zero
    return (len(tz) - 1) / (tz[-1] - tz[0]) if len(tz) > 2 else np.nan


def finestra_cicli_interi(x):
    """
    Intervallo di indici tra il primo e l'ultimo attraversamento dello zero, cioe' un numero intero
    di cicli dell'oscillazione dominante. La media calcolata qui e' molto piu' vicina al valore statico
    della media su tutto l'intervallo (che contiene un pezzo di ciclo 'avanzato'). Resta un piccolo
    scarto se nella risposta ci sono altri modi importanti con periodi diversi (es. la torsione contiene
    anche il 1° modo flessionale): per questo si calcola la media anche del riferimento lineare sulla
    stessa finestra, che ha lo stesso scarto e quindi isola eventuali errori di FENIAX.
    """
    i = attraversamenti(x)
    return slice(i[0], i[-1]) if len(i) > 2 else slice(None)


def scala_comoda(spost_max, frazione=0.15):
    s = frazione * L / max(spost_max, 1e-30)
    p = 10 ** np.floor(np.log10(s))
    return max(m * p for m in (1, 2, 5) if m * p <= s)


def stile_assi(ax, titolo, xlabel, ylabel):
    ax.set_title(titolo, fontsize=10, loc="left")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, color="#e6e5e0", lw=0.6)
    for lato in ("top", "right"):
        ax.spines[lato].set_visible(False)


def pannello_spettro(ax, t, x, omega, unita):
    f, A = spettro(t, x)
    m = f <= F_MAX_SPETTRO
    ax.semilogy(f[m], A[m], color=STILE["feniax"]["color"], lw=1.0, label="spettro FENIAX")
    f_modi = omega / (2 * np.pi)
    for i, fi in enumerate(f_modi):
        if fi <= F_MAX_SPETTRO:
            ax.axvline(fi, color=GRIGIO, lw=0.8, ls="--", zorder=0)
            ax.text(fi, 0.97, f" {i+1}", transform=ax.get_xaxis_transform(), fontsize=8,
                    color="#52514e", va="top")
    ax.plot([], [], color=GRIGIO, lw=0.8, ls="--", label="frequenze proprie (numero del modo)")
    ax.set_ylim(A[m].max() * 1e-6, A[m].max() * 5)
    stile_assi(ax, "(c) Spettro della risposta: i picchi devono cadere sulle frequenze proprie",
               "f [Hz]", f"ampiezza [{unita}]")
    ax.legend(fontsize=8, loc="upper right")


def riepilogo(nome, x, x_rif, statica, unita, fatt, t, omega):
    """Stampa i controlli 1-4 per la grandezza x (fatt = fattore di conversione per la stampa)."""
    f_modi = omega / (2 * np.pi)
    f_mis = frequenza_dominante(t, x)
    i_modo = np.argmin(np.abs(f_modi - f_mis))                  # modo con la frequenza piu' vicina
    fin = finestra_cicli_interi(x)
    xm, xm_rif = x[fin].mean(), x_rif[fin].mean()
    print(f"  {nome}")
    print(f"    media (cicli interi) FENIAX {fatt*xm:9.4f}   rif. lineare {fatt*xm_rif:9.4f}"
          f"   statica {fatt*statica:9.4f} {unita}   (FENIAX vs statica {100*(xm/statica-1):+.2f} %)")
    print(f"    massimo              FENIAX {fatt*x.max():9.4f}   rif. lineare {fatt*x_rif.max():9.4f}"
          f"   2×statica {2*fatt*statica:9.4f} {unita}")
    print(f"    |FENIAX - rif. lineare| max = {fatt*np.max(np.abs(x - x_rif)):.3e} {unita}"
          f"  ({100*np.max(np.abs(x - x_rif))/abs(statica):.3f} % della statica)")
    print(f"    frequenza dominante misurata {f_mis:.3f} Hz   "
          f"(modo piu' vicino: n. {i_modo+1}, {f_modi[i_modo]:.3f} Hz, diff. {100*(f_mis/f_modi[i_modo]-1):+.2f} %)")


# -----------------------------------------------------------------------------
# CASO 1: FORZA A GRADINO
# -----------------------------------------------------------------------------
def caso_forza():
    X = leggi_griglia()
    y = X[:, 1]
    r = leggi_caso(CASO_FORZA)
    t, P, N = r["t"], r["valore"], r["n_modi"]

    w_fen = np.asarray(r["ra"][:, 2, :]) - X[:, 2]          # (n_t, n_nodi) spostamento verticale
    W_rif, W_stat_N = rif_lineare(t, r["nodo"], r["comp"], P, N, comp_uscita=2)
    w_stat_teo = P * y**2 * (3 * L - y) / (6 * EI)          # deformata statica di Eulero-Bernoulli

    print(f"\n=== DINAMICA, FORZA A GRADINO P = {P:.0f} N in punta, {N} modi, dt = {t[1]-t[0]:.1e} s, "
          f"{len(t)} istanti ===")
    riepilogo("spostamento verticale di punta w_tip", w_fen[:, -1], W_rif[:, -1], w_stat_teo[-1],
              "mm", 1e3, t, r["omega"])
    print(f"    statica modale con {N} modi = {1e3*W_stat_N[-1]:.4f} mm"
          f"  (differenza con la teoria = troncamento modale)")

    fig, axs = plt.subplots(2, 2, figsize=(15, 9))
    fig.suptitle(f"Dinamica – forza a gradino P = {P:.0f} N in punta – FENIAX con {N} modi, RK4, dt = {t[1]-t[0]:.0e} s",
                 fontsize=13)

    # (a) storia temporale dello spostamento di punta
    ax = axs[0, 0]
    ax.plot(t, 1e3 * w_fen[:, -1], **STILE["feniax"])
    ax.plot(t, 1e3 * W_rif[:, -1], **STILE["rif"])
    ax.axhline(1e3 * w_stat_teo[-1], **STILE["statica"])
    ax.axhline(2e3 * w_stat_teo[-1], **STILE["doppia"])
    ax.set_ylim(-0.05 * 2e3 * w_stat_teo[-1], 2.45e3 * w_stat_teo[-1])      # spazio in alto per la legenda
    stile_assi(ax, "(a) Spostamento verticale di punta w_tip(t)", "t [s]", "w_tip [mm]")
    ax.legend(fontsize=8, loc="upper center", ncol=4)

    # (b) differenza con la soluzione lineare esatta
    ax = axs[0, 1]
    ax.plot(t, 1e6 * (w_fen[:, -1] - W_rif[:, -1]), color=STILE["feniax"]["color"], lw=0.8)
    stile_assi(ax, "(b) FENIAX − lineare esatta (errore di fase RK4 + non linearità)", "t [s]", "Δw_tip [µm]")
    ax.text(0.02, 0.95, f"max = {100*np.max(np.abs(w_fen[:, -1]-W_rif[:, -1]))/w_stat_teo[-1]:.3f} % della statica",
            transform=ax.transAxes, fontsize=9, va="top")

    # (c) spettro
    pannello_spettro(axs[1, 0], t, 1e3 * w_fen[:, -1], r["omega"], "mm")

    # (d) deformate in alcuni istanti del primo mezzo periodo (da ferma al massimo)
    ax = axs[1, 1]
    T1 = 2 * np.pi / r["omega"][0]
    k = scala_comoda(2 * np.max(np.abs(w_stat_teo)))
    ax.plot(y, 0 * y, color=GRIGIO, lw=3, alpha=0.6, label="indeformata")
    for j, col in zip(range(1, 6), BLU_RAMPA[1:]):
        i = np.argmin(np.abs(t - j * T1 / 10))
        ax.plot(y, k * w_fen[i], color=col, lw=1.8, marker="o", ms=2.5, label=f"FENIAX t = {t[i]*1e3:.0f} ms")
        ax.plot(y, k * W_rif[i], color=STILE["rif"]["color"], lw=0.8, ls="--")
    ax.plot([], [], **{**STILE["rif"], "lw": 0.8})
    ax.plot(y, k * w_stat_teo, **STILE["statica"])
    ax.plot(y, 2 * k * w_stat_teo, **STILE["doppia"])
    stile_assi(ax, f"(d) Deformate nel primo mezzo periodo (T₁/2 = {T1/2*1e3:.0f} ms), ×{k:g}, assi non in scala",
               "y [m]", "z [m]")
    ax.legend(fontsize=7.5, loc="upper left", ncol=2)

    fig.tight_layout()
    fig.savefig("dinamica_forza.png", dpi=150)

    if ANIMAZIONE:
        anima_trave(t, y, w_fen, w_stat_teo, k, "dinamica_forza.gif")
    return fig


# -----------------------------------------------------------------------------
# CASO 2: COPPIA A GRADINO
# -----------------------------------------------------------------------------
def caso_coppia():
    X = leggi_griglia()
    r = leggi_caso(CASO_COPPIA)
    t, C, N = r["t"], r["valore"], r["n_modi"]

    _, th_fen = rotazione_tip(r["Cab_tip"], r["C0_tip"])
    w_fen = np.asarray(r["ra"][:, 2, -1]) - X[-1, 2]
    TH_rif, _ = rif_lineare(t, r["nodo"], r["comp"], C, N, comp_uscita=4)       # rotazione attorno a y
    W_rif, W_stat = rif_lineare(t, r["nodo"], r["comp"], C, N, comp_uscita=2)   # spostamento z (accoppiamento)
    th_stat_teo = C * L / GJ

    print(f"\n=== DINAMICA, COPPIA A GRADINO C = {C:.0f} N m in punta, {N} modi ===")
    riepilogo("rotazione di torsione di punta th_tip", th_fen, TH_rif[:, -1], th_stat_teo,
              "mrad", 1e3, t, r["omega"])
    print(f"  spostamento verticale di punta (accoppiamento flesso-torsionale)")
    print(f"    max |w_tip| FENIAX {1e3*np.max(np.abs(w_fen)):.4f} mm, rif. lineare {1e3*np.max(np.abs(W_rif[:, -1])):.4f} mm,"
          f" |differenza| max {1e6*np.max(np.abs(w_fen - W_rif[:, -1])):.3f} µm   (statica = 0)")

    fig, axs = plt.subplots(2, 2, figsize=(15, 9))
    fig.suptitle(f"Dinamica – coppia a gradino C = {C:.0f} N m in punta (attorno a y) – FENIAX con {N} modi",
                 fontsize=13)

    ax = axs[0, 0]
    ax.plot(t, 1e3 * th_fen, **STILE["feniax"])
    ax.plot(t, 1e3 * TH_rif[:, -1], **STILE["rif"])
    ax.axhline(1e3 * th_stat_teo, **STILE["statica"])
    ax.axhline(2e3 * th_stat_teo, **STILE["doppia"])
    ax.set_ylim(-0.05 * 2e3 * th_stat_teo, 2.45e3 * th_stat_teo)
    stile_assi(ax, "(a) Rotazione di torsione di punta θ_tip(t)", "t [s]", "θ_tip [mrad]")
    ax.legend(fontsize=8, loc="upper center", ncol=4)

    ax = axs[0, 1]
    ax.plot(t, 1e3 * (th_fen - TH_rif[:, -1]), color=STILE["feniax"]["color"], lw=0.8)
    stile_assi(ax, "(b) FENIAX − lineare esatta (errore di fase RK4 + non linearità)", "t [s]", "Δθ_tip [mrad]")
    ax.text(0.02, 0.95, f"max = {100*np.max(np.abs(th_fen-TH_rif[:, -1]))/th_stat_teo:.3f} % della statica",
            transform=ax.transAxes, fontsize=9, va="top")

    pannello_spettro(axs[1, 0], t, 1e3 * th_fen, r["omega"], "mrad")

    ax = axs[1, 1]
    ax.plot(t, 1e3 * w_fen, **STILE["feniax"])
    ax.plot(t, 1e3 * W_rif[:, -1], **STILE["rif"])
    ax.axhline(0, **{**STILE["statica"], "label": "Statica (= 0: rigidezza disaccoppiata)"})
    stile_assi(ax, "(d) Spostamento verticale di punta dovuto alla torsione (accoppiamento S_θ in massa)",
               "t [s]", "w_tip [mm]")
    wmax = 1e3 * np.max(np.abs(w_fen))
    ax.set_ylim(-1.15 * wmax, 1.6 * wmax)
    ax.legend(fontsize=8, loc="upper center", ncol=3)

    fig.tight_layout()
    fig.savefig("dinamica_coppia.png", dpi=150)

    if ANIMAZIONE:
        anima_sezione(t, th_fen, w_fen, th_stat_teo, "dinamica_coppia.gif")
    return fig


# -----------------------------------------------------------------------------
# ANIMAZIONI
# -----------------------------------------------------------------------------
def indici_fotogrammi(t):
    n = np.searchsorted(t, min(T_ANIMAZIONE, t[-1]))
    return np.linspace(0, n, FOTOGRAMMI).astype(int)


def anima_trave(t, y, w, w_stat, k, nome_file):
    """Vista laterale y-z della trave nel tempo (spostamenti amplificati ×k)."""
    idx = indici_fotogrammi(t)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(y, 0 * y, color=GRIGIO, lw=3, alpha=0.6, label="indeformata")
    ax.plot(y, k * w_stat, **STILE["statica"])
    ax.plot(y, 2 * k * w_stat, **STILE["doppia"])
    linea, = ax.plot([], [], color=STILE["feniax"]["color"], lw=2, marker="o", ms=3, label="FENIAX")
    testo = ax.text(0.02, 0.92, "", transform=ax.transAxes)
    ax.set_xlim(-0.2, L + 0.2)
    ax.set_ylim(-0.3 * k * np.max(w_stat), 2.4 * k * np.max(w_stat))
    stile_assi(ax, f"Deformata nel tempo, spostamenti ×{k:g}", "y [m]", "z [m]")
    ax.legend(fontsize=8, loc="upper center", ncol=4)
    fig.tight_layout()

    def aggiorna(j):
        i = idx[j]
        linea.set_data(y, k * w[i])
        testo.set_text(f"t = {t[i]:.3f} s")
        return linea, testo

    FuncAnimation(fig, aggiorna, frames=len(idx), blit=True).save(nome_file, writer=PillowWriter(fps=20))
    plt.close(fig)
    print(f"  animazione salvata in {nome_file}")


def anima_sezione(t, th, w, th_stat, nome_file):
    """Sezione di punta vista da y: ruota di th e trasla di w (amplificati)."""
    idx = indici_fotogrammi(t)
    k = scala_comoda(2 * th_stat * CORDA, frazione=0.1)
    xs = np.array([-X_EA, 1 - X_EA]) * CORDA
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(xs, [0, 0], color=GRIGIO, lw=4, alpha=0.6, label="indeformata")
    ths = k * th_stat
    ax.plot(xs * np.cos(ths), -xs * np.sin(ths), **{**STILE["statica"], "label": "statica (teoria)"})
    linea, = ax.plot([], [], color=STILE["feniax"]["color"], lw=3, label="FENIAX")
    punto, = ax.plot([], [], "k+", ms=10)
    testo = ax.text(0.02, 0.92, "", transform=ax.transAxes)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlim(-1.0, 1.5)
    stile_assi(ax, f"Sezione di punta nel tempo, rotazioni e spostamenti ×{k:g}", "x [m]", "z [m]")
    ax.text(xs[0], 0.03, "BA", ha="center", fontsize=8)
    ax.text(xs[1], 0.03, "BU", ha="center", fontsize=8)
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()

    def aggiorna(j):
        i = idx[j]
        a = k * th[i]
        linea.set_data(xs * np.cos(a), -xs * np.sin(a) + k * w[i])
        punto.set_data([0], [k * w[i]])
        testo.set_text(f"t = {t[i]:.3f} s")
        return linea, punto, testo

    FuncAnimation(fig, aggiorna, frames=len(idx), blit=True).save(nome_file, writer=PillowWriter(fps=20))
    plt.close(fig)
    print(f"  animazione salvata in {nome_file}")


if __name__ == "__main__":
    caso_forza()
    caso_coppia()
    plt.show()
