import os                               # Serve per gestire cartelle e percosi dei files
import csv                              # Serve per scrivere file csv 
import numpy as np
import scipy.linalg as sl
import matplotlib.pyplot as plt

import jax
jax.config.update("jax_enable_x64", True)     # JAX di default lavora in float32: forzo la doppia precisione
from mac import calcola_mac, matrice_mac


np.set_printoptions(precision=3, suppress=True, linewidth=140)
plt.rcParams.update({
    "figure.dpi": 110, "axes.grid": True, "font.size": 13, "axes.titlesize": 15,
    "axes.labelsize": 14, "xtick.labelsize": 12, "ytick.labelsize": 12,
    "legend.fontsize": 12, "lines.linewidth": 2.0, "grid.linewidth": 0.6,
})

def check(name, ok):
    print(("✅ " if ok else "❌ ") + name + ("" if ok else "  check again"))

# =============================================================================
# Configurazione di riferimento
# =============================================================================
RIF = dict(l=1.8, E=70e9, I=8.0e-5, m1=45.0, m2=60.0, m3=120.0, m4=420.0)

n_nodi    = 11
ZETA_EL   = 0.02            # smorzamento modale dei modi elastici
CARTELLA  = "risultati"     # cartella di output
N_CASUALI = 10              # numero di simulazioni casuali
SEME      = 0               # seme del generatore casuale


# =============================================================================
# Vincoli della variazione casuale
# =============================================================================
L_VAR       = 0.15              # l  : ±15 %
E_MIN, E_MAX = 68e9,73e9        # E  : 68e9, 73e9
I_VAR       = 0.15              # I  : ±15 %
M1_MIN, M1_MAX = 15.0, 45.0     # m1 : serbatoio d'estremità vuoto / pieno
M2_VAR      = 0.20              # m2 : ±20 %
M3_VAR      = 0.20              # m3 : ±20 %
M4_VAR      = 0.20              # m4 : ±20 %


def genera_parametri(rng):
    """Estrae una configurazione casuale, simmetrica"""
    l  = RIF["l"] * rng.uniform(1 - L_VAR, 1 + L_VAR)
    E  = rng.uniform(E_MIN, E_MAX)
    I  = RIF["I"] * rng.uniform(1 - I_VAR, 1 + I_VAR)
    m1 = rng.uniform(M1_MIN, M1_MAX)
    m2 = RIF["m2"] * rng.uniform(1 - M2_VAR, 1 + M2_VAR)
    m3 = RIF["m3"] * rng.uniform(1 - M3_VAR, 1 + M3_VAR)
    m4 = RIF["m4"] * rng.uniform(1 - M4_VAR, 1 + M4_VAR)

    return dict(l=l, E=E, I=I, m1=m1, m2=m2, m3=m3, m4=m4)

# =============================================================================
# Funzioni del modello
# =============================================================================
def assemble_K(n_nodi, E, I, l):
    N = 2 * n_nodi
    K = np.zeros((N, N))
    ke = E*I/l**3 * np.array([[ 12,    6*l,  -12,    6*l ],
                              [ 6*l, 4*l**2, -6*l, 2*l**2],
                              [-12,   -6*l,   12,   -6*l ],
                              [ 6*l, 2*l**2, -6*l, 4*l**2]])
    for e in range(n_nodi - 1):
        dofs = slice(2*e, 2*e + 4)          # w_e, θ_e, w_e+1, θ_e+1
        K[dofs, dofs] += ke
    return K

def classify(v, tol=1e-6):
    if np.allclose(v, v[::-1], atol=tol):  return "symmetric"
    if np.allclose(v, -v[::-1], atol=tol): return "antisymmetric"
    return "?"

def frf(W, omega, zeta, i, j, Om):
    """Spostamento w al nodo i per forza unitaria armonica al nodo j."""
    num = W[i, :] * W[j, :]
    den = omega**2 - Om[:, None]**2 + 2j * zeta * omega * Om[:, None]
    return (num / den).sum(axis=1)

# =============================================================================
# Simulazione di una configurazione
# =============================================================================
def simula(p, k, W_rif=None, cartella=CARTELLA, verbose=True):
    """Analisi modale + smorzamento + FRF della configurazione p.
       Salva modi_cessna_k.png, FRF_cessna_k.png e risultati_cessna_k.npz.
       W_rif: modi elastici di riferimento (solo w) per il MAC; se None si usa la configurazione stessa.
       p: Dizionario dei parametri
       k: Numero della simulazione
       W_rif: Modi di riferimento
    """
    os.makedirs(cartella, exist_ok=True)    # Questa riga crea la cartella in cui vengono salvati i risultati

    # Valori delle variabili per la simulazione corrente
    l, E, I = p["l"], p["E"], p["I"]
    m1, m2, m3, m4 = p["m1"], p["m2"], p["m3"], p["m4"]

    masse = np.array([m1, m2, m2, m3, m2, m4, m2, m3, m2, m2, m1])
    m = np.zeros(2 * n_nodi); m[0::2] = masse      # inerzia rotazionale nulla sui θ
    M = np.diag(m)                                 # Creazione della matrice di massa
    K = assemble_K(n_nodi, E, I, l)                # Creazione della matrice di rigidezza

    # Condensazione di Guyan
    iw = np.arange(0, 2*n_nodi, 2); it = iw + 1
    K_ww = K[np.ix_(iw, iw)] 
    K_wt = K[np.ix_(iw, it)]
    K_tw = K[np.ix_(it, iw)]
    K_tt = K[np.ix_(it, it)]
    M_ww = M[np.ix_(iw, iw)]
    K_red = K_ww - K_wt @ np.linalg.solve(K_tt, K_tw)   # Matrice di rigidezza ridotta di Guyan

    # Problema agli autovalori generalizzato
    lam, W = sl.eigh(K_red, M_ww)
    lam = np.clip(lam, 0, None)
    omega = np.sqrt(lam)    # Pulsazione w
    f = omega / (2*np.pi)   # frequenza f
    Theta = -np.linalg.solve(K_tt, K_tw @ W)
    Phi = np.zeros((2*n_nodi, n_nodi)); Phi[iw, :] = W; Phi[it, :] = Theta
    tipo = [classify(W[:, r]) for r in range(n_nodi)]                       # Ciclo for compatto

    # Smorzamento modale
    rigid = omega < 1e-3 * omega.max()
    elastici = np.where(~rigid)[0]
    zeta = np.where(rigid, 0.0, ZETA_EL)                        # Lo smorzamento è 0 dove il modo è rigido e =0.02 dove è elastico
    C_red = M_ww @ W @ np.diag(2 * zeta * omega) @ W.T @ M_ww   # Matrice di smorzamento

    if verbose:
        print(f"\n=== Simulazione {k} ===  " + "  ".join(f"{c}={v:.4g}" for c, v in p.items()))
        for r in range(n_nodi):
            print(f"mode {r+1:2d}:  f = {f[r]:7.2f} Hz   {tipo[r]}")
        check("WᵀM_wwW = I", np.allclose(W.T @ M_ww @ W, np.eye(n_nodi), atol=1e-8))
        check("WᵀK_redW = diag(ω²)", np.allclose(W.T @ K_red @ W, np.diag(omega**2), atol=1e-6*omega.max()**2))
        check("ΦᵀMΦ = I", np.allclose(Phi.T @ M @ Phi, np.eye(n_nodi), atol=1e-8))
        check("WᵀCW diagonale", np.allclose(W.T @ C_red @ W, np.diag(2 * zeta * omega)))

    W_el = W[:, elastici]       # Il MAC definito in questo modo prende solo le colonne dei modi elastici. Quindi una matrice 11x9
    if W_rif is None:
        W_rif = W_el
    mac_mat = np.asarray(matrice_mac(W_rif, W_el))          # Calcola la matrice MAC 9x9 della funzione
    mac_tr, idx = calcola_mac(W_rif, W_el)                  # Output della funzione: MAC del modo abbinato e indice di abbinamento
    mac_tr, idx = np.asarray(mac_tr), np.asarray(idx)
    inversione = bool(np.any(idx != np.arange(len(idx))))
    if verbose:
        print("MAC tracciato:", np.round(mac_tr, 4))
        print("Inversione dei modi!" if inversione else "Nessuna inversione dei modi")

    # Plot dei primi 5 modi elastici
    nodes = np.arange(1, n_nodi + 1)
    fig, ax = plt.subplots(figsize=(9, 4))
    markers = ["o", "s", "D", "v", "^"]
    for j, r in enumerate(elastici[:5]):
        phi = W[:, r] / np.max(np.abs(W[:, r]))
        phi = phi * np.sign(phi[-1]) if phi[-1] != 0 else phi
        ax.plot(nodes, phi, marker=markers[j], label=f"mode {r+1} ({f[r]:.2f} Hz)")
    ax.axvline(6, color="grey", ls=":", lw=1)
    ax.set_xticks(nodes)
    ax.set_xlabel("node index (1 = left tip, 6 = fuselage, 11 = right tip)")
    ax.set_ylabel("normalised displacement")
    ax.set_title(f"Modi – simulazione {k}")
    ax.legend(ncol=3, fontsize=8, loc="lower center")
    plt.tight_layout()
    fig.savefig(os.path.join(cartella, f"modi_cessna_{k}.png"), dpi=150)
    plt.close(fig)

    # FRF
    Om = 2 * np.pi * np.linspace(0.5, 130, 6000)
    H_left = frf(W, omega, zeta, 3, 3, Om)
    H_both = H_left + frf(W, omega, zeta, 3, 7, Om)

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.semilogy(Om / (2*np.pi), np.abs(H_left), label="forza solo motore sx")
    ax.semilogy(Om / (2*np.pi), np.abs(H_both), "--", label="forza su entrambi i motori (in fase)")
    for r in elastici:
        ax.axvline(f[r], color="grey", ls=":", lw=0.8)
    ax.set_xlabel("Frequenza [Hz]")
    ax.set_ylabel("|w₄ / F₀|  [m/N]")
    ax.set_title(f"FRF al nodo 4 – simulazione {k}, ζ = {ZETA_EL:.0%}")
    ax.legend()
    plt.tight_layout()
    fig.savefig(os.path.join(cartella, f"FRF_cessna_{k}.png"), dpi=150)
    plt.close(fig)

    # Salvataggio numerico
    np.savez(os.path.join(cartella, f"risultati_cessna_{k}.npz"),
             **p, f=f, omega=omega, W=W, Theta=Theta, Phi=Phi, tipo=np.array(tipo),
             zeta=zeta, elastici=elastici, mac_matrice=mac_mat, mac_tracciato=mac_tr,
             idx=idx, inversione=inversione, Om=Om, H_left=H_left, H_both=H_both)

    return dict(k=k, parametri=p, f=f, W=W, W_el=W_el, Phi=Phi, tipo=tipo, elastici=elastici,
                mac_matrice=mac_mat, mac_tracciato=mac_tr, idx=idx, inversione=inversione)

# =============================================================================
# Studio: riferimento + configurazioni casuali
# =============================================================================
def param_var(n_casuali=N_CASUALI, seme=SEME, cartella=CARTELLA):
    rif = simula(RIF, 1, cartella=cartella)                 # simulazione 1 = riferimento
    risultati = [rif]
    rng = np.random.default_rng(seme)
    for k in range(2, n_casuali + 2):                       # simulazioni 2 … 11
        p = genera_parametri(rng)
        risultati.append(simula(p, k, W_rif=rif["W_el"], cartella=cartella))

    # Riepilogo CSV
    el = rif["elastici"]
    with open(os.path.join(cartella, "riepilogo.csv"), "w", newline="") as fcsv:
        wr = csv.writer(fcsv, delimiter=";")
        wr.writerow(["sim"] + list(RIF.keys()) + [f"f{r+1}_Hz" for r in el]
                    + ["MAC_min", "inversione", "abbinamento (modi rif -> correnti)"])
        for r in risultati:
            abb = " ".join(f"{el[i]+1}->{r['elastici'][j]+1}" for i, j in enumerate(r["idx"]))
            wr.writerow([r["k"]] + [f"{r['parametri'][c]:.6g}" for c in RIF]
                        + [f"{r['f'][i]:.3f}" for i in r["elastici"]]
                        + [f"{r['mac_tracciato'].min():.4f}", r["inversione"], abb])


if __name__ == "__main__":
    param_var()