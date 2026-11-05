"""
Flutter di un profilo alare 2D (2 gdl: plunge h e pitch theta) con il pk, Theodorsen e tracking con MAC.

Formulazione adimensionale:
    q   = [h/b, theta]            (h spostamento verticale positivo verso il basso, theta a cabrare)
    tau = U t / b                 tau è il tempo adimensionale. Usare il tempo adimensionale fa sì che la frequenza calcolata sia automaticamente quella ridotta
    V   = U / (b omega_theta)     velocita' adimensionale

    mu  = m / (pi rho b^2)        rapporto di massa per unità d'apertura adimensionale. Per adimensionalizzarla serve un'area al denominatore quindi si usa quella di un cerchio che come diametro la corda 
    a                             posizione dell'asse elastico in semicorde (dietro il mezzo corda se a > 0) [-1, +1]
    x_theta                       offset del baricentro dietro l'asse elastico, in semicorde
    r2                            raggio d'inerzia al quadrato attorno all'asse elastico, in semicorde^2. Serve per rendere adimensionale il pitch: r^2 = I_theta / (m b^2)
    sigma = omega_h / omega_theta. Questo termine è collegato alla rigidezza delle molle perchè w = sqrt (K / m)

Equazione del moto, q = q_hat e^{p tau}:
    [p^2 Ms + p Cs + Ks/V^2] q = (1/mu) [p^2 Ma2 + p Ma1(k) + Ma0(k)] q
cioe'
    [p^2 A2 + p A1 + A0] q = 0 Dove   A2 = Ms - Ma2/mu,  A1 = Cs - Ma1/mu,  A0 = Ks/V^2 - Ma0/mu

"""

import os
import numpy as np
import jax                              # Jax serve per il mac
import matplotlib.pyplot as plt
from scipy.special import kv            # kv è la funzione di Bessel. Serve per Theodorsen
from scipy.optimize import brentq       # brentq serve a trovare lo zero di una funzione in un intervello dove la funzione cambia di segno

from mac_complex import calcola_mac

jax.config.update("jax_enable_x64", True)   # Precisione doppia in JAX

mac_jit = jax.jit(calcola_mac, static_argnames="abbinamento_unico")     # calcola_mac compilata una sola volta

np.set_printoptions(precision=3, suppress=True, linewidth=140)
plt.rcParams.update({
    "figure.dpi": 110, "axes.grid": True, "font.size": 13, "axes.titlesize": 15,
    "axes.labelsize": 14, "xtick.labelsize": 12, "ytick.labelsize": 12,
    "legend.fontsize": 12, "lines.linewidth": 2.0, "grid.linewidth": 0.6,
})

# ---------------------------------------------------------------------------
# 1. Funzione di Theodorsen
# ---------------------------------------------------------------------------
def theodorsen(k):
    """
    C(k) = K1(ik) / (K0(ik) + K1(ik)), con K0, K1 funzioni di Bessel modificate di seconda specie.
    Per k -> 0 anche C(k) -> 1.
    C(k) -> 0.5 per k -> infinito.

    Input: frequenza ridotta
    Output: funzione di theodorsen C(k)
    """ 
    k = max(k, 1e-8)                # k non può esser 0. Se lo è lo si sostituisce con un numero molto piccolo
    K0 = kv(0, 1j * k)              # Bessel di ordine 0
    K1 = kv(1, 1j * k)              # Bessel di ordine 1
    return K1 / (K0 + K1)


# ---------------------------------------------------------------------------
# 2. Matrici strutturali (adimensionali, costanti)
# ---------------------------------------------------------------------------
def matrici_strutturali(par):
    """
    Input: parametri strutturali
    Output: Matrici di massa, rigidezza e smorzamento della struttura

    Ms : [[1, x_theta], [x_theta, r2]]
    Ks : diag(sigma^2, r2)
    Cs : diag(2 zeta_h sigma, 2 zeta_theta r2)
    """
    Ms = np.array([[1.0, par["x_theta"]], [par["x_theta"], par["r2"]]])                           # Matrice di massa adimensionale. Si ottiene dividendo l’equazione di plunge per m·b e quella di pitch per m·b²
    Ks = np.diag([par["sigma"]**2, par["r2"]])                                                    # Matrice di rigidezza diagonale
    Cs = np.diag([2.0 * par["zeta_h"] * par["sigma"], 2.0 * par["zeta_theta"] * par["r2"]])       # Matrice di smorzamento viscoso (anche questa diagonale)
    return Ms, Ks, Cs


# ---------------------------------------------------------------------------
# 3. Matrici aerodinamiche ottenute con Theodorsen
# ---------------------------------------------------------------------------
def matrici_aero(k, a):
    """
    Questa funzione costruisce le 3 matrici aerodinamiche adimensionali che derivano da Theodorsen (Ma2, Ma1, Ma0)
    
    Input: Frequenza ridotta e posizione dell'asse elastico
    Output: Matrici aerodinamiche

    D'accordo con Theodorsen portanza (positiva verso l'alto) e momento attorno all'asse elastico:
      L    = pi rho b^2 (h'' + U theta' - b a theta'') + 2 pi rho U b C(k) [h' + U theta + b(1/2 - a) theta']
      M_ea = pi rho b^2 [b a h'' - U b (1/2 - a) theta' - b^2 (1/8 + a^2) theta''] + 2 pi rho U b^2 (a + 1/2) C(k) [h' + U theta + b(1/2 - a) theta']
    
    => [-L b/(m U^2) ; M_ea/(m U^2)] * mu = [p^2 Ma2 + p Ma1 + Ma0] q
    """

    C = theodorsen(k)       # Costruzione della matrice di Theodorsen
    e = 0.5 - a             # distanza tra asse elastico e punto a 3/4 corda (che è in 0.5), in semicorde
    f = a + 0.5             # distanza tra centro aerodinamico (1/4 corda) e asse elastico, in semicorde

    # Le forze di Theodorsen sono polinomi in p di grado 2.
    # Facendo cambi di variabili e raccogliendo in base al grado di p (p^0, p^1, p^2) si ottengono le seguenti 3 matrici:

    Ma2 = np.array([[-1.0, a],
                    [a, -(1.0 / 8.0 + a**2)]], dtype=complex)               # Termini di massa apparente. è la parte di aria accellerata insieme al profilo
    Ma1 = np.array([[-2.0 * C, -1.0 - 2.0 * C * e],
                    [2.0 * f * C, -e + 2.0 * f * C * e]], dtype=complex)    # Termini di smorzamento aerodinamico
    Ma0 = np.array([[0.0, -2.0 * C],
                    [0.0, 2.0 * f * C]], dtype=complex)                     # Rigidezza aerodinamica
    return Ma2, Ma1, Ma0


# ---------------------------------------------------------------------------
# 4. Problema agli autovalori con state space approach
# ---------------------------------------------------------------------------
def autovalori(V, k, par, Ms, Ks, Cs):
    """
    Si parte da:            [p^2 (Ms - Ma2 / mu) + p (Cs/v - Ma1/mu) + (Ks/V^2 - Ma0/mu)] q = 0
    Che si riscrive come:   [p^2 A2 + p A1 + A0] q = 0 
    Questo è un problema quadratico agli autovalori (perchè c'è p^2). 
    L'idea è quindi quella di trasformarlo in un problema lineare agli autovalori

    In forma di stato:      z = [q; p q],   [[0, I], [-A2^-1 A0, -A2^-1 A1]] z = p z

    Con C(k) complessa gli autovalori NON sono coppie coniugate: si tengono i 2 con Im(p) maggiore,
    che sono quelli fisici (k > 0). Gli altri 2 sono la "copia coniugata", e il loro autovettore
    avrebbe un MAC alto con quello fisico: vanno scartati prima del tracking.

    Output: autovalori e forme modali
    """
    mu = par["mu"]
    Ma2, Ma1, Ma0 = matrici_aero(k, par["a"])       # Calcolo delle matrici aerodinamiche per il valore di frequenza ridotta corrente
    A2 = Ms - Ma2 / mu
    A1 = Cs / V - Ma1 / mu
    A0 = Ks / V**2 - Ma0 / mu

    A2inv = np.linalg.inv(A2)                       # Definisco l' inversa di A2 (che devo usare nella 2° riga della formulazione di stato)
    A = np.block([[np.zeros((2, 2)), np.eye(2)],
                  [-A2inv @ A0, -A2inv @ A1]])      # State space approach con z = [q; pq]
    
    p_tutti, z_tutti = np.linalg.eig(A)             # Risoluzione del sistema state space 4x4. Output: 4 autovalori e 4 autovettori

    scelti = np.argsort(p_tutti.imag)[-2:]          
    # Prima vengono ordinati gli autovalori in base alla dimensione della loro parte immaginaria. Dopo i 2 autovalori con Im(p) piu' grande vengono presi e gli altri ignorati
    # Si fa così perchè con C(k) complessa, A non è reale e gli autovalori non sono coppie coniugate.
    # I due autovalori con Im(p) > 0 sono i modi fisici, visto che k > 0. Gli altri due sono “specchi” con frequenza negativa. Vanno scartati perchè senno danno problemi con il MAC
    
    p = p_tutti[scelti]                             # Vengono tenuti solo 2 autovalori su 4
    phi = z_tutti[:2, scelti]                       # Vengono anche presi i 2 autovettori relativi su 4
    phi = phi / np.linalg.norm(phi, axis=0)         # Gli autovettori vengono adimensionalizzati
    return p, phi


# ---------------------------------------------------------------------------
# 5. Iterazione p-k. Avviene a una velocita' fissata e separatamente per entrambi i modi
# ---------------------------------------------------------------------------
def pk_una_velocita(V, k_iniz, phi_rif, par, Ms, Ks, Cs, tol=1e-10, max_iter=100, storia=None):
    """
    A una V fissata, per ciascuno dei 2 modi, si itera su k finché k = Im(p).
    A ogni iterazione il MAC sceglie quale dei 2 autovalori appartiene al modo che stai seguendo.

    Input: velocità V, k di partenza dei 2 modi, vettori di riferimento riguardanti k e phi (alla velocità precedente), parametri e matrici strutturali, tolleranza su k e num max di iterazioni
    storia: a ogni iterazione aggiunge una riga con V, modo, numero di iterazione, k vecchio, k nuovo, |Δk|, MAC e p.

    Output: autovalori ed autovettori dei modi (solo 2 e non 4), valore del mac, valore di k, iterazioni necessarie
    """
    n_modi = phi_rif.shape[1]                           # Numero di modi
    p_out = np.zeros(n_modi, dtype=complex)             # Array vuoto per salvare autovalore
    phi_out = np.zeros((2, n_modi), dtype=complex)      # Array vuoto per salvare forma
    k_out = np.zeros(n_modi)                            # Array vuoto per salvare k
    mac_out = np.zeros(n_modi)                          # Array vuoto per salvare mac
    it_out = np.zeros(n_modi, dtype=int)                # Array vuoto per salvare iterazione

    for j in range(n_modi):                             # Ciclo sul numero dei modi. Ognuno ha la sua frequenza e il suo C(k)
        k = k_iniz[j]                                   # k di partenza del modo j
        for it in range(1, max_iter + 1):               # Ciclo delle iterazioni pk
            p, phi = autovalori(V, k, par, Ms, Ks, Cs)  # Estraggo autovalore ed autovettore del modo j con C(k) dove k = k_corrente
            mac_tr, idx = mac_jit(phi_rif, phi, abbinamento_unico=True)     # MAC tra i 2 riferimenti e i 2 modi correnti
            c = int(idx[j])                             # c è l'indice dell'autovalore legato al modo j

            k_nuovo = max(p[c].imag, 1e-8)              # la nuova frequenza ridotta è la parte immaginaria dell’autovalore del modo. Il max fa sì che k sia 0 o negativo

            if storia is not None:                      # registro dell'iterazione (solo se richiesto)
                storia.append({"V": V, "modo": j, "it": it, "k": k, "k_nuovo": k_nuovo,
                               "dk": abs(k_nuovo - k), "mac": float(mac_tr[j]), "p": p[c]})

            if abs(k_nuovo - k) < tol * max(1.0, k):    # test di convergenza per verificare che k non cambia più
                k = k_nuovo
                break
            k = k_nuovo                                 # Aggiorna k se la convergenza non è stata raggiunta
        else:
            print(f"  Attenzione: p-k non convergente per il modo {j} a V = {V:.4f}")

        # I risultati del modo j vengono salvati nella colonna j
        p_out[j] = p[c]
        phi_out[:, j] = phi[:, c]
        k_out[j] = k
        mac_out[j] = float(mac_tr[j])
        it_out[j] = it

    return p_out, phi_out, k_out, mac_out, it_out


# ---------------------------------------------------------------------------
# 6. Ciclo sulle velocita' e ricerca del flutter
# ---------------------------------------------------------------------------
def studio_flutter(par, V_vec, mac_minimo=0.9, verbose=True):
    """
    par   : dizionario dei parametri (mu, a, x_theta, r2, sigma, zeta_h, zeta_theta)
    V_vec : velocita' adimensionali V = U/(b omega_theta), crescenti, con V_vec[0] > 0

    Questa funzione fa 4 cose:
    1. calcola i modi della struttura nel vuoto (servono come punto di partenza)
    2. scorre le velocità dalla più bassa alla più alta, chiamando pk_una_velocita a ognuna e passando il testimone da una velocità alla successiva;
    3. ricava dai risultati le frequenze e gli smorzamenti;
    4. cerca dove uno smorzamento cambia segno e calcola con precisione la velocità di flutter.

    Output: dizionario con p, k, omega/omega_theta, g, MAC per ogni velocita' e modo,
            e la lista dei punti di flutter trovati (V_F, k_F, omega_F/omega_theta, modo).
    """
    Ms, Ks, Cs = matrici_strutturali(par)                   # Creazione delle matrici strutturali

    w2, phi0 = np.linalg.eig(np.linalg.solve(Ms, Ks))       # Modi della sola struttura: Ks phi = omega^2 Ms phi (no aerodinamica)
    ordine = np.argsort(w2.real)                            # Ordina i modi in funzione dell' autovalore (dal più basso al più alto)
    omega0 = np.sqrt(w2.real[ordine])                       # Valore della frequenza
    phi_rif = phi0[:, ordine].astype(complex)               # Forme modali
    k_iniz = omega0 / V_vec[0]                              # k adimensionalizzata: k = omega b / U = (omega/omega_theta) / V

    nV, n_modi = len(V_vec), 2                              # Numero di velocità e di modi

    # Tabelle dei risultati: P=autovalori, PHI=forme, Kred=frequenze ridotte, MAC= valori del MAC
    # 1 riga per velocità e 1 colonna per modo della struttura
    P = np.zeros((nV, n_modi), dtype=complex)
    PHI = np.zeros((nV, 2, n_modi), dtype=complex)
    Kred = np.zeros((nV, n_modi))
    MAC = np.zeros((nV, n_modi))
    IT = np.zeros((nV, n_modi), dtype=int)             # numero di iterazioni p-k per velocità e modo
    storia = []                                         # registro di tutte le iterazioni

    for i, V in enumerate(V_vec):                                                   # i serve per scrivere nella riga giusta delle tabelle. V indica il valore della velocità
        p, phi, k, mac, it = pk_una_velocita(V, k_iniz, phi_rif, par, Ms, Ks, Cs, storia=storia)    # Risolve il pk alla velocità  V. Estrae autovalori, autovettori e frequenza della struttura con aerodinamica per una certa velocità
        P[i], PHI[i], Kred[i], MAC[i], IT[i] = p, phi, k, mac, it                              # Metto i valori dentro dei vettori per vedere come variano al variare della velocità
        if verbose and mac.min() < mac_minimo:
            print(f"  attenzione: MAC = {mac.min():.3f} a V = {V:.4f} -> possibile scambio, ridurre il passo dV")
        # Se il MAC del tracking è sceso sotto 0.9, il modo è cambiato molto tra una velocità e l’altra. Può essere uno scambio, quindi viene stampato un avviso
        
        phi_rif, k_iniz = phi, k                    # Le forme e frequenze appena trovate diventano i riferimenti per riconoscere i modi alal velocità successiva e le ipotesi iniziali di k alla velocità successiva

    omega = Kred * V_vec[:, None]                   # Frequenza adimensionale: Omega_maiuscolo = omega/omega_theta = k V
    g = 2.0 * P.real / np.maximum(P.imag, 1e-12)    # smorzamento g del p-k: g= 2*Re(p) / Im(p). Se g<0 --> Modo stabile ; Se g>0 --> Modo instabile

    # Il Flutter avviene quando Re(p) passa da negativo a positivo tra V_i e V_{i+1}. Per trovare il punto esatto si usa brentq
    flutter = []                                    # Lista vuota dove salvare i punti di flutter

    for j in range(n_modi):                         # Per ogni modo viene cercato dove la parte reale passa da negativa a positiva
        for i in np.where((P.real[:-1, j] < 0) & (P.real[1:, j] >= 0))[0]:      # il ciclo considera solo le zone dove si passa da configurazione stabile ad instabile
            def re_p(V, i=i, j=j):
                p, _, _, _, _ = pk_una_velocita(V, Kred[i], PHI[i], par, Ms, Ks, Cs)    # estraggo autovalore (sia parte reale che positiva)
                return p[j].real  
                                                                  # Considero solo la parte reale
            VF = brentq(re_p, V_vec[i], V_vec[i + 1], xtol=1e-10)                       # Brentq trova lo 0 di re_p nell' intervallo [Vi ; Vi+1] 

            _, _, kF, _, _ = pk_una_velocita(VF, Kred[i], PHI[i], par, Ms, Ks, Cs)      # Nel punto esatto che ha trovato Brentq viene ricalcolata la frequenza ridotta 

            flutter.append({"V_F": VF, "k_F": kF[j], "omega_F": kF[j] * VF, "modo": j})     # Il punto di flutter viene salvato come un dizionario che contiene la velocità, frequenza ridotta, frequenza vera e modo di flutter

    flutter.sort(key=lambda d: d["V_F"])            # I punti di flutter vengono salvati per velocità crescente. Così da poter individuare il 1° ( il più critico)

    return {"V": V_vec, "p": P, "phi": PHI, "k": Kred, "omega": omega, "g": g,
            "mac": MAC, "iter": IT, "storia": storia, "omega0": omega0, "flutter": flutter}



# ---------------------------------------------------------------------------
# 7. Velocita' di divergenza
# ---------------------------------------------------------------------------
def divergenza(par):
    """
    La divergenza è un'instabilità STATICA: un autovalore attraversa lo zero sull'asse reale (p = 0),
    quindi k = 0 e C(0) = 1. 
    
    Conta quindi solo la rigidezza e non la massa:
 
        (Ks/V^2 - Ma0(0)/mu) q = 0   ->   Ma0(0) q = (mu/V^2) Ks q
  
    Se a <= -1/2 (asse elastico sul quarto di corda o davanti) non c'e' divergenza.
 
    Input: dizionario dei parametri
    Output: dizionario con V_D e forma deformata [h/b, theta] (normalizzata a theta = 1), oppure None
    """
    _, Ks, _ = matrici_strutturali(par)                 # Viene estratta la sola matrice di rigidezza
    f = par["a"] + 0.5                                  # distanza centro aerodinamico - asse elastico, in semicorde
    Ma0 = np.array([[0.0, -2.0],
                    [0.0, 2.0 * f]])                    # Ma0 di matrici_aero con C = 1
 
    lam, forme = np.linalg.eig(np.linalg.solve(Ks, Ma0))        # Ks^-1 Ma0 x = lambda x, con lambda = mu/V^2
    lam = lam.real                                              # Viene estratta la sola parte reale degli autovalori
    validi = np.where(np.isfinite(lam) & (lam > 1e-12))[0]      # servono lambda reali e positivi (V^2 > 0)

    if len(validi) == 0:
        return None                                     # nessuna divergenza
 
    i = validi[np.argmax(lam[validi])]                  # lambda massimo -> V_D minima
    V_D = np.sqrt(par["mu"] / lam[i])                   # Definizione della velocità di divergenza
    forma = forme[:, i].real
    forma = forma / forma[1]                            # normalizzata a theta = 1
    return {"V_D": V_D, "forma": forma}
 

# --------------------------------------------------------------------------------------------------
# 8. GRAFICI
# --------------------------------------------------------------------------------------------------
def grafici(ris, titolo="", file=None, div=None):
    """
    Tre figure separate: diagramma V-omega, diagramma V-g e luogo delle radici.

    Input: dizionario dei risultati di studio_flutter, titolo (parametri del caso), nome del file
    Output: le 3 figure
    """

    V = ris["V"]
    nomi = ["mode 1 (Plunge)", "mode 2 (Pitch)"]

    # Figura 1: diagramma V-omega ----------------

    fig1, ax1 = plt.subplots()
    for j in range(2):
        ax1.plot(V, ris["omega"][:, j], label=nomi[j])
    for f in ris["flutter"]:
        ax1.plot(f["V_F"], f["omega_F"], "ko")
        ax1.annotate(f"V_F = {f['V_F']:.4f}", (f["V_F"], f["omega_F"]),
                     xytext=(8, 8), textcoords="offset points")
    if div is not None:
        ax1.axvline(div["V_D"], color="k", ls="--", lw=1.2, label=f"divergence V_D = {div['V_D']:.4f}")
    
    ax1.set_xlabel(r"$V = U/(b\,\omega_\theta)$")
    ax1.set_ylabel(r"$\omega/\omega_\theta$")
    ax1.set_title(r"Diagram V-$\omega$")
    ax1.legend()

    # Figura 2: diagramma V-g ----------------
    fig2, ax2 = plt.subplots(figsize=(10, 6), layout="constrained")
    for j in range(2):
        ax2.plot(V, ris["g"][:, j], label=nomi[j])
    for f in ris["flutter"]:
        ax2.plot(f["V_F"], 0.0, "ko")
        ax2.annotate(f"V_F = {f['V_F']:.4f}", (f["V_F"], 0.0),
                     xytext=(8, 8), textcoords="offset points")
    ax2.axhline(0.0, color="grey", lw=0.8)              # g = 0: confine tra stabile e instabile
    # asse di g limitato: lo smorzamento del modo di plunge diventa molto grande e schiaccia il resto
    if div is not None:
        ax2.axvline(div["V_D"], color="k", ls="--", lw=1.2, label=f"divergence V_D = {div['V_D']:.4f}")

    ax2.set_ylim(max(ris["g"].min(), -1.5), max(ris["g"].max(), 0.0) + 0.2)
    ax2.set_xlabel(r"$V = U/(b\,\omega_\theta)$")
    ax2.set_ylabel("g = 2 Re(p)/Im(p)")
    ax2.set_title("Diagram V-g   ( If g < 0 -> Stable system)")
    ax2.legend()

    #  Figura 3: luogo delle radici ----------------
    # Si usa l'autovalore riferito a omega_theta, s/omega_theta = p*V, e non p (riferito a U/b):
    # con p la scala dei tempi cambierebbe con la velocita' e il luogo verrebbe schiacciato al crescere di V.
    #   Re(p V) = tasso di smorzamento / omega_theta  (< 0 stabile),   Im(p V) = omega / omega_theta
    fig3, ax3 = plt.subplots(figsize=(10, 6), layout="constrained")
    s = ris["p"] * V[:, None]                           # autovalori s/omega_theta, una colonna per modo
    for j in range(2):
        linea, = ax3.plot(s[:, j].real, s[:, j].imag, label=nomi[j])
        colore = linea.get_color()                      # stesso colore del modo negli altri grafici
        ax3.plot(s[0, j].real, s[0, j].imag, "o", color=colore, mfc="none")     # cerchio = prima velocita'
        ax3.plot(s[-1, j].real, s[-1, j].imag, "s", color=colore, mfc="none")   # quadrato = ultima velocita'
    for f in ris["flutter"]:
        ax3.plot(0.0, f["omega_F"], "ko")               # al flutter Re(s) = 0 e Im(s) = omega_F/omega_theta
        ax3.annotate(f"V_F = {f['V_F']:.4f}", (0.0, f["omega_F"]),
                     xytext=(8, 8), textcoords="offset points")
    if div is not None:
        ax3.plot(0.0, 0.0, "kD", mfc="none", ms=9)      # alla divergenza l'autovalore passa per l'origine: s = 0
        ax3.annotate(f"V_D = {div['V_D']:.4f}", (0.0, 0.0),
                     xytext=(8, -16), textcoords="offset points")
    ax3.axvline(0.0, color="grey", lw=0.8)              # asse immaginario = confine di stabilita'
    ax3.set_xlabel(r"Re$(s)/\omega_\theta$ = Re$(p)\,V$   (if Re$(s) < 0 \Rightarrow$ Stable mode)")
    ax3.set_ylabel(r"Im$(s)/\omega_\theta$")
    ax3.set_title(f"Root Locus, V ranges from {V[0]:.2f} (o) to {V[-1]:.2f} (□)")
    ax3.legend()

    figure = [fig1, fig2, fig3]
    if titolo:
        for fig in figure:
            fig.suptitle(titolo, fontsize=11)
    if file:
        base, ext = os.path.splitext(file)
        for nome, fig in zip(["V_omega", "V_g", "root_locus"], figure):
            fig.savefig(f"{base}_{nome}{ext or '.png'}", dpi=150, bbox_inches="tight")
            print(f"salvata: {base}_{nome}{ext or '.png'}")

    return figure

 # ----------------------------------------------------------------------------------------------
 # ESEMPIO 
 # ----------------------------------------------------------------------------------------------
if __name__ == "__main__":
    par = {
        "mu": 20.0,          # rapporto di massa m/(pi rho b^2)
        "a": -1.0 / 5.0,     # asse elastico (semicorde dal mezzo corda)
        "x_theta": 1.0 / 10.0,
        "r2": 6.0 / 25.0,
        "sigma": 2.0 / 5.0,  # omega_h / omega_theta
        "zeta_h": 0.0,       # smorzamento strutturale viscoso (rapporto di smorzamento)
        "zeta_theta": 0.0,
    }
    V_vec = np.arange(0.05, 3.0, 0.01)

    print(f"C(0.1) = {theodorsen(0.1):.4f}")
    ris = studio_flutter(par, V_vec)
    print(f"Frequenze nel vuoto omega/omega_theta: {ris['omega0']}")
    print(f"MAC minimo lungo il tracking: {ris['mac'].min():.6f}")


    IT = ris["iter"]
    print(f"Iterazioni p-k totali: {IT.sum()},  max per modo: {IT.max(axis=0)},  media per modo: {IT.mean(axis=0).round(2)}")
    V_vis = 2.18                                         # velocità di cui stampare il dettaglio
    print(f"Dettaglio iterazioni a V = {V_vis}:")
    print("  modo  it        k_vecchio        k_nuovo       |dk|        MAC")
    for d in ris["storia"]:
        if abs(d["V"] - V_vis) < 1e-9:
            print(f"  {d['modo']+1:4d} {d['it']:3d}  {d['k']:15.10f} {d['k_nuovo']:15.10f}  {d['dk']:9.2e}  {d['mac']:.8f}")
    for f in ris["flutter"]:
        print(f"Flutter (modo {f['modo'] + 1}): V_F = {f['V_F']:.4f}, k_F = {f['k_F']:.4f}, "
              f"omega_F/omega_theta = {f['omega_F']:.4f}")
    if not ris["flutter"]:
        print("Nessun flutter nell'intervallo di velocita'.")

    # Divergenza ----------------
    div = divergenza(par)
    if div is None:
        print("Nessuna divergenza: asse elastico sul quarto di corda o davanti (a <= -1/2).")
    else:
        V_D_analitica = np.sqrt(par["mu"] * par["r2"] / (1.0 + 2.0 * par["a"]))
        print(f"Divergenza: V_D = {div['V_D']:.4f}  (formula chiusa: {V_D_analitica:.4f}),  "
              f"forma [h/b, theta] = {div['forma']}")
        if V_vec[-1] > div["V_D"]:
            print(f"  attenzione: V_vec arriva a {V_vec[-1]:.2f} > V_D. Vicino a V_D la frequenza del pitch "
                  f"tende a zero e il tracking p-k diventa inaffidabile.")
 
    # Instabilita' critica = quella che arriva prima
    candidati = [("flutter", f["V_F"]) for f in ris["flutter"]]
    if div is not None:
        candidati.append(("divergenza", div["V_D"]))
    if candidati:
        tipo, V_crit = min(candidati, key=lambda c: c[1])
        print(f"Instabilita' critica: {tipo} a V = {V_crit:.4f}")
 
    grafici(ris, "mu = 20, a = -1/5, x_theta = 1/10, r2 = 6/25, sigma = 2/5",
            file="flutter_pk_mac.png", div=div)
    plt.show()
