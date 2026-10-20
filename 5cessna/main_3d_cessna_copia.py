import numpy as np
import scipy.linalg as sl
import matplotlib.pyplot as plt

import jax
jax.config.update("jax_enable_x64", True)
from mac import calcola_mac, matrice_mac

def check(name, ok):
    print(("✅ " if ok else "❌ ") + name + ("" if ok else "  check again"))

np.set_printoptions(precision=3, suppress=True, linewidth=140)
plt.rcParams.update({
    "figure.dpi": 110, "axes.grid": True, "font.size": 13, "axes.titlesize": 15,
    "axes.labelsize": 14, "xtick.labelsize": 12, "ytick.labelsize": 12,
    "legend.fontsize": 12, "lines.linewidth": 2.0, "grid.linewidth": 0.6,
})

# =============================================================================
# DATI
# =============================================================================
l, E, I = 1.8, 70e9, 8.0e-5
m1, m2, m3, m4 = 45.0, 60.0, 120.0, 420.0
masse = np.array([m1, m2, m2, m3, m2, m4, m2, m3, m2, m2, m1])   # 11 masse, da estremità sx a dx
n_nodi = 11

nu = 0.33                          # coefficiente di Poisson alluminio
G  = E / (2 * (1 + nu))            # modulo di taglio  [Pa]

# Cassone rettangolare pieno b x h. Fisso lo spessore h e ricavo la larghezza b
# in modo che il momento d'inerzia flessionale sia I = b h^3 / 12.
h = 0.15                                                    # spessore del cassone [m]
b = 12 * I / h**3                                           # larghezza del cassone [m]
J = b * h**3 * (1/3 - 0.21 * (h/b) * (1 - (h/b)**4 / 12))   # costante torsionale (rettangolo pieno, b > h)
GJ = G * J                                                  # rigidezza torsionale [N m^2]

# Geometria della sezione
c     = 1                          # corda [m]
x_ea  = 0.35 * c                   # asse elastico, misurato dal bordo d'attacco
x_cg  = 0.45 * c                   # baricentro delle masse, misurato dal bordo d'attacco
e_nom = x_cg - x_ea                # distanza baricentro - asse elastico (0.10 c), positiva se il baricentro è dietro
r_a   = 0.25 * c                   # raggio d'inerzia attorno all'asse elastico
I_a   = masse * r_a**2             # momento d'inerzia torsionale [kg m^2]

zeta_el = 0.02                     # smorzamento modale del 2%

print(f"G = {G/1e9:.1f} GPa,  cassone {b:.3f} x {h:.3f} m,  J = {J:.3e} m^4")
print(f"EI = {E*I:.3e} N m^2,  GJ = {GJ:.3e} N m^2,  GJ/EI = {GJ/(E*I):.2f}")
print(f"corda = {c} m,  e = {e_nom:.3f} m,  r_a = {r_a:.3f} m")

# =============================================================================
# MATRICI
# =============================================================================
def assemble_Kb(n_nodi, E, I, l):
    """Flessione (Euler-Bernoulli): gdl w, θ per nodo."""
    N = 2 * n_nodi
    K = np.zeros((N, N))
    ke = E*I/l**3 * np.array([[ 12,    6*l,  -12,    6*l ],
                              [ 6*l, 4*l**2, -6*l, 2*l**2],
                              [-12,   -6*l,   12,   -6*l ],
                              [ 6*l, 2*l**2, -6*l, 4*l**2]])
    for el in range(n_nodi - 1):
        dofs = slice(2*el, 2*el + 4)            # w_e, θ_e, w_e+1, θ_e+1
        K[dofs, dofs] += ke
    return K

def assemble_Kt(n_nodi, GJ, l):
    """Torsione uniforme di De Saint Venant."""
    K = np.zeros((n_nodi, n_nodi))
    ke = GJ / l * np.array([[ 1, -1],
                            [-1,  1]])
    for el in range(n_nodi - 1):
        K[el:el+2, el:el+2] += ke
    return K

# Condensazione di Guyan della matrice legata al comportamento flessionale (lo possiamo fare perchè non ci sono termini di massa legati a θ)
# w: Spostamento verticale; theta: Rotazione flessionale della trave; phi: Rotazione torsionale della sezione
# Questa condensazione è necessaria perchè nella definizione di M le righe e colonne associate alle θ sono tutte zero
Kb = assemble_Kb(n_nodi, E, I, l)   # Kb è una matrice 22x22
iw = np.arange(0, 2*n_nodi, 2)      # gdl associati a spostamenti verticali
it = np.arange(1, 2*n_nodi, 2)      # gdl associati a rotazioni flessionali
Kb_red = Kb[np.ix_(iw, iw)] - Kb[np.ix_(iw, it)] @ np.linalg.solve(Kb[np.ix_(it, it)], Kb[np.ix_(it, iw)])
# La matrice ridotta tiene conto del fatto che le rotazioni della struttura sono legate agli spostamenti. 
# Le righe non vengono "cancellate" ma l'effetto di questo fenomeno viene rappresentato da questa matrice di rigidezza modificata

def assemble_M(e):
    """Matrice di massa condensata 22x22 (anzichè 33x33).
       Abbiamo tolto tutte le righe e colonne associate alle rotazioni della trave nel piano (θ) 
       Il baricentro di ogni massa sta a distanza e dietro l'asse elastico, quindi
       si sposta di (w - e φ). Da qui il termine di accoppiamento -m e."""
    return np.block([[np.diag(masse),       np.diag(-masse * e)],
                     [np.diag(-masse * e),  np.diag(I_a)       ]])

def modello(fattore_GJ=1.0, e=e_nom):
    """Risolve il problema agli autovalori generalizzato. fattore_GJ moltiplica la rigidezza torsionale."""
    Kt = assemble_Kt(n_nodi, fattore_GJ * GJ, l)    # il valore di fattore_GJ serve per scalare la rigidezza torsionale della simulazione corrente
    K  = sl.block_diag(Kb_red, Kt)                  # Viene creata una matrice diangonale mettendo Kb_red e Kt sulla diagonale. Questo perchè non c'è accoppiamento flessione-torsione
    M  = assemble_M(e)                              # Matrice di massa
    lam, Q = sl.eigh(K, M)                          # Q: modi (22 x 22), normalizzati alla massa
    lam = np.clip(lam, 0, None)
    omega = np.sqrt(lam)                            # Pulsazione natuale di ogni modo
    U_t = np.einsum("ir,ij,jr->r", Q[n_nodi:], Kt, Q[n_nodi:])          # Quota di energia di deformazione torsionale di ogni modo (0 = flessione pura, 1 = torsione pura)
    tors = np.divide(U_t, lam, out=np.zeros_like(lam), where=lam > 1e-6 * lam.max())
    return dict(K=K, M=M, Kt=Kt, omega=omega, f=omega/(2*np.pi), Q=Q, tors=tors)

def classify(q, tol=1e-6):
    """La funzione prende in input una forma modale e una tolleranza.
    Il modo è Simmetrico se w e φ sono simmetrici rispetto alla fusoliera, antisimmetrico se entrambi cambiano segno."""
    q = q / np.max(np.abs(q))       # Normalizziamo la forma modale dividendola per il massimo valore delle sue componenti
    w, ph = q[:n_nodi], q[n_nodi:]  # Il vettore modale viene diviso in 2 parti (le prime 11 componenti sono associate a w; le ultime 11 alle rotazioni torsionali)
    if np.allclose(w, w[::-1], atol=tol) and np.allclose(ph, ph[::-1], atol=tol):    return "symmetric"
    if np.allclose(w, -w[::-1], atol=tol) and np.allclose(ph, -ph[::-1], atol=tol):  return "antisymmetric"
    return "?"

def punti_misura(Q):
    """Spostamento verticale al bordo d'attacco (LE) e al bordo d'uscita (TE) di ogni nodo.
    Q contiene sia spostamenti verticali (metri) sia rotazioni torsionali (radianti). Il codice trasforma ogni forma modale nelle deformazioni verticali al LE e TE."""
    w, ph = Q[:n_nodi], Q[n_nodi:]
    w_LE = w + x_ea * ph               # Spostamento verticale LE 
    w_TE = w - (c - x_ea) * ph         # Spostamento verticale TE
    return np.vstack([w_LE, w_TE])     # (22 x n_modi)

# =============================================================================
# 1) CONFIGURAZIONE NOMINALE: modi, controlli, smorzamento, FRF
# =============================================================================
nom = modello()                                 # Analisi usando i parametri nominali (per la configurazione nominale)
f, omega, Q, M, K = nom["f"], nom["omega"], nom["Q"], nom["M"], nom["K"]
n = len(f)

rigid = omega < 1e-3 * omega.max()              # 3 modi rigidi: traslazione, rollio, beccheggio
elastici = np.where(~rigid)[0]

print(f"\nmodi rigidi: {rigid.sum()}")          # Stampa il numero di modi rigidi.       
for r in range(n):
    tipo = "T" if nom["tors"][r] > 0.5 else "F"
    print(f"mode {r+1:2d}:  f = {f[r]:7.2f} Hz   {classify(Q[:, r])}   "
          f"{'rigido' if rigid[r] else tipo}   (energia torsionale {100*nom['tors'][r]:3.0f} %)")

check("K simmetrica", np.allclose(K, K.T))
check("M definita positiva", np.all(np.linalg.eigvalsh(M) > 0))
check("QᵀMQ = I", np.allclose(Q.T @ M @ Q, np.eye(n), atol=1e-8))
check("QᵀKQ = diag(ω²)", np.allclose(Q.T @ K @ Q, np.diag(omega**2), atol=1e-6*omega.max()**2))

zeta = np.where(rigid, 0.0, zeta_el)                        # Smorzamento modale del 2 % sui modi elastici. Smorzamento nullo su quelli rigidi
C = M @ Q @ np.diag(2 * zeta * omega) @ Q.T @ M             # Matrice di smorzamento
check("QᵀCQ diagonale", np.allclose(Q.T @ C @ Q, np.diag(2 * zeta * omega)))

# Plot dei primi 6 modi elastici: flessione w (sopra) e torsione φ (sotto) ---------------------
nodes = np.arange(1, n_nodi + 1)
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
for r in elastici[:6]:
    q = Q[:, r] / np.max(np.abs(Q[:, r]))
    tipo = "T" if nom["tors"][r] > 0.5 else "F"
    lab = f"mode {r+1} ({f[r]:.1f} Hz, {classify(Q[:, r])}-{tipo})"
    ax1.plot(nodes, q[:n_nodi], marker="o", label=lab)
    ax2.plot(nodes, q[n_nodi:], marker="o", label=lab)
for ax in (ax1, ax2):
    ax.axvline(6, color="grey", ls=":", lw=1)
ax1.set_ylabel("w (normalizzato)")
ax2.set_ylabel("φ (normalizzato)")
ax2.set_xticks(nodes)
ax2.set_xlabel("node index (1 = left tip, 6 = fuselage, 11 = right tip)")
ax1.legend(ncol=2, fontsize=9)
plt.tight_layout(); plt.savefig("modi_3d_cessna.png", dpi=150); plt.show(block=False) 

def frf(Q, omega, zeta, i, j, Om):
    """"
    FRF: spostamento w al nodo 4 (motore sx) per forza verticale al nodo 4.
    Q: matrice delle forme modali; omega: vettore delle pulsazioni naturali; zeta: vettore con i rapporti di smorzamento
    i: indice del gdl a cui si misura la risposta; j: indice del gdl a cui si applica la forza; om: vettore delle pulsazioni di eccitazione
    """
    num = Q[i, :] * Q[j, :]
    den = omega**2 - Om[:, None]**2 + 2j * zeta * omega * Om[:, None]
    return (num / den).sum(axis=1)

Om = 2 * np.pi * np.linspace(0.5, 130, 6000)        # 6000 valori di pulsazione equidistanti tra 0.5 e 130 
H = frf(Q, omega, zeta, 3, 3, Om)                   # Calcolo di H per tutti questi valori di pulsazione

#Plot --------------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9, 4))
ax.semilogy(Om / (2*np.pi), np.abs(H))
for r in elastici:
    ax.axvline(f[r], color="grey", ls=":", lw=0.8)
ax.set_xlabel("Frequency [Hz]"); ax.set_ylabel("|w₄ / F₀|  [m/N]")
ax.set_title(f"FRF al nodo 4, ζ = {zeta_el:.0%}")
ax.set_xlim(0, 150)
plt.tight_layout(); plt.savefig("FRF_3d_cessna.png", dpi=150)
plt.show(block=False)

# =============================================================================
# 2) STUDIO PARAMETRICO: GJ DAL 20% AL 200% -> MODE CROSSING E MODE VEERING
# =============================================================================

from matplotlib.collections import LineCollection

fattori = np.linspace(0.2, 2.0, 1001)     # GJ dal 20 % al 200 % del nominale
f_max   = 200                             # [Hz] limite del grafico

def simmetria(q):
    """
    Input: q è una forma modale.
    La funzione restituisce +1 se il modo è simmetrico, -1 se antisimmetrico.
    """
    q_rifl = np.concatenate([q[:n_nodi][::-1], q[n_nodi:][::-1]])                   # modo riflesso rispetto alla fusoliera
    return 1 if np.linalg.norm(q + q_rifl) > np.linalg.norm(q - q_rifl) else -1

# Il seguente ciclo for esegue lo studio parametrico 2 volte andando a cambiare però il valore dell'eccentricità e
for e, nome_file in [(0.0, "sweep_GJ_e0.png"), (e_nom, "sweep_GJ_e010.png")]:
    F, T, MAC = [], [], []                  # 3 liste che si riempiono 1 riga per ogni valore di GJ: frequenze, quote torsionali e MAC dei modi seguiti
    for p, fg in enumerate(fattori):
        res = modello(fattore_GJ=fg, e=e)                               # Problema agli autovalori con GJ scalato ed eccentricità e. Output: K, M, Kt, omega, f=omega/(2*np.pi), Q, tors
        el  = np.where(res["omega"] > 1e-3 * res["omega"].max())[0]     # solo modi elastici (i rigidi sono degeneri)
        phi = punti_misura(res["Q"][:, el])                             # forme espresse come spostamenti LE/TE (22 x n_el)


        if p == 0:                          # Questo è il ciclo che parte alla prima iterazione
            ordine = np.arange(len(el))     # al primo passo i modi si numerano in ordine di frequenza
            mac_ok = np.ones(len(el))       # Alla prima iterazione il mac ha tutti 1 sulla diagonale
            fam    = [simmetria(res["Q"][:, r]) for r in el]          # fam decide se ogni modo è simmetrico (+1) o antisimmetrico (-1)
        else:                               # Questo else è per tutte le altre iterazioni
            # Abbino ogni modo seguito (forma al passo precedente) al modo corrente più simile
            # phi_prec contiene le forme dei modi seguiti al passo precedente;
            # phi contiene le forme al passo attuale, in ordine di frequenza;
            # calcola_mac costruisce la matrice MAC tra le 2 iterazioni;
            # abbinamento_unico=True, assegna a ogni modo seguito il modo corrente più simile, senza usare lo stesso modo corrente due volte.
            mac_ok, ordine = calcola_mac(phi_prec, phi, abbinamento_unico=True)
            mac_ok, ordine = np.asarray(mac_ok), np.asarray(ordine)

        phi_prec = phi[:, ordine]            # forme riordinate: la colonna k è sempre lo stesso modo seguito
        F.append(res["f"][el][ordine]); T.append(res["tors"][el][ordine]); MAC.append(mac_ok)

        if p > 0:
            prima, dopo = np.argsort(F[-2]), np.argsort(F[-1])          # F[-2] sono le frequenze dei modi seguiti al passo precedente, F[-1] quelle al passo attuale
            for k in np.where(prima != dopo)[0]:
                a, b = prima[k], dopo[k]
                if a < b and F[-1][a] < f_max:
                    print(f"e = {e/c:.2f} c | GJ = {fg:.3f}: crossing tra i modi seguiti {a} e {b} "
                          f"({F[-1][a]:.2f} / {F[-1][b]:.2f} Hz)")

    F, T, MAC = np.array(F), np.array(T), np.array(MAC)
    p_min, k_min = np.unravel_index(np.argmin(MAC), MAC.shape)
    print(f"e = {e/c:.2f} c | MAC minimo del tracking = {MAC.min():.3f} "
          f"(modo seguito {k_min}, GJ = {fattori[p_min]:.3f}, {F[p_min, k_min]:.2f} Hz)\n")


    # Plot
    fig, ax = plt.subplots(figsize=(11, 6.5), constrained_layout=True)
    for k in range(F.shape[1]):
        if F[:, k].min() > f_max:                    # salta i modi fuori scala
            continue
        # ramo k: linea colorata punto per punto con l'energia torsionale
        punti = np.column_stack([fattori, F[:, k]]).reshape(-1, 1, 2)
        seg = LineCollection(np.concatenate([punti[:-1], punti[1:]], axis=1),
                            cmap="coolwarm", norm=plt.Normalize(0, 1), linewidths=4)
        seg.set_array(0.5 * (T[:-1, k] + T[1:, k]))
        ax.add_collection(seg)
        ax.plot(fattori, F[:, k], "-" if fam[k] == 1 else "--", color="k", lw=1.0)   # continuo = S, tratteggiato = A

    ax.set_title(f"Frequency value with respect to GJ  (e = {e/c:.2f} c)")
    ax.set_xlabel("GJ / GJ nominal")
    ax.set_ylabel("Frequency [Hz]")
    ax.set_xlim(fattori[0], fattori[-1]); ax.set_ylim(0, f_max)
    ax.plot([], [], "k-", label="symmetric");  ax.plot([], [], "k--", label="antisymmetric")
    ax.legend(loc="upper left")
    fig.colorbar(seg, ax=ax, label="torsional energy  (0 = bending, 1 = torsion)")
    plt.savefig(nome_file, dpi=150)

plt.show()