"""
Flutter dell'ala di Goland 3D.

Modello:
    Struttura    trave a sbalzo con flessione + torsione, elementi finiti con cubiche di Hermite per h e funzioni lineari per theta, 3 gdl per nodo [h, beta = h', theta]
    Aerodinamica Theodorsen a strisce
    Flutter      Riduzione sui primi n_modi modi nel vuoto e PK con tracking MAC

Convenzioni:
    y in [0, ell]   coordinata lungo l'apertura, incastro in y = 0
    h(y, t)         spostamento verticale dell'asse elastico, positivo verso il basso
    theta(y, t)     rotazione torsionale, positiva a cabrare
    a               posizione dell'asse elastico in semicorde dietro il mezzo corda
    x_theta         offset del baricentro dietro l'asse elastico, in semicorde
    tau = U t / b   tempo adimensionale, soluzione e^{p tau}, frequenza ridotta k = Im(p) = omega b / U

Equazione di flutter in coordinate modali d = Phi eta:
    [p^2 A2 + p A1(k) + A0(k)] eta = 0
    A2 = I - pi rho b^2 S2
    A1 = (b/U) C - pi rho b^2 S1(k)
    A0 = (b/U)^2 diag(omega^2) - pi rho b^2 S0(k)
dove Sr = Phi^T [ (Mar)hh Shh + b (Mar)ht Sht + b (Mar)th Sth + b^2 (Mar)tt Stt ] Phi

"""

from functools import partial

import numpy as np
import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
import matplotlib.pyplot as plt
from scipy.special import kv            # funzioni di Bessel modificate di seconda specie, per Theodorsen
from scipy.optimize import brentq       # zero di una funzione in un intervallo con cambio di segno

jax.config.update("jax_enable_x64", True)   # Precisione doppia in JAX

np.set_printoptions(precision=4, suppress=True, linewidth=140)
plt.rcParams.update({
    "figure.dpi": 110, "axes.grid": True, "font.size": 13, "axes.titlesize": 15,
    "axes.labelsize": 14, "xtick.labelsize": 12, "ytick.labelsize": 12,
    "legend.fontsize": 12, "lines.linewidth": 2.0, "grid.linewidth": 0.6,
})


# ---------------------------------------------------------------------------
# 1. Dati dell'ala
# ---------------------------------------------------------------------------
def parametri_goland(**modifiche):
    """
    Dati nominali dell'ala di Goland.

    Input: eventuali modifiche ai valori di default
    Output: dizionario dei parametri, con le grandezze derivate b, a, x_theta, S_theta         
    """
    par = {
        "ell": 6.096,           # semiapertura [m]
        "c": 1.8288,            # corda [m]
        "EI": 9.77e6,           # rigidezza flessionale [N m^2]
        "GJ": 0.99e6,           # rigidezza torsionale [N m^2]
        "m": 35.71,             # massa per unita' di apertura [kg/m]
        "I_theta": 8.64,        # inerzia torsionale attorno all'asse elastico per unita' di apertura [kg m]
        "x_ea": 0.33,           # posizione asse elastico, (a c/3 dal LE)
        "x_cg": 0.43,           # posizione baricentro, ( a 0.43c dal LE)
        "rho": 1.02,            # densita' dell'aria [kg/m^3]

        "zeta": 0.0,            # rapporto di smorzamento strutturale modale, uguale per tutti i modi (0 = C nulla)

    }
    par.update(modifiche)                                       # Viene aggiornato il dizionario dei parametri in funzione delle modifiche effettuate
    par["b"] = par["c"] / 2.0                                   # b = c /2 è la semicorda
    par["a"] = 2.0 * par["x_ea"] - 1.0                          # a è la posizione dell'asse elastico (posizione misurata in semicorde) dietro metà della corda
    par["x_theta"] = 2.0 * (par["x_cg"] - par["x_ea"])          # x_theta è la distanza tra EA e BC. Positiva quando il BC è dietro l' EA.
    par["S_theta"] = par["m"] * par["b"] * par["x_theta"]       # S_theta è il momento statico per unita' di apertura [kg]
    
    return par


# ---------------------------------------------------------------------------
# 2. Elemento finito: funzioni di forma e matrici elementari
# ---------------------------------------------------------------------------
def funzioni_forma(s, l):
    """
    Questa funzione definisce le funzioni di forma dell'elemento e le deriva rispetto a y.
    Viene usata la coordinata s [0, 1] (y = ls).

    Input: s, lunghezza dell'elemento l
    Output: N_h, N_h', N_h'' e N_theta, N_theta'
    """
    Nh = jnp.array([1 - 3 * s**2 + 2 * s**3, l * (s - 2 * s**2 + s**3), 3 * s**2 - 2 * s**3, l * (-s**2 + s**3)])       # Interpolazione cubica (con Hermite) per comportamento flessionale
    dNh = jnp.array([-6 * s + 6 * s**2, l * (1 - 4 * s + 3 * s**2), 6 * s - 6 * s**2, l * (-2 * s + 3 * s**2)]) / l
    d2Nh = jnp.array([-6 + 12 * s, l * (-4 + 6 * s), 6 - 12 * s, l * (-2 + 6 * s)]) / l**2

    Nt = jnp.array([1 - s, s])          # Interpolazione lineare per comportamento torsionale
    dNt = jnp.array([-1.0, 1.0]) / l

    return Nh, dNh, d2Nh, Nt, dNt


def matrici_elementari(l):
    """
    Funzione che scrive le matrici elementari SENZA proprietà fisiche (EI e GJ).

    Kb  = int N_h''^T N_h'' dy        , va moltiplicata per EI
    Kt  = int N_theta'^T N_theta' dy  , va moltiplicata per GJ

    Shh = int N_h^T N_h dy
    Sht = int N_h^T N_theta dy
    Stt = int N_theta^T N_theta dy 

    Input: lunghezza dell'elemento l
    Output: Matrici Kb, Kt, Shh, Sht, Stt
    """
    Kb = jnp.array([[12, 6 * l, -12, 6 * l],
                    [6 * l, 4 * l**2, -6 * l, 2 * l**2],
                    [-12, -6 * l, 12, -6 * l],
                    [6 * l, 2 * l**2, -6 * l, 4 * l**2]]) / l**3
    Kt = jnp.array([[1.0, -1.0], [-1.0, 1.0]]) / l

    Shh = l / 420.0 * jnp.array([[156, 22 * l, 54, -13 * l],
                                 [22 * l, 4 * l**2, 13 * l, -3 * l**2],
                                 [54, 13 * l, 156, -22 * l],
                                 [-13 * l, -3 * l**2, -22 * l, 4 * l**2]])
    Sht = l * jnp.array([[7 / 20, 3 / 20],
                         [l / 20, l / 30],
                         [3 / 20, 7 / 20],
                         [-l / 30, -l / 20]])
    Stt = l / 6.0 * jnp.array([[2.0, 1.0], [1.0, 2.0]])

    return {"Kb": Kb, "Kt": Kt, "Shh": Shh, "Sht": Sht, "Stt": Stt}


def matrici_elementari_gauss(l, n_gauss=4):
    """
    Questa funzione calcola le matrici elementari usando la quadratura di Gauss. Serve come controllo.
    Con 4 punti la quadratura è esatta in questo problema.

    Input: lunghezza dell'elemento e numero di Gauss points
    Output: Matrici elementari
    """
    s_g, w_g = np.polynomial.legendre.leggauss(n_gauss)         # Questa funzione di numpy restituisce: coordinate dei punti di Gauss (s_g) e i rispettivi pesi (w_g)
    s_g = 0.5 * (s_g + 1.0)                                     # Con il comando di sopra i punti di Gauss sono definiti in [-1, 1]. Con questa riga di codice, invece, passano a [0, 1]
    w_g = jnp.asarray(0.5 * w_g * l)                            # Noi abbiamo che  y = ls -> dy = l ds. 

    Nh, dNh, d2Nh, Nt, dNt = jax.vmap(funzioni_forma, in_axes=(0, None))(jnp.asarray(s_g), l)   # Le funzioni di forma e le loro derivate vengono calcolate in tutti i punti di Gauss
    integra = lambda A, B: jnp.einsum("g,gi,gj->ij", w_g, A, B)                                 # integra è una funzione che riceve 2 matrici o array (A,B) e ne calcola un integrale pesato

    return {"Kb": integra(d2Nh, d2Nh), "Kt": integra(dNt, dNt), "Shh": integra(Nh, Nh),
            "Sht": integra(Nh, Nt), "Stt": integra(Nt, Nt) }


# ---------------------------------------------------------------------------
# 3. Assemblaggio e vincoli
# ---------------------------------------------------------------------------
def assembla(par, n_el):
    """
    Questa funzione assembla le matrici globali e toglie i gdl dell'incastro.

    Ordine dei gdl: d = [h_0, beta_0, theta_0, h_1, beta_1, theta_1, ...]

    Input: parametri della struttura e numero di elementi
    Output: Dizionario con K, M, le quattro matrici Shh, Sht, Sth, Stt e le coordinate y dei nodi.
    """
    l = par["ell"] / n_el                                                   # Viene definita la lunghezza di ogni elemento
    Me = matrici_elementari(l)                                              # Qui dentro abbiamo: Kb, Kt, Shh, Sht, Stt
    n_dof = 3 * (n_el + 1)
    e = jnp.arange(n_el)
    gdl_h = jnp.stack([3 * e, 3 * e + 1, 3 * e + 3, 3 * e + 4], axis=1)     # (n_el, 4) indici di [h1, beta1, h2, beta2]
    gdl_t = jnp.stack([3 * e + 2, 3 * e + 5], axis=1)                       # (n_el, 2) indici di [theta1, theta2]

    def somma(blocco, righe, colonne):
        # Questa funzione riceve in input la matrice elementare e la posizione di questa.
        # Prima crea la matrice G di dimensione pari al numero di gdl del sistema.
        # Dopodichè riempie G aggiungendo le matrici elementari dove necessario
        G = jnp.zeros((n_dof, n_dof))
        return G.at[righe[:, :, None], colonne[:, None, :]].add(jnp.broadcast_to(blocco, (n_el,) + blocco.shape))

    G = {
        "Kb": somma(Me["Kb"], gdl_h, gdl_h),
        "Kt": somma(Me["Kt"], gdl_t, gdl_t),
        "Shh": somma(Me["Shh"], gdl_h, gdl_h),
        "Sht": somma(Me["Sht"], gdl_h, gdl_t),
        "Stt": somma(Me["Stt"], gdl_t, gdl_t),
    }
    G["Sth"] = G["Sht"].T                                       # S_theta_h = S_h_theta^T anche a livello globale

    # G è un dizionario costituito da tutte le matrici (globali) della struttura

    G = {nome: A[3:, 3:] for nome, A in G.items()}              # Vengono tolte le righe e colonne del nodo 0 (dove c'è l'incastro)

    K = par["EI"] * G["Kb"] + par["GJ"] * G["Kt"]
    M = (par["m"] * G["Shh"] + par["S_theta"] * (G["Sht"] + G["Sth"])
         + par["I_theta"] * G["Stt"] )
    return {"K": K, "M": M, "Shh": G["Shh"], "Sht": G["Sht"], "Sth": G["Sth"], "Stt": G["Stt"],
            "y": np.linspace(0.0, par["ell"], n_el + 1), "n_el": n_el}


# ---------------------------------------------------------------------------
# 4. Modi nel vuoto
# ---------------------------------------------------------------------------
def modi_nel_vuoto(fem, par, n_modi=None):
    """
    Questa funzione risolve K phi = omega^2 M phi con modi normalizzati rispetto la massa (phi^T M phi = I) .

    JAX non risolve il problema agli autovalori generalizzato. Serve Cholesky per ottenere la formulazione standard.

    Output: dizionario con omega [rad/s] crescenti, Phi (colonne = modi) e quota cinetica torsionale di ogni modo
    """
    K, M = fem["K"], fem["M"]
    L = jnp.linalg.cholesky(M)                                  # L è una matrice tale che: M = L L^T --> K phi = lambda L L^T phi
    X = jsl.solve_triangular(L, K, lower=True)                  # Viene definite la matrice X = L^-1 K
    A = jsl.solve_triangular(L, X.T, lower=True)                # Viene definita la matrice A = L^-1 K L^-T (dato che K è simmetrica K^T = K)
    A = 0.5 * (A + A.T)                                         # Viene garantita la simmetria esatta di A
    w2, Y = jnp.linalg.eigh(A)                                  # Problema agli autovalori standard
    Phi = jsl.solve_triangular(L.T, Y, lower=False)             # phi = L^-T y. phi sono gli autovalori della struttura (normalizzati sulla massa)

    if n_modi is not None:
        w2, Phi = w2[:n_modi], Phi[:, :n_modi]                  # Si tengono solo i primi n_modi autovalori ed autovettori

    # Segno: la componente di modulo massimo di ogni modo e' positiva (solo estetica, il MAC non ne risente)
    piu_grande = Phi[jnp.argmax(jnp.abs(Phi), axis=0), jnp.arange(Phi.shape[1])]
    Phi = Phi * jnp.sign(piu_grande)

    T_h = par["m"] * jnp.einsum("ij,ik,kj->j", Phi, fem["Shh"], Phi)                    # Per ogni modo viene calcolata la parte di en. cinetica dovuta alla flessione
    T_t = par["I_theta"] * jnp.einsum("ij,ik,kj->j", Phi, fem["Stt"], Phi)              # Per ogni modo viene calcolata la parte di en. cinetica dovuta alla torsione
    return {"omega": jnp.sqrt(w2), "Phi": Phi, "quota_torsionale": T_t / (T_h + T_t)}


def nomi_modi(quota_torsionale):
    """
    Questa funzione attribusice il nome ai modi.
    Il modo è "torsione" se la quota di en. cinetica torsionale è > 50 %
    Altrimenti il modo è "flessione" se la quota di en. cinetica flessionale è > 50 %
    """
    n_f = n_t = 0                           # Due contatori inizializzati a 0 (uno per contare i modi flessionali e l'altro per i torsionali)
    nomi = []                               # Lista vuota dove vengono salvati i nomi
    for q in np.asarray(quota_torsionale):
        if q > 0.5:
            n_t += 1                        # Incremento del contatore delle torsioni
            nomi.append(f"{n_t}ª torsione")
        else:
            n_f += 1                        # Incremento del contatore della flessione
            nomi.append(f"{n_f}ª flessione")
    return nomi


# ---------------------------------------------------------------------------
# 5. Funzione di Theodorsen in JAX
# ---------------------------------------------------------------------------
def theodorsen_np(k):
    """
    C(k) = K1(ik) / (K0(ik) + K1(ik))
    K0 e K1 sono funzioni di Bessel modificate di seconda specie.
    Per k -> 0 anche C(k) -> 1.
    C(k) -> 0.5 per k -> infinito.

    Input: frequenza ridotta
    Output: funzione di theodorsen C(k)
    """ 
    k = np.maximum(np.asarray(k, dtype=float), 1e-8)               # k non può esser 0. Se lo è lo si sostituisce con un numero molto piccolo
    K0 = kv(0, 1j * k)              # Bessel di ordine 0
    K1 = kv(1, 1j * k)              # Bessel di ordine 1
    return np.asarray(K1 / (K0 + K1), dtype=np.complex128)

def derivata_theodorsen(k):
    """
    La derivata della funzione di theodorsen si può calcolare a mano. è pari a:
    C'(k) = i (K1^2 - K0^2 - K0 K1 / z) / (K0 + K1)^2   dove   z = ik
    
    Si ricava a partire da C = K1/(K0 + K1)
    """
    k = np.maximum(np.asarray(k, dtype=float), 1e-8)               # k non può esser 0. Se lo è lo si sostituisce con un numero molto piccolo
    z = 1j * k
    K0, K1 = kv(0, z), kv(1, z)
    return np.asarray (1j * (K1**2 - K0**2 - K0 * K1 / z) / (K0 + K1)**2, dtype=np.complex128)


@jax.custom_jvp
def theodorsen(k):
    """
    Funzione di Theodorsen utilizzabile dentro jit, vmap e lax.while_loop.
    """
    return jax.pure_callback(theodorsen_np, jax.ShapeDtypeStruct(jnp.shape(k), jnp.complex128), k,
                             vmap_method="broadcast_all")


@theodorsen.defjvp
def _theodorsen_jvp(primali, tangenti):
    (k,), (dk,) = primali, tangenti
    dC = jax.pure_callback(derivata_theodorsen, jax.ShapeDtypeStruct(jnp.shape(k), jnp.complex128), k,
                           vmap_method="broadcast_all")
    return theodorsen(k), dC * dk


# ---------------------------------------------------------------------------
# 6. Matrici aerodinamiche della striscia
# ---------------------------------------------------------------------------
def matrici_aero(k, a):
    """
    [-L; M] = pi rho b^2 U^2 E [p^2 Ma2 + p Ma1 + Ma0] E [h; theta],   E = diag(1/b, 1)

    Input: Frequenza ridotta k e posizione dell' EA 
    Output: 3 matrici aerodinamiche (Ma2, Ma1, Ma0)
    """
    C = theodorsen(k)
    e = 0.5 - a                 # Distanza asse elastico - 3/4 corda, in semicorde
    f = 0.5 + a                 # Distanza 1/4 corda - asse elastico, in semicorde

    Ma2 = jnp.array([[-1.0, a], [a, -(1.0 / 8.0 + a**2)]], dtype=jnp.complex128)            # Massa apparente (non dipende da k)
    Ma1 = jnp.array([[-2.0 * C, -1.0 - 2.0 * C * e], [2.0 * f * C, -e + 2.0 * f * C * e]])  # Smorzamento aerodinamica 
    Ma0 = jnp.array([[0.0 * C, -2.0 * C], [0.0 * C, 2.0 * f * C]])                          # Rigidezza aerodinamica
    return Ma2, Ma1, Ma0


def combina_strisce(Ma, S, b):
    """
    Le forze aerodinamiche di striscia vengono integrate lungo l'apertura.
    
        S_r = (Ma)hh Shh + b (Ma)ht Sht + b (Ma)th Sth + b^2 (Ma)tt Stt
    
    S e' un dizionario con Shh, Sht, Sth, Stt (globali o già proiettate sui modi).
    """
    return Ma[0, 0] * S["Shh"] + b * Ma[0, 1] * S["Sht"] + b * Ma[1, 0] * S["Sth"] + b**2 * Ma[1, 1] * S["Stt"]


# ---------------------------------------------------------------------------
# 7. Modello modale
# ---------------------------------------------------------------------------
def modello_modale(par, n_el=40, n_modi=6):
    """
    Assembla le matrici, calcola i modi (senza aerodinamica) e proietta le matrici geometriche sui modi:
        S_rs_modale = Phi^T S_rs Phi   (reali, indipendenti da U e k)
    Con la normalizzazione sulla massa: Phi^T M Phi = I e Phi^T K Phi = diag(omega^2).

    L' idea è quella di descrivere la deformazione dell' ala non con 2*n_nodi valori nodali ma come somma di poche forme note.
    
    I modi hanno due proprietà di ortogonalità: phi^T M phi = I e phi^T K phi diag (omega_i ^2)
    Grazie a queste 2 proprietà se non c'è aerodinamica le equazioni sono disaccoppiate.
    Le matrici aerodinamiche S^cap sono invece piene

    Quindi: La struttura da sola è un insieme di oscillatori indipendenti e l'aria li accoppia. Il flutter nasce quando questo accoppiamento aerodinamico estrae energia dal flusso.


    Output: modello ridotto, modello FEM completo e i modi della struttura
    """
    fem = assembla(par, n_el)                       # Basandosi sul numero di el. e sui parametri del problema vengono costruite K, M e le matrici S globali (nel caso di 40el sono matrici 120x120)
    modi = modi_nel_vuoto(fem, par, n_modi)         # Viene risolto il problema agli autovalori e vengono trattenuti solo i primi n_modi della struttura (SENZA aerodinamica). Si ottengono matrici 3*n_nodix n_modi
    Phi = modi["Phi"]                               # Viene estratta la matrice dei modi
    proietta = lambda S: Phi.T @ S @ Phi            # S^cap = phi^T S phi. Le matrici passano da 3*nodi x 3*nodi a n_modixn_modi
    
    mod = {                                         # Questo è il dizionario del modello ridotto
        "omega": modi["omega"],
        "zeta": jnp.broadcast_to(jnp.asarray(par["zeta"], dtype=float), modi["omega"].shape),
        "Shh": proietta(fem["Shh"]), "Sht": proietta(fem["Sht"]),
        "Sth": proietta(fem["Sth"]), "Stt": proietta(fem["Stt"]),
        "b": par["b"], "rho": par["rho"], "a": par["a"]
    }
    return mod, fem, modi


def matrici_flutter(U, k, mod):
    """
    Input: Velocità aria, frequenza ridotta e dizionario del modello ridotto
    Output: Matrici A2, A1(k), A0(k) dell'equazione di flutter in coordinate modali: A_r ^cap = phi^T A_r phi
    
    Lo smorzamento strutturale è modale: Phi^T C Phi = diag(2 zeta omega).
    I modi sono normalizzati rispetto la massa.
    """
    b = mod["b"]                                                    # Semicorda dell'ala
    Ma2, Ma1, Ma0 = matrici_aero(k, mod["a"])                       # Le 3 matrici aerodinamiche ridotte alla frequenza ridotta k
    n = mod["omega"].shape[0]                                       # Numero di modi

    A2 = jnp.eye(n) - jnp.pi * mod["rho"] * b**2 * combina_strisce(Ma2, mod, b)                                             # eye(n) sarebbe phi^T M phi = I
    A1 = (b / U) * jnp.diag(2.0 * mod["zeta"] * mod["omega"]) - jnp.pi * mod["rho"] * b**2 * combina_strisce(Ma1, mod, b)
    A0 = (b / U) ** 2 * jnp.diag(mod["omega"] ** 2) - jnp.pi * mod["rho"] * b**2 * combina_strisce(Ma0, mod, b)
    return A2, A1, A0


# ---------------------------------------------------------------------------
# 8. Problema agli autovalori e MAC
# ---------------------------------------------------------------------------
def autovalori(U, k, mod):
    """
    La forma di stato si può scrivere:

        [[0, I], [-A2^-1 A0, -A2^-1 A1]] z = p z    dove    z = [eta; p eta]:
    
    La matrice è 2nm * 2nm ed ha 2nm autovalori.
    
    Si tengono gli nm autovalori con parte immaginaria piu' grande e i corrispondenti autovettori ridotti.

    Input: velocità del flusso, frequenza ridotta e dizionario dell modello ridotto
    Output: autovalori e forme modali
    """
    A2, A1, A0 = matrici_flutter(U, k, mod)
    n = A2.shape[0]
    A = jnp.block([[jnp.zeros((n, n)), jnp.eye(n)],
                   [-jnp.linalg.solve(A2, A0), -jnp.linalg.solve(A2, A1)]])     # Viene costruita la matrice di stato
    p_tutti, z_tutti = jnp.linalg.eig(A)                                        # Vengono estratti tutti i 2nm autovalori ed autovettori di A 
    scelti = jnp.argsort(p_tutti.imag)[-n:]                                     # Vengono tenuti solo gli autovalori con parte Immaginaria posiiva
    p = p_tutti[scelti]
    eta = z_tutti[:n, scelti]
    eta = eta / jnp.linalg.norm(eta, axis=0)                                    # Normalizzazione
    return p, eta


def matrice_mac(phi_rif, phi_corr):
    """
    Questa funzione crea la matrice MAC (complessa)

    Input: modi della configurazione di riferimento e della configurazione corrente:
    Output: MAC complesso: |phi_r^H phi_m|^2 / ((phi_r^H phi_r)*(phi_m^H phi_m)), matrice (N x M). 
    """
    numeratore = jnp.abs(phi_rif.conj().T @ phi_corr) ** 2
    norma_rif = jnp.sum(jnp.abs(phi_rif) ** 2, axis=0)
    norma_corr = jnp.sum(jnp.abs(phi_corr) ** 2, axis=0)
    return numeratore / (norma_rif[:, None] * norma_corr[None, :])


def abbinamento_mac(phi_rif, phi_corr):
    """
    Abbinamento unico si fissa la coppia con MAC massimo, si eliminano la sua riga e la sua colonna e si ripete N volte.

    Input: phi della configurazione precedente e phi della configurazione corrente
    Output: MAC dei modi abbinati (N,) e indice idx (N,) del modo corrente abbinato a ogni riferimento.
    """
    mac = matrice_mac(phi_rif, phi_corr)                # Viene costruita la matrice mac
    lavoro = jax.lax.stop_gradient(mac)                 # la scelta dell'abbinamento non ha derivata
    N, n_col = mac.shape                                # Numero di righe e colonne del MAC
    idx = jnp.zeros(N, dtype=int)                       # Vettore di numeri interi dove viene salvato l'indice del modo abbinato
    for _ in range(N):
        pos = jnp.argmax(lavoro)
        i, j = pos // n_col, pos % n_col
        idx = idx.at[i].set(j)
        lavoro = lavoro.at[i, :].set(-1.0).at[:, j].set(-1.0)
    return mac[jnp.arange(N), idx], idx                 # MAC di ogni coppia abbinata e vettore degli abbinamenti


# ---------------------------------------------------------------------------
# 9. Iterazione p-k a velocita' fissata
# ---------------------------------------------------------------------------
@partial(jax.jit, static_argnames=("tol", "max_iter"))
def pk_una_velocita(U, k_iniz, eta_rif, mod, tol=1e-10, max_iter=100):
    """
    Per ogni modo j, alla velocita' U, si itera su k finche' k = Im(p_j). 
    A ogni iterazione il MAC sceglie l'autovalore del modo j.
    I modi sono indipendenti: si usa jax.vmap sui modi e lax.while_loop per l'iterazione.

    Input: velocità del flusso U, frequenza ridott k di partenza, riferimenti eta_rif (n x n, colonne = modi), modello modale ridotto
    Output: p (n,), eta (n x n, colonne = modi), k (n,), MAC (n,), iterazioni (n,), convergenza (n,)
    """
    n = k_iniz.shape[0]

    def un_modo(j):
        def continua(stato):
            it, k, dk = stato[0], stato[1], stato[2]
            return (it < max_iter) & (dk >= tol * jnp.maximum(1.0, k))

        def passo(stato):
            it, k = stato[0], stato[1]
            p, eta = autovalori(U, k, mod)                  # autovalori con C(k) del modo j
            mac, idx = abbinamento_mac(eta_rif, eta)
            c = idx[j]                                      # autovalore abbinato al modo j
            k_nuovo = jnp.maximum(p[c].imag, 1e-8)
            return it + 1, k_nuovo, jnp.abs(k_nuovo - k), p[c], eta[:, c], mac[j]

        stato0 = (jnp.array(0), k_iniz[j], jnp.array(jnp.inf), jnp.array(0j),
                  jnp.zeros(n, dtype=jnp.complex128), jnp.array(0.0))
        it, k, dk, p, eta, mac = jax.lax.while_loop(continua, passo, stato0)
        return p, eta, k, mac, it, dk < tol * jnp.maximum(1.0, k)

    p, eta, k, mac, it, conv = jax.vmap(un_modo)(jnp.arange(n))
    return p, eta.T, k, mac, it, conv


@partial(jax.jit, static_argnames=("tol", "max_iter"))
def scansione_velocita(U_vec, k_iniz, eta_rif, mod, tol=1e-10, max_iter=100):
    """
    p-k su tutte le velocita' con lax.scan: k e forme trovate a U_i sono il punto di partenza e i
    riferimenti MAC a U_{i+1} (sezione 10.3).
    """
    def passo(stato, U):
        k, eta = stato
        p, eta_n, k_n, mac, it, conv = pk_una_velocita(U, k, eta, mod, tol=tol, max_iter=max_iter)
        return (k_n, eta_n), (p, eta_n, k_n, mac, it, conv)

    _, uscite = jax.lax.scan(passo, (k_iniz, eta_rif), U_vec)
    return uscite


def rapporto_singolare(U, k, mod):
    """Controllo al flutter (sezione 10.3): sigma_min / sigma_max di F = -k^2 A2 + i k A1 + A0."""
    A2, A1, A0 = matrici_flutter(U, k, mod)
    s = jnp.linalg.svd(-k**2 * A2 + 1j * k * A1 + A0, compute_uv=False)
    return float(s[-1] / s[0])


# ---------------------------------------------------------------------------
# 10. Scansione in velocita' e ricerca del flutter
# ---------------------------------------------------------------------------
def studio_flutter(mod, U_vec, mac_minimo=0.9, verbose=True):
    """
    1. alla prima velocita' k_j = omega_j b / U_0 e riferimenti eta_j = e_j (modi nel vuoto);
    2. p-k a ogni velocita' (scansione_velocita);
    3. omega = k U / b [rad/s], sigma = Re(p) U / b [1/s], g = 2 Re(p) / Im(p);
    4. flutter dove Re(p_j) passa da negativo a positivo, raffinato con brentq.

    Output: dizionario con i risultati per ogni velocita' e modo e la lista dei punti di flutter
    """
    U_vec = np.asarray(U_vec, dtype=float)
    b = mod["b"]
    n = mod["omega"].shape[0]
    k0 = mod["omega"] * b / U_vec[0]
    eta0 = jnp.eye(n, dtype=jnp.complex128)

    P, ETA, Kred, MAC, IT, CONV = map(np.asarray, scansione_velocita(jnp.asarray(U_vec), k0, eta0, mod))

    if verbose:
        for i, j in zip(*np.where(~CONV)):
            print(f"  attenzione: p-k non convergente per il modo {j + 1} a U = {U_vec[i]:.2f} m/s")
        if MAC.min() < mac_minimo:
            i, j = np.unravel_index(np.argmin(MAC), MAC.shape)
            print(f"  attenzione: MAC = {MAC[i, j]:.3f} (modo {j + 1}, U = {U_vec[i]:.2f} m/s) -> ridurre il passo")

    omega = Kred * U_vec[:, None] / b
    sigma = P.real * U_vec[:, None] / b
    g = 2.0 * P.real / np.maximum(P.imag, 1e-12)

    flutter = []
    for j in range(n):
        for i in np.where((P.real[:-1, j] < 0) & (P.real[1:, j] >= 0))[0]:
            def re_p(U, i=i, j=j):
                return float(pk_una_velocita(U, Kred[i], ETA[i], mod)[0][j].real)

            U_F = brentq(re_p, U_vec[i], U_vec[i + 1], xtol=1e-10)
            _, eta, k, _, _, _ = pk_una_velocita(U_F, Kred[i], ETA[i], mod)
            k_F = float(k[j])
            flutter.append({"U_F": U_F, "k_F": k_F, "omega_F": k_F * U_F / b, "modo": j,
                            "eta_F": np.asarray(eta[:, j]), "sigma_ratio": rapporto_singolare(U_F, k_F, mod)})
    flutter.sort(key=lambda f: f["U_F"])

    return {"U": U_vec, "p": P, "eta": ETA, "k": Kred, "omega": omega, "sigma": sigma, "g": g,
            "mac": MAC, "iter": IT, "conv": CONV, "omega0": np.asarray(mod["omega"]), "flutter": flutter}


# ---------------------------------------------------------------------------
# 11. Divergenza
# ---------------------------------------------------------------------------
def divergenza(par, fem):
    """
    Per p -> 0 si ha K=0 e C(0) = 1. 
    Kq = pi rho U^2 S0(0) q --> S0(0) q = lambda K q    dove    lambda = 1 / (pi rho U^2)

    Output: dizionario con U_D, U_D della formula chiusa, q_d, forma theta(y) (normalizzata a 1 all'estremita'), o None
    """
    b, rho = par["b"], par["rho"]

    f = 0.5 + par["a"]
    Ma0 = jnp.array([[0.0, -2.0], [0.0, 2.0 * f]])                  # Matrice Ma0 con C = 1
    S0 = combina_strisce(Ma0, fem, b)
    lam, forme = np.linalg.eig(np.asarray(jnp.linalg.solve(fem["K"], S0)))
    validi = np.where(np.isfinite(lam.real) & (lam.real > 1e-12) & (np.abs(lam.imag) < 1e-9 * np.abs(lam.real)))[0]
    if len(validi) == 0:
        return None
    i = validi[np.argmax(lam.real[validi])]
    U_D = np.sqrt(1.0 / (np.pi * rho * lam.real[i]))                # da lambda = 1 / (pi rho U^2)
    q_D = 0.5 * rho * U_D**2

    e_ac = b * f                                                   # braccio del centro aerodinamico
    q_D_chiusa = (np.pi / (2.0 * par["ell"])) ** 2 * par["GJ"] / (par["c"] * e_ac * 2.0 * np.pi )
    U_D_chiusa = np.sqrt(2.0 * q_D_chiusa / rho)


    theta = np.concatenate([[0.0], forme[2::3, i].real])           # theta ai nodi (con l'incastro)
    return {"U_D": float(U_D), "U_D_chiusa": float(U_D_chiusa), "q_D": float(q_D), "theta": theta / theta[-1]}


# ---------------------------------------------------------------------------
# 12. Forma lungo l'apertura
# ---------------------------------------------------------------------------
def forma_lungo_apertura(d):
    """
    Questa funzione serve per i grafici.
    Prende un vettore di gdl (senza incastro) e lo "spacchetta" in h, beta e theta ai nodi. 
    Chiaramente gli spostamtni al nodo di radice sono nulli.
    """
    d = np.concatenate([np.zeros(3, dtype=np.asarray(d).dtype), np.asarray(d)])
    return d[0::3], d[1::3], d[2::3]            # il ::3 significa "ogni 3"


# ---------------------------------------------------------------------------
# 13. Grafici
# ---------------------------------------------------------------------------
def grafici(ris, modi, fem, par, div=None, titolo="", file=None, n_grafico=None):
    """
    Quattro figure: diagramma V-omega, diagramma V-g, luogo delle radici (s = p U / b) e forma del modo di flutter.
    n_grafico: quanti modi disegnare (None = tutti quelli tracciati).
    """
    U = ris["U"]
    n = ris["omega"].shape[1] if n_grafico is None else n_grafico
    nomi = nomi_modi(modi["quota_torsionale"])
    fl = ris["flutter"]
    div_in_scala = div is not None and div["U_D"] <= U[-1]

    # Figura 1: V-omega
    fig1, ax1 = plt.subplots(figsize=(10, 6), layout="constrained")
    for j in range(n):
        ax1.plot(U, ris["omega"][:, j], label=f"mode {j + 1} ({nomi[j]})")
    for f in fl:
        ax1.plot(f["U_F"], f["omega_F"], "ko")
        ax1.annotate(f"U_F = {f['U_F']:.2f} m/s\nω_F = {f['omega_F']:.2f} rad/s", (f["U_F"], f["omega_F"]),
                     xytext=(8, 8), textcoords="offset points")
    if div_in_scala:
        ax1.axvline(div["U_D"], color="k", ls="--", lw=1.2, label=f"divergenza U_D = {div['U_D']:.1f} m/s")
    ax1.set_xlabel("U [m/s]")
    ax1.set_ylabel("ω [rad/s]")
    ax1.set_title("Diagram V-ω")
    ax1.legend()

    # Figura 2: V-g
    fig2, ax2 = plt.subplots(figsize=(10, 6), layout="constrained")
    for j in range(n):
        ax2.plot(U, ris["g"][:, j], label=f"mode {j + 1} ({nomi[j]})")
    for f in fl:
        ax2.plot(f["U_F"], 0.0, "ko")
        ax2.annotate(f"U_F = {f['U_F']:.2f} m/s", (f["U_F"], 0.0), xytext=(8, 8), textcoords="offset points")
    ax2.axhline(0.0, color="grey", lw=0.8)
    if div_in_scala:
        ax2.axvline(div["U_D"], color="k", ls="--", lw=1.2, label=f"divergenza U_D = {div['U_D']:.1f} m/s")
    g = ris["g"][:, :n]
    ax2.set_ylim(max(g.min(), -0.5), max(g.max(), 0.0) + 0.1)    # la 1ª flessione diventa molto smorzata
    ax2.set_xlabel("U [m/s]")
    ax2.set_ylabel("g = 2 Re(p)/Im(p)")
    ax2.set_title("Diagram V-g   (g < 0 -> stable mode)")
    ax2.legend()

    # Figura 3: luogo delle radici in variabili dimensionali, s = p U / b = sigma + i omega
    fig3, ax3 = plt.subplots(figsize=(10, 6), layout="constrained")
    for j in range(n):
        linea, = ax3.plot(ris["sigma"][:, j], ris["omega"][:, j], label=f"mode {j + 1} ({nomi[j]})")
        ax3.plot(ris["sigma"][0, j], ris["omega"][0, j], "o", color=linea.get_color(), mfc="none")
        ax3.plot(ris["sigma"][-1, j], ris["omega"][-1, j], "s", color=linea.get_color(), mfc="none")
    for f in fl:
        ax3.plot(0.0, f["omega_F"], "ko")
        ax3.annotate(f"U_F = {f['U_F']:.2f} m/s", (0.0, f["omega_F"]), xytext=(8, 8), textcoords="offset points")
    ax3.axvline(0.0, color="grey", lw=0.8)
    ax3.set_xlabel("Re(s) = σ [1/s]   (σ < 0 -> stable mode)")
    ax3.set_ylabel("Im(s) = ω [rad/s]")
    ax3.set_title(f"Root Locus, U ranges from {U[0]:.0f} (o) to {U[-1]:.0f} (□) m/s")
    ax3.legend()

    figure = [fig1, fig2, fig3]
    nomi_file = ["V_omega", "V_g", "root_locus"]

    # Figura 4: forma del modo di flutter, d = Phi eta_F, normalizzata a theta = 1 all'estremita'
    if fl:
        f = fl[0]
        d = np.asarray(modi["Phi"]) @ f["eta_F"]
        h, _, theta = forma_lungo_apertura(d)
        h, theta = h / theta[-1], theta / theta[-1]
        y = fem["y"]
        fig4, ax4 = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
        ax4[0].plot(y, h.real / par["b"], label="Re")
        ax4[0].plot(y, h.imag / par["b"], "--", label="Im")
        ax4[0].set_xlabel("y [m]")
        ax4[0].set_ylabel("h / b")
        ax4[0].set_title("Flessione")
        ax4[0].legend()
        ax4[1].plot(y, theta.real, label="Re")
        ax4[1].plot(y, theta.imag, "--", label="Im")
        ax4[1].set_xlabel("y [m]")
        ax4[1].set_ylabel("θ (θ all'estremità = 1)")
        ax4[1].set_title("Torsione")
        ax4[1].legend()
        fig4.suptitle(f"Modo di flutter: U_F = {f['U_F']:.2f} m/s, ω_F = {f['omega_F']:.2f} rad/s")
        figure.append(fig4)
        nomi_file.append("modo_flutter")

    if titolo:
        for fig in figure[:3]:
            fig.suptitle(titolo, fontsize=11)
    if file:
        import os
        base, ext = os.path.splitext(file)
        for nome, fig in zip(nomi_file, figure):
            fig.savefig(f"{base}_{nome}{ext or '.png'}", dpi=150, bbox_inches="tight")
            print(f"salvata: {base}_{nome}{ext or '.png'}")
    return figure


# ---------------------------------------------------------------------------
# ESEMPIO
# ---------------------------------------------------------------------------
if __name__ == "__main__":

    STUDIO_CONVERGENZA = True      # True: ripete il calcolo cambiando elementi e modi ALTRIMENTI False

    par = parametri_goland()

    n_el, n_modi = 40, 6

    U_vec = np.arange(10.0, 200.0 + 1e-9, 2.0)        # Velocità da 10 a 200 m/s. Passo di 2 m/s

    print(f"I parametri della configurazione sono: a = {par['a']:.3f},  x_theta = {par['x_theta']:.3f},   "
          f"S_theta = {par['S_theta']:.4f} kg, , r^2 = {par['I_theta'] / (par['m'] * par['b']**2):.4f}")


    # Controllo 1: matrici elementari in forma chiusa contro la quadratura di Gauss
    l = par["ell"] / n_el
    chiuse, gauss = matrici_elementari(l), matrici_elementari_gauss(l)
    err = max(float(jnp.max(jnp.abs(chiuse[n] - gauss[n])) / jnp.max(jnp.abs(gauss[n]))) for n in chiuse)
    # Matematicamente questa riga sottrae le due matrici elemento per elemento, prende il valore assoluto più grande di ogni elemento,
    # e divide per il massimo valore assoluto della matrice calcolata con Gauss.
    print(f"Matrici elementari, errore relativo massimo rispetto a Gauss: {err:.2e} (più l'errore è vicino a 0 e meglio è)")


    # Controllo 2: con S_theta = 0 (CG = EA) flessione e torsione si disaccoppiano
    par0 = parametri_goland(x_cg=par["x_ea"])                                           # Viene creata una configurazione in cui EA e CG coincidono
    w0 = np.asarray(modi_nel_vuoto(assembla(par0, n_el), par0, 2)["omega"])             # Vengono salvate le prime 2 pulsazioni dei modi nel vuoto
    w1F = 1.875104068711961**2 * np.sqrt(par["EI"] / (par["m"] * par["ell"] ** 4))      # Formula analitica della 1° pulsazione propria FLESSIONALE di una trave di EB a sbalzo
    w1T = np.pi / 2.0 * np.sqrt(par["GJ"] / (par["I_theta"] * par["ell"] ** 2))         # Formula analitica della 1° pulsazione propria TORSIONALE di una trave di EB a sbalzo
    print(f"Se CG = EA -> omega = {w0} rad/s. Le formule chiuse prevedono 1F = {w1F:.3f}, 1T = {w1T:.3f} rad/s")


    # Calcolo dei modi nel vuoto
    mod, fem, modi = modello_modale(par, n_el, n_modi)
    nomi = nomi_modi(modi["quota_torsionale"])
    print(f"\n I modi della struttura nel vuoto con {n_el} elementi sono:")
    for j in range(n_modi):
        print(f"  modo {j + 1}: omega = {float(modi['omega'][j]):8.2f} rad/s ({float(modi['omega'][j]) / (2 * np.pi):6.2f} Hz)"
              f"   quota torsionale = {100 * float(modi['quota_torsionale'][j]):3.0f}%   {nomi[j]}")


    # Studio del flutter
    ris = studio_flutter(mod, U_vec)
    IT = ris["iter"]
    print(f"\nMAC minimo calcolato tra una iterazione e la successiva del PK: {ris['mac'].min():.6f}")
    print(f"Numero di iterazioni del p-k (tutte le velocità e tutti i modi analizzati): {IT.sum()}. Il numero massimo per un certo modo: {IT.max(axis=0)}")
    for f in ris["flutter"]:
        print(f"Flutter (modo {f['modo'] + 1}, {nomi[f['modo']]}): U_F = {f['U_F']:.3f} m/s, "
              f"omega_F = {f['omega_F']:.3f} rad/s ({f['omega_F'] / (2 * np.pi):.3f} Hz), k_F = {f['k_F']:.4f}, "
              f"sigma_min/sigma_max = {f['sigma_ratio']:.1e}")
    if not ris["flutter"]:
        print("Nessun flutter nell'intervallo di velocita'.")


    # Divergenza
    div = divergenza(par, fem)
    if div is None:
        print("Nessuna divergenza.")
    else:
        print(f"Divergenza: U_D = {div['U_D']:.2f} m/s (formula chiusa {div['U_D_chiusa']:.2f} m/s), q_D = {div['q_D']:.0f} Pa")

    candidati = [("flutter", f["U_F"]) for f in ris["flutter"]]
    if div is not None:
        candidati.append(("divergenza", div["U_D"]))
    if candidati:
        tipo, U_crit = min(candidati, key=lambda c: c[1])
        print(f"Instabilita' critica: {tipo} a U = {U_crit:.2f} m/s")
    print("Valori attesi (sezione 12): U_F = 147.0 m/s, omega_F = 69.75 rad/s, k_F = 0.434, U_D = 276.9 m/s")

    if STUDIO_CONVERGENZA:
# Vettori usati per lo studio di convergenza.
        # Sono inclusi i valori gia' presenti nel codice, con alcuni punti intermedi
        # per rendere piu' leggibili le curve.
        N_ELEMENTI = [5, 10, 15, 20, 30, 40, 60, 80]
        N_MODI = [2, 3, 4, 5, 6, 8, 10]

        # Vettori nei quali salvare i risultati.
        UF_elementi = []
        fF_elementi = []
        UF_modi = []
        fF_modi = []

        print("\nConvergenza con il numero di elementi (6 modi):")
        for ne in N_ELEMENTI:
            mod_ne = modello_modale(par, ne, 6)[0]
            ris_ne = studio_flutter(mod_ne, U_vec, verbose=False)

            if ris_ne["flutter"]:
                flutter_ne = ris_ne["flutter"][0]
                UF_elementi.append(flutter_ne["U_F"])
                fF_elementi.append(flutter_ne["omega_F"] / (2.0 * np.pi))
                print(f"  {ne:3d} elementi: U_F = {flutter_ne['U_F']:.2f} m/s, "
                      f"f_F = {flutter_ne['omega_F'] / (2.0 * np.pi):.3f} Hz")
            else:
                UF_elementi.append(np.nan)
                fF_elementi.append(np.nan)
                print(f"  {ne:3d} elementi: nessun flutter nell'intervallo di velocita'.")

        print("\nConvergenza con il numero di modi (40 elementi):")
        for nm in N_MODI:
            mod_nm = modello_modale(par, 40, nm)[0]
            ris_nm = studio_flutter(mod_nm, U_vec, verbose=False)

            if ris_nm["flutter"]:
                flutter_nm = ris_nm["flutter"][0]
                UF_modi.append(flutter_nm["U_F"])
                fF_modi.append(flutter_nm["omega_F"] / (2.0 * np.pi))
                print(f"  {nm:3d} modi: U_F = {flutter_nm['U_F']:.2f} m/s, "
                      f"f_F = {flutter_nm['omega_F'] / (2.0 * np.pi):.3f} Hz")
            else:
                UF_modi.append(np.nan)
                fF_modi.append(np.nan)
                print(f"  {nm:3d} modi: nessun flutter nell'intervallo di velocita'.")

        # Figura 5: velocita' di flutter in funzione del numero di elementi.
        fig5, ax5 = plt.subplots(figsize=(8, 5), layout="constrained")
        ax5.plot(N_ELEMENTI, UF_elementi, "o-", label="6 modi")
        ax5.set_xlabel("Numero di elementi")
        ax5.set_ylabel("Velocita' di flutter $U_F$ [m/s]")
        ax5.set_title("Convergenza della velocita' di flutter - elementi")
        ax5.set_xticks(N_ELEMENTI)
        ax5.legend()

        # Figura 6: frequenza di flutter in funzione del numero di elementi.
        fig6, ax6 = plt.subplots(figsize=(8, 5), layout="constrained")
        ax6.plot(N_ELEMENTI, fF_elementi, "o-", label="6 modi")
        ax6.set_xlabel("Numero di elementi")
        ax6.set_ylabel("Frequenza di flutter $f_F$ [Hz]")
        ax6.set_title("Convergenza della frequenza di flutter - elementi")
        ax6.set_xticks(N_ELEMENTI)
        ax6.legend()

        # Figura 7: velocita' di flutter in funzione del numero di modi.
        fig7, ax7 = plt.subplots(figsize=(8, 5), layout="constrained")
        ax7.plot(N_MODI, UF_modi, "s-", label="40 elementi")
        ax7.set_xlabel("Numero di modi")
        ax7.set_ylabel("Velocita' di flutter $U_F$ [m/s]")
        ax7.set_title("Convergenza della velocita' di flutter - modi")
        ax7.set_xticks(N_MODI)
        ax7.legend()

        # Figura 8: frequenza di flutter in funzione del numero di modi.
        fig8, ax8 = plt.subplots(figsize=(8, 5), layout="constrained")
        ax8.plot(N_MODI, fF_modi, "s-", label="40 elementi")
        ax8.set_xlabel("Numero di modi")
        ax8.set_ylabel("Frequenza di flutter $f_F$ [Hz]")
        ax8.set_title("Convergenza della frequenza di flutter - modi")
        ax8.set_xticks(N_MODI)
        ax8.legend()

    grafici(ris, modi, fem, par, div=div, n_grafico=6,
            titolo=f"Ala di Goland, Theodorsen a strisce, {n_el} elementi, {n_modi} modi, rho = {par['rho']} kg/m^3")
    plt.show()