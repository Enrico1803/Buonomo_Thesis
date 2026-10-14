import pathlib              #Serve per scrivere i percorsi delle cartelle
import datetime             #Serve se ti interessa data e ora (magari per misurare il tempo passato)
import time

import jax                  # libreria per derivazione automatica e calcoli
import jax.numpy as jnp     # versione di numpy scritta in JAX: stessi comandi, ma derivabili
import numpy as np          # calcolo numerico con array (vettori e matrici)

jax.config.update("jax_enable_x64", True) # Dice a JAX di usare più cifre dopo la virgola

from modello_numerico import crea_MK as crea_MK_numerica   # matrici di cui vedi solo il valore (come Nastran)
from modello_jax import crea_MK as crea_MK_jax             # matrici derivabili con AD

crea_MK_jax = jax.jit(crea_MK_jax, static_argnums=(4, 5))   # static_argnums=(4, 5) indica che il 5o e 6o argomento (L e n_elements) sono costanti, non variabili.

from mac import calcola_mac
from gradienti import gradiente_df, crea_gradiente_ad, gradiente_aggiunto
from ottimizzatore import ottimizza, ottimizza_sqp

from grafici import grafico_spazio_progetto

# ============================================
# DATI DEL PROBLEMA
# ============================================

SORGENTE_MATRICI = "jax"                # "numerico" (come Nastran); "jax" (derivabile con AD)
METODO_GRADIENTE = "ad"                 # "differenze_finite", "ad", "aggiunto"
ALGORITMO = "sqp"                       # "interior_point" (scipy trust-constr) oppure "sqp" (scipy SLSQP)

VERIFICA_GRADIENTI = True               # Se True, prima di ottimizzare confronta tutti i metodi di gradiente disponibili nel punto iniziale

H_DF = 1e-5                             # passo delle differenze finite su tutta la catena (variabili adimensionali)
H_MATRICI = 1e-4                        # passo delle differenze finite sulle sole matrici (metodo aggiunto + modello numerico)

n_el = 10                               # Numero di elementi
n_gdl_nodo = 3                          # Numero gdl per nodo
n_nodi = n_el +1                        # Numero nodi
n_gdl_tot = n_nodi * n_gdl_nodo
l_tot = 1000.0                          # Lunghezza unitaria trave
l_el = l_tot / n_el                     # Lunghezza singolo elemento

n_var = 2*n_el                          # 2 perchè variano solo A e J

# Valori nominali delle proprieta' ----------------------
E0 = 210e3                     # modulo di Young [MPa]
A0 = 1e3                       # area [mm^2]
J0 = 8.33e4                    # momento d'inerzia [mm^4]
RHO0 = 7.85e-9                 # densita' [t/mm^3]
# -------------------------------------------------------

DOF_VINCOLATI = np.array([0, 1, 2])                               # In questo vettore gdl vincolati (in questo caso incastro in 0)
DOF_LIBERI = np.setdiff1d(np.arange(n_gdl_tot), DOF_VINCOLATI)    # In questo vettore rimangono i gdl liberi

# Parametri del problema modale
N_MODI_RIF = 10                 # N: modi di riferimento da inseguire
M_MODI = 30                     # M: modi estratti a ogni iterazione (M > N)

# Criteri di ottimizzazione ------------------------------
MAX_ITER = 300
TOL = 1e-8  

LIMITE_MIN, LIMITE_MAX = 0.2, 3.0   # limiti sulle variabili adimensionali (J e A devono restare positivi)
BARRIERA_INIZIALE = 1e-4            # parametro di barriera iniziale dell'Interior Point: deve essere piccolo rispetto a f (che parte da ~5e-3).

TOL_SQP = 1e-10                     # tolleranza di arresto di SLSQP su f
# -------------------------------------------------------

#############################################
# FUNZIONI
# "def nome(argomenti):" definisce una funzione. Il corpo e' il blocco indentato sotto.
#############################################

def da_x_a_proprieta(x):
    # Converte le variabili adimensionali x nelle proprieta' fisiche di ciascun elemento
    # x[:N_EL] = primi 10 elementi di x (dall'indice 0 al 9);
    J = x[:n_el] * J0                  # array di 10 valori [mm^4]
    A = x[n_el:] * A0                  # array di 10 valori [mm^2]
    E = E0 * np.ones(n_el)             # np.ones(10) = [1, 1, ..., 1] -> E uguale per tutti gli elementi
    rho = RHO0 * np.ones(n_el)
    return E, A, J, rho    

def calcola_matrici(x): # Creazione di matrici K e M globali (33x33, non vincolate)
    E, A, J, rho = da_x_a_proprieta(x)
    if SORGENTE_MATRICI == "numerico":
        K, M = crea_MK_numerica(E, A, J, rho, l_tot, n_el)
    else:
        K, M = crea_MK_jax(E, A, J, rho, l_tot, n_el)
    return K, M


def derivate_matrici(x):
    """
      - modello numerico: differenze finite centrali (2 * N_VAR assemblaggi).
      - modello JAX: derivate esatte con jax.jacfwd (AD in modo "forward" sulla sola costruzione delle matrici).
    """
    if SORGENTE_MATRICI == "numerico":
        dK = np.zeros((n_var, n_gdl_tot, n_gdl_tot))
        dM = np.zeros((n_var, n_gdl_tot, n_gdl_tot))
        for k in range(n_var):
            e_k = np.zeros(n_var)
            e_k[k] = H_MATRICI
            K_piu, M_piu = calcola_matrici(x + e_k)
            K_meno, M_meno = calcola_matrici(x - e_k)
            dK[k] = (K_piu - K_meno) / (2 * H_MATRICI)
            dM[k] = (M_piu - M_meno) / (2 * H_MATRICI)
    else:
        dK, dM = jax.jacfwd(calcola_matrici)(jnp.asarray(x))       # ciascuna 33 x 33 x N_VAR
        # np.moveaxis sposta l'ultimo asse (le variabili) in prima posizione: 33x33xN_VAR -> N_VARx33x33
        dK = np.moveaxis(np.asarray(dK), -1, 0)
        dM = np.moveaxis(np.asarray(dM), -1, 0)
    return dK, dM


def riduci(A):
    # Elimina righe e colonne dei DOF vincolati.
    # jnp.ix_(righe, colonne) seleziona il sottoblocco con quelle righe e quelle colonne
    return A[jnp.ix_(DOF_LIBERI, DOF_LIBERI)]

def autoproblema(K, M):
    """
    Risolve il problema agli autovalori generalizzato restituendo
        lam : autovalori in ordine crescente (lambda = omega^2)
        phi : autovettori in colonna normalizzati wrt massa

    JAX sa risolvere solo il problema K phi = lambda M phi (con jnp.linalg.eigh), quindi si trasforma:
        M = L L^T  (fattorizzazione di Cholesky, L triangolare inferiore)
        A = L^-1 K L^-T   ->   A y = lambda y   ->   phi = L^-T y
    Il risultato e' identico a scipy.linalg.eigh(K, M), ma scritto cosi' si puo' derivare con JAX.
    """
    Lc = jnp.linalg.cholesky(M)
    # solve_triangular(L, B) risolve L X = B senza calcolare l'inversa
    tmp = jax.scipy.linalg.solve_triangular(Lc, K, lower=True)          # L^-1 K
    A = jax.scipy.linalg.solve_triangular(Lc, tmp.T, lower=True).T      # L^-1 K L^-T   (.T = trasposta)
    A = 0.5 * (A + A.T)                                                 # elimina piccoli errori numerici: A deve essere simmetrica
    lam, Y = jnp.linalg.eigh(A)                                         # autovalori crescenti e autovettori di A
    phi = jax.scipy.linalg.solve_triangular(Lc.T, Y, lower=False)       # phi = L^-T Y
    return lam, phi

def massa_totale(M):
    # Massa totale ricavata dalla matrice di massa
    r = jnp.zeros(n_gdl_tot).at[0::3].set(1.0)                          # 0::3 = indici 0, 3, 6, ..., 30 (i DOF u di ogni nodo)
    return r @ M @ r                                                    # "@" e' il prodotto matrice-vettore (riga-colonna)


def analisi(K, M, rif):
    """
    E' separata da calcola_matrici perche' e' sempre derivabile con JAX, qualunque sia la
    sorgente delle matrici:
        dJ/dx = (dJ/dK)(dK/dx) + (dJ/dM)(dM/dx)
    dove dJ/dK e dJ/dM si ottengono sempre con AD (o aggiunto), mentre dK/dx e dM/dx
    con le differenze finite (modello numerico) o con AD (modello JAX).

    rif e' un dizionario con i dati del riferimento: rif["phi"], rif["omega"], rif["massa"].
    Restituisce J e un dizionario aux con le quantita' intermedie (per stampe, grafici e metodo aggiunto).
    """
    # 1) Tolgo i vincoli
    Kr = riduci(K)
    Mr = riduci(M)

    # 2) Analisi modale: tengo solo i primi M_MODI modi
    lam, phi = autoproblema(Kr, Mr)
    lam = lam[:M_MODI]                 # primi autovalori
    phi = phi[:, :M_MODI]              # primi autovettori

    # 3) MAC + mode tracking
    mac_tracciato, idx = calcola_mac(rif["phi"], phi)

    # 4) Funzione obiettivo
    omega = jnp.sqrt(lam[idx])         # pulsazioni dei modi abbinati [rad/s]; lam[idx] li riordina
    f = (N_MODI_RIF - jnp.sum(mac_tracciato)) / N_MODI_RIF
    
    g_freq = (omega - rif["omega"]) / rif["omega"]           # N valori
    massa = massa_totale(M)
    g_massa = (massa - rif["massa"]) / rif["massa"]          # 1 valore
    g = jnp.concatenate([g_freq, g_massa[None]])

    # Un dizionario ("dict") e' una raccolta di valori con un nome: aux["lam"] restituisce lam.
    aux = dict(lam=lam, phi=phi, idx=idx, mac=mac_tracciato, omega=omega, massa=massa)
    return f, g, aux


#############################################
#   MAIN
#############################################
def main():
    print(f"Sorgente delle matrici: {SORGENTE_MATRICI}") # la f serve a far comparire il valore della variabile nel testo

    if METODO_GRADIENTE == "ad" and SORGENTE_MATRICI != "jax":
        # "raise" interrompe il programma con un messaggio di errore
        raise ValueError("L'AD funziona solo con SORGENTE_MATRICI = 'jax' (il modello numerico non e' derivabile)")
    
    # -------------------------------------------------------------------------
    # Controllo per verificare se modello numerico e JAX danno le stesse matrici
    # -------------------------------------------------------------------------
    x_prova = np.linspace(0.8, 1.2, n_var)      # un design qualunque: 20 valori equispaziati tra 0.8 e 1.2
    E, A, J, rho = da_x_a_proprieta(x_prova)
    K_num, M_num = crea_MK_numerica(E, A, J, rho, l_tot, n_el)
    K_jax, M_jax = crea_MK_jax(E, A, J, rho, l_tot, n_el)

    diff_K = np.abs(K_num - np.asarray(K_jax)).max() / np.abs(K_num).max()
    diff_M = np.abs(M_num - np.asarray(M_jax)).max() / np.abs(M_num).max()
    print(f"Controllo numerico vs JAX: diff. relativa K = {diff_K:.1e}, M = {diff_M:.1e}") # ":.1e" = formato esponenziale con 1 cifra decimale


    # -------------------------------------------------------------------------
    # Configurazione di RIFERIMENTO (trave rastremata)
    # -------------------------------------------------------------------------
    s = (np.arange(n_el) + 0.5) / n_el          # posizione adimensionale del centro di ogni elemento
    x_rif = np.concatenate([1.4 - 0.8 * s,      # J che diminuisce verso l'estremo libero
                            1.2 - 0.4 * s])     # A che diminuisce verso l'estremo libero
    # np.concatenate unisce i due array da 10 in un unico array da 20
    K, M = calcola_matrici(x_rif)
    lam_rif, phi_rif = autoproblema(riduci(K), riduci(M))
    rif = dict(phi=phi_rif[:, :N_MODI_RIF],                 # primi N modi di riferimento
               omega=jnp.sqrt(lam_rif[:N_MODI_RIF]),        # loro pulsazioni [rad/s]
               massa=massa_totale(M))                       # massa di riferimento [t]
    print("Frequenze di riferimento [Hz]:", np.round(np.asarray(rif["omega"]) / (2 * np.pi), 3))
    print(f"Massa di riferimento: {float(rif['massa']) * 1000:.3f} kg")
    print("\nConfigurazione di riferimento x_rif:")
    print("  J/J0 :", np.round(x_rif[:n_el], 4))
    print("  A/A0 :", np.round(x_rif[n_el:], 4))

    # -------------------------------------------------------------------------
    # Funzioni che l'ottimizzatore usera'
    # -------------------------------------------------------------------------
    # Compilazione (jax.jit) della parte di analisi: si puo' applicare solo al codice scritto in JAX,
    # non al modello numerico ("Nastran").
    analisi_jit = jax.jit(analisi)
 
    conta = {"analisi": 0}             # contatore di tutte le analisi modali (comprese quelle delle differenze finite)
 
    def valuta(x):
        """x -> (f, g, aux): matrici (numeriche o JAX) + analisi compilata."""
        conta["analisi"] += 1
        K, M = calcola_matrici(x)
        f, g, aux = analisi_jit(K, M, rif)
        return float(f), np.asarray(g), aux
 
    # Le tre funzioni gradiente, tutte con la stessa forma: x -> (df, dg)
    def grad_df(x):
        return gradiente_df(valuta, x, H_DF)
 
    def grad_aggiunto(x):
        K, M = calcola_matrici(x)
        dK, dM = derivate_matrici(x)
        return gradiente_aggiunto(np.asarray(K), np.asarray(M), dK, dM, rif, DOF_LIBERI, N_MODI_RIF, M_MODI)
 
    gradienti_disponibili = {"differenze_finite": grad_df, "aggiunto": grad_aggiunto}
    if SORGENTE_MATRICI == "jax":
        def f_e_g_jax(x):
            """Catena x -> [f, g] interamente in JAX (serve all'AD)."""
            K, M = calcola_matrici(x)
            f, g, _ = analisi(K, M, rif)
            return jnp.concatenate([f[None], g])
        gradienti_disponibili["ad"] = crea_gradiente_ad(f_e_g_jax)
 
    # -------------------------------------------------------------------------
    # Configurazione INIZIALE (punto di partenza)
    # -------------------------------------------------------------------------
    x0 = np.ones(n_var)                                 # trave uniforme con i valori nominali
    limiti = (LIMITE_MIN * np.ones(n_var), LIMITE_MAX * np.ones(n_var))   # (minimi, massimi)
    print(f"\n Configurazione iniziale x0: {x0}")

    # -------------------------------------------------------------------------
    # Verifica dei gradienti nel punto iniziale
    # -------------------------------------------------------------------------
    if VERIFICA_GRADIENTI:
        print("\n Verifica dei gradienti in x0:")
        risultati = {}
        # .items() scorre le coppie (nome, funzione) del dizionario
        for nome, funzione in gradienti_disponibili.items():
            funzione(x0)                                # prima chiamata: esclusa dal tempo (compilazione JIT)
            t = time.perf_counter()
            df, dg = funzione(x0)
            risultati[nome] = (df, dg, time.perf_counter() - t)
        # riferimento per il confronto: AD se disponibile, altrimenti aggiunto
        nome_rif = "ad" if "ad" in risultati else "aggiunto"
        df_r, dg_r, _ = risultati[nome_rif]
        for nome, (df, dg, tempo) in risultati.items():
            err_f = np.linalg.norm(df - df_r) / np.linalg.norm(df_r)      # np.linalg.norm = norma
            err_g = np.linalg.norm(dg - dg_r) / np.linalg.norm(dg_r)
            print(f"  {nome:18s} err. rel. vs {nome_rif}: df = {err_f:.1e}, dg = {err_g:.1e} | "
                  f"tempo = {tempo * 1e3:7.2f} ms")
 
    # -------------------------------------------------------------------------
    # OTTIMIZZAZIONE
    # -------------------------------------------------------------------------
    print(f"\n Ottimizzazione con algoritmo '{ALGORITMO}' e gradiente '{METODO_GRADIENTE}':")
    conta["analisi"] = 0
    if ALGORITMO == "interior_point":
        risultato, storico, contatori = ottimizza(valuta, gradienti_disponibili[METODO_GRADIENTE], x0, limiti,
                                                  max_iter=MAX_ITER, tol=TOL,
                                                  barriera_iniziale=BARRIERA_INIZIALE)
    elif ALGORITMO == "sqp":
        risultato, storico, contatori = ottimizza_sqp(valuta, gradienti_disponibili[METODO_GRADIENTE], x0, limiti,
                                                      max_iter=MAX_ITER, tol=TOL_SQP)
    print(f"Analisi modali totali (comprese quelle per le differenze finite): {conta['analisi']}")
 
    # -------------------------------------------------------------------------
    # RISULTATI
    # np.round(a, 4) arrotonda a 4 cifre decimali
    # -------------------------------------------------------------------------
    x = risultato.x
    f, g, aux = valuta(x)
    print("\n Risultato finale:")
    print(f"  f = {f:.3e} | MAC dei modi abbinati = {np.round(np.asarray(aux['mac']), 6)}")
    print(f"  vincoli g = {np.array2string(g, precision=2)}")
    print("  freq. finali [Hz]:", np.round(np.asarray(aux["omega"]) / (2 * np.pi), 3))
    print("  J/J0 finale :", np.round(x[:n_el], 4))
    print("  J/J0 rif.   :", np.round(x_rif[:n_el], 4))
    print("  A/A0 finale :", np.round(x[n_el:], 4))
    print("  A/A0 rif.   :", np.round(x_rif[n_el:], 4))
    # salva lo storico su file, per poterlo rileggere dopo con np.load("storico.npy", allow_pickle=True)
    np.save("storico.npy", storico, allow_pickle=True)

 
# ---------------------------------------------------------------------------------------
# GRAFICO
# ---------------------------------------------------------------------------------------
    grafico_spazio_progetto(storico, x0, x_rif, x, valuta, n_el)

# ---------------------------------------------------------------------------------------
# Questa riga fa partire main() quando lanci "python main.py".
if __name__ == "__main__":
    main()
 