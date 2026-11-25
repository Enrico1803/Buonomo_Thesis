"""
Analisi dinamica dell'ala di Goland con FENIAX (senza aerodinamica).

A t = 0 si applica all'estremità dell'ala un carico a gradino (costante nel tempo):
    Prova 1: forza verticale verso l'alto P = 1 kN  (+z)
    Prova 2: coppia T = 1 kN m attorno a +y

Senza smorzamento la risposta a un carico a gradino oscilla attorno alla soluzione statica:
    u(t) = sum_i phi_i (phi_i^T F) / omega_i^2 * (1 - cos(omega_i t))
quindi:
    - il valore medio coincide con il risultato dell'analisi statica (7.73 mm e 6.16 mrad)
    - il massimo è vicino al doppio della statica

Per carichi piccoli la soluzione di FENIAX (che è geometricamente non lineare) deve coincidere con la soluzione lineare
data dall'equazione scritta qua sopra.

Differenza rispetto alla statica: FENIAX non risolve un sistema algebrico (Newton) ma integra nel tempo le
equazioni intrinseche
    q1' = omega * q2 - Gamma1(q1, q1) - Gamma2(q2, q2) + eta(t)       (velocita' modali)
    q2' = -omega * q1 + Gamma2(q1, q2)                                 (forze interne modali)

"""

import pathlib
import numpy as np
import matplotlib.pyplot as plt
import feniax.preprocessor.configuration as configuration
from feniax.preprocessor.inputs import Inputs
import feniax.feniax_main

CARTELLA_FEM = pathlib.Path("./FEM_goland")
NODO_TIP = 40               # nodo di estremita' nella structuralGrid

N_MODI = 30                 # modi trattenuti. omega_30 = 4547 rad/s e quindi f = 723.68 Hz
T_FINE = 2.0                # durata della simulazione [s]
DT = 5e-5                   # passo di integrazione [s]
"""
Scelta del passo: RK4 e' un metodo esplicito. E' stabile solo se omega_max * dt < 2.8 circa.
Con 30 modi omega_max = 4547 rad/s -> dt < 6e-4 s. 
Pero' stabile non vuol dire preciso: RK4 accumula un errore di fase sui modi alti, che si vede soprattutto nella torsione
(con dt = 1e-4 s l'errore su theta_tip dopo 2 s è circa 0.2%, con dt = 2.5e-5 s scende sotto 1e-5). Si usa 5e-5 s come compromesso.

Se si aumentano i modi bisogna ridurre dt: con 80 modi omega_max = 90343 rad/s -> dt < 3e-5 s.
Per questo in dinamica conviene tenere solo i modi che servono.
"""
N_T = int(round(T_FINE / DT)) + 1       # N_T è il numero di istanti temporali considerati


def analisi_dinamica_feniax(componente, valore, cartella_risultati):
    """
    componente: 0,1,2 = forza in x,y,z ; 3,4,5 = momento attorno a x,y,z
    Il carico assume il valore 'valore' per tutto l'intervallo [0, T_FINE].
    """
    inp = Inputs()
    inp.engine = "intrinsicmodal"

    inp.fem.connectivity = {"c1": None}                             # Un solo componente (l'ala)
    inp.fem.folder = CARTELLA_FEM                                   # La cartella fem.folder dove feniax può trovare quello di cui ha bisogno è legata alla variabile "CARTELLA_FEM"
    inp.fem.num_modes = N_MODI                                      # Numero di modi che deve seguire
    inp.fem.eig_type = "inputs"                                     # Gli autovalori ed autovettori vengono forniti come input (FENIAX non li deve calcolare)

    inp.driver.typeof = "intrinsic"
    inp.driver.sol_path = pathlib.Path(cartella_risultati)
    inp.simulation.typeof = "single"

    inp.systems.sett.s1.solution = "dynamic"                        # Qui nella statica bisogna mettere "static"!!!
    inp.systems.sett.s1.t1 = T_FINE                                 # istante finale
    inp.systems.sett.s1.tn = N_T                                    # numero di istanti (t0 = 0, dt = t1 / (tn - 1))

    inp.systems.sett.s1.solver_library = "runge_kutta"              # Per un'analisi dinamica funzionando sia diffrax che runge kutta
    inp.systems.sett.s1.solver_function = "ode"                     # Per un'analisi dinamica ci vuole sempre ode (Per un'analisi statica Newton)
    inp.systems.sett.s1.solver_settings = dict(solver_name="rk4")   # In teoria rk4 per un'analisi dinamica a passo fisso e dopri5 per un'analisi dinamica adattiva

    inp.systems.sett.s1.xloads.follower_forces = True
    inp.systems.sett.s1.xloads.follower_points = [[NODO_TIP, componente]]
    inp.systems.sett.s1.xloads.x = [0.0, T_FINE]                    # xloads.x sono gli istanti in cui si assegna il valore, interpolato linearmente in mezzo: valore costante da 0 a T_FINE = gradino.
    inp.systems.sett.s1.xloads.follower_interpolation = [[valore, valore]]

    # Nessuna condizione iniziale: la struttura parte ferma e indeformata (q = 0)

    config = configuration.Config(inp)
    return feniax.feniax_main.main(input_obj=config)


def riferimento_lineare(gdl, valore, t, n_modi):
    """
    Soluzione lineare esatta con numpy:
        eta_i(t) = phi_i^T F / omega_i^2 * (1 - cos(omega_i t)),   u(t) = Phi eta(t)
    Restituisce lo spostamento del gdl caricato nel tempo.

    input: gdl del nodo considerato. Ricorda per il nodo n le righe di Ka vanno da 6(n-1) a 6(n-1)+5.
           poi in input c'è il valore del carico, il tempo dell'analisi dinamica e i modi considerati
    Output: Spostamento del punto considerato (estremità dell'ala) ad ogni istante di tempo
    """
    w2 = np.load(CARTELLA_FEM / "eigenvals.npy")[:n_modi]               # Vengono caricati gli autovalori (si prendono solo i primi n_modi)
    Phi = np.load(CARTELLA_FEM / "eigenvecs.npy")[:, :n_modi]           # Uguale per gli autovettori
    w = np.sqrt(w2)                                                     # Vettore pulsazione di tutti i modi considerati
    F = np.zeros(Phi.shape[0])                                          # Viene creato un vettore F di soli 0 grande quanto phi. Questo è il vettore carico nodale
    F[gdl] = valore                                                     # Viene attribuito il valore di forza "valore" al gdl dove questa forza è applicata
    eta_statico = Phi.T @ F / w2                                        # eta_statico = soluzione particolare.
    eta = eta_statico[None, :] * (1.0 - np.cos(np.outer(t, w)))         # eta = soluzione totale = particolare + omogenea 

    return eta @ Phi[gdl, :]    # Phi[gdl, :] è la riga 236 di Φ (quanto si muove in z la punta in ciascun modo). Il prodotto @ calcola: u_gdl(t_k) = Σ_i η_i(t_k) φ_i(gdl) per ogni istante


def statica_modale(gdl, valore, n_modi=N_MODI):
    """
    Questa funzione calcola lo spostamento statico quando sono n_modi modi (anzichè tutti) sono considerati.
    Per trovare il valore si parte dalla formula della formula precedente e si considera solo il valore medio (che per def. coincide con il valore statico).
    Si ha dunque che: u = sum_i phi_i (phi_i^T F) / omega_i^2.

    Con tutti i modi della struttura questa formula coincide con K^-1 F. Se si usano meno modi c'è un errore di troncamento
    """
    w2 = np.load(CARTELLA_FEM / "eigenvals.npy")[:n_modi]
    phi = np.load(CARTELLA_FEM / "eigenvecs.npy")[gdl, :n_modi]
    return valore * np.sum(phi**2 / w2)


def rotazione_tip(sol):
    """theta_y all'estremita' per ogni istante (stessa idea della statica: Cab @ C0ab^T)."""
    Cab = np.asarray(sol.dynamicsystem_s1.Cab)[:, :, :, -1]            # (n_t, 3, 3)
    C0 = np.asarray(sol.modes.C0ab)[:, :, -1]
    R = Cab @ C0.T
    return np.arctan2(R[:, 0, 2], R[:, 0, 0])


if __name__ == "__main__":
    EI, GJ, L = 9.77e6, 0.99e6, 6.096
    P, T = 1000.0, 1000.0
    gdl_tip = 6 * (NODO_TIP - 1)                                       # In questo modo si trova la prima riga del nodo 40 nella Ka ridotta
    omega_FEM = np.sqrt(np.load(CARTELLA_FEM / "eigenvals.npy")[:6])

    # ------------------------------------------------------------------
    # Prova 1: forza a gradino
    # ------------------------------------------------------------------
    sol_f = analisi_dinamica_feniax(2, P, "risultati_dinamica_forza")
    t = np.asarray(sol_f.dynamicsystem_s1.t)
    w_tip = np.asarray(sol_f.dynamicsystem_s1.ra)[:, 2, -1]            # z dell'estremita' nel tempo
    w_rif = riferimento_lineare(gdl_tip + 2, P, t, N_MODI)


    # ------------------------------------------------------------------
    # Prova 2: coppia a gradino
    # ------------------------------------------------------------------
    sol_c = analisi_dinamica_feniax(4, T, "risultati_dinamica_coppia")
    th_tip = rotazione_tip(sol_c)
    th_rif = riferimento_lineare(gdl_tip + 4, T, t, N_MODI)
    w_tip_c = np.asarray(sol_c.dynamicsystem_s1.ra)[:, 2, -1]          # la torsione fa muovere anche in z (accoppiamento S_theta)