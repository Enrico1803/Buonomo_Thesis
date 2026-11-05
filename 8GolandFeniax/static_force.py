"""
Si applica una forza verticale all'estremità dell'ala e in seguito una coppia. 
Si considera un'analisi statica.

Si confronta il risultato ottenuto con le formule della trave:
    Forza all'estremità:    w_tip = (P L^3) / (3 EI) = 7.73 mm per P = 1 kN
    Coppia all'estremità:   theta_tip = (C L) / GJ = 6.16 m rad per T = 1 kN m
"""

import pathlib
import numpy as np
import feniax.preprocessor.configuration as configuration
from feniax.preprocessor.inputs import Inputs
import feniax.feniax_main

N_MODI = 80                 # FENIAX usa una sorta di rappresentazione ridotta dei modi. Bisogna dunque dire quanti modi deve considerare
"""
FENIAX scrive lo spostamento come somma dei modi. Più modi ci sono e più è preciso il risultato.
Lo spostamento si può scrivere come: u = sum_i [phi_i (phi_i^T F)/ omega_i^2]

Il modello ha 6 * n_elementi modi. Usandoli tutti si ottiene che lo spostamento calcolato è esattamente u = K^-1 F.
Usandone meno si ha un errore di troncamento. 
"""

NODO_TIP = 40               # Indice del nodo di estremità a cui viene applicato il carico nella structuralgrid

def statica(componente, valore, cartella_risultati):
    """
    componente: 0,1,2 = forza in x,y,z ; 3,4,5 = momento attorno a x,y,z (sistema globale)
    """
    inp = Inputs()
    inp.engine = "intrinsicmodal"

    inp.fem.connectivity = {"c1": None}                         # un solo componente (l'ala)
    inp.fem.folder = pathlib.Path("./FEM_goland")               # dove sono Ka, Ma, eigen*, structuralGrid

    inp.fem.num_modes = N_MODI
    inp.fem.eig_type = "inputs"                                 # usa eigenvals/eigenvecs dati come input. Non li calcola

    inp.driver.typeof = "intrinsic"
    inp.driver.sol_path = pathlib.Path(cartella_risultati)      # Questa riga dice a Feniax dove deve andare a salvare i risultati
    inp.simulation.typeof = "single"                            # un solo sistema da risolvere

    inp.systems.sett.s1.solution = "static"

    inp.systems.sett.s1.solver_library = "diffrax"
    inp.systems.sett.s1.solver_function = "newton"
    inp.systems.sett.s1.solver_settings = dict(rtol=1e-8, atol=1e-8, max_steps=50,
                                               norm="linalg_norm", kappa=0.01)
    
    # Carico "follower" = segue la rotazione della sezione (per carichi piccoli e' uguale a un carico fisso)
    inp.systems.sett.s1.xloads.follower_forces = True
    inp.systems.sett.s1.xloads.follower_points = [[NODO_TIP, componente]]
    inp.systems.sett.s1.xloads.x = [0, 1]                           # "tempo" fittizio del carico
    inp.systems.sett.s1.xloads.follower_interpolation = [[0.0, valore]]
    inp.systems.sett.s1.t = [1]                                     # si risolve solo al carico pieno

    config = configuration.Config(inp)                              # Configuration serve a trasformare gli input preparati in una configurazione che FENIAX può utilizzare
    return feniax.feniax_main.main(input_obj=config)

if __name__ == "__main__":
    EI, GJ, L = 9.77e6, 0.99e6, 6.096
 
    sol = statica(2, 1000.0, "risultati_forza")         # 1 kN verso l'alto (+z)
    ra = np.asarray(sol.staticsystem_s1.ra)             # sol.staticsystem_s1 è la soluzione del sistema s1, .ra sono le posizioni dei nodi nella configurazione deformata
    omega = np.asarray(sol.modes.omega)

    print(f"\nLe prime pulsazioni calcolate da FENIAX sono [rad/s]: {np.round(omega[:4], 2)}")
    print(f"Dovrebbe stampare: 48.16, 95.84, 244.11, 347.87.")

    alpha1 = np.asarray(sol.couplings.alpha1)
    print(f" Questo è il secondo controllo. La matrice alpha1 coincide con l'identità?  L'elemento con valore assoluto più grande (max|alpha1 - I|) vale: {np.abs(alpha1 - np.eye(N_MODI)).max():.1e}")

    w_tip = ra[-1, 2, -1]                               # -1 (primo): l’ultimo passo di carico (cioè il carico pieno); 2: la coordinata z; -1 (ultimo): l’ultimo nodo, cioè l’estremità.
    
    print(f"\nRisposta a una forza di 1 kN:  w_tip FENIAX = {1e3 * w_tip:.4f} mm,  w_tip dalle formule analitiche della trave = {1e3 * 1000 * L**3 / (3 * EI):.4f} mm")


 
    sol = statica(4, 1000.0, "risultati_coppia")        # Questa riga lancia la 2° simulazione. Ovvero 1 kNm di coppia attorno a +y
    Cab = np.asarray(sol.staticsystem_s1.Cab)           
    # La rotazione non si può leggere da ra. Questo perchè i nodi sono sull' EA e torcendo l’ala restano dove sono. 
    # Per capire la torsione bisogna guardare come è orientata ogni sezione. 
    # Cab contiene, per ogni nodo, una matrice 3×3 le cui colonne sono gli assi locali della sezione deformata scritti in coordinate globali.

    C0 = np.asarray(sol.modes.C0ab)                     # C0, all'opposto, indica la terna locale della sezione nella configurazione indeformata
    
    R = Cab[-1, :, :, -1] @ C0[:, :, -1].T              # In questa riga si moltiplica Cab (terna dell’estremità a carico pieno) e C0 (terna dell’estremità all’inizio)
    theta_tip = np.arctan2(R[0, 2], R[0, 0])            
    # Una rotazione di un angolo θ attorno all’asse y ha questa forma:
    # R = [[ cos θ,  0,  sin θ],
    #      [   0,    1,    0  ],
    #      [-sin θ,  0,  cos θ]]
    # R[0, 2] = sin θ e R[0, 0] = cos θ, e arctan2(sin θ, cos θ) restituisce θ con il segno giusto.

    print(f"Coppia 1 kN m: theta_tip FENIAX = {1e3 * theta_tip:.4f} mrad,  trave = {1e3 * 1000 * L / GJ:.4f} mrad")