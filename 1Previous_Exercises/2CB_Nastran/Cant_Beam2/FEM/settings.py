"""
Main FENIAX per una trave a sbalzo (cantilever) incastrata a un estremo,
con carico verticale statico (dead force) in punta.

TUTTI i punti marcati con "# <-- DA COMPILARE" vanno adattati ai tuoi dati.
"""

import datetime
import pathlib

import feniax.feniax_main
import feniax.preprocessor.configuration as configuration
from feniax.preprocessor.inputs import Inputs


inp = Inputs()

# ---------------------------------------------------------------------
# 1 MODELLO FEM (matrici condensate + geometria)
# ---------------------------------------------------------------------
inp.engine = "intrinsicmodal"

# Un solo componente strutturale (la trave), senza rami/connessioni:
inp.fem.connectivity = [[]]

# Cartella che contiene Ka.npy, Ma.npy e il file "structuralGrid".
# Ka.npy e Ma.npy DEVONO gia' essere li' (tu li hai gia').
inp.fem.folder = pathlib.Path("/home/enrico_buonomo/thesis/feniax-mac-thesis/CB_Nastran/Cant_Beam2/FEM")

# Numero di modi da usare nella base modale intrinseca.
inp.fem.num_modes = 40  #Deve essere <= Ka.shape[0]

inp.fem.eig_type = "scipy"   # alternative: "jax_custom" (stesso calcolo, via JAX)
# Se invece VUOI riusare gli autovettori calcolati da Nastran 
# devi estrarli con feniax.unastran e salvarli come eigenvals.npy / eigenvecs.npy in FEM/, 
# poi usare: inp.fem.eig_type = "inputs"

# ---------------------------------------------------------------------
# 2 DRIVER / SIMULAZIONE
# ---------------------------------------------------------------------
inp.driver.typeof = "intrinsic"
inp.driver.sol_path = pathlib.Path(
    f"./results_{datetime.datetime.now().strftime('%Y-%m-%d_%H:%M:%S')}"
)
inp.simulation.typeof = "single"

# ---------------------------------------------------------------------
# 3 SISTEMA "s1": analisi STATICA con carico "dead" (direzione fissa)
# ---------------------------------------------------------------------
inp.systems.sett.s1.solution = "static"
inp.systems.sett.s1.solver_library = "diffrax"
inp.systems.sett.s1.solver_function = "newton"
inp.systems.sett.s1.solver_settings = dict(
    rtol=1e-6,
    atol=1e-6,
    max_steps=50,
    norm="linalg_norm",
    kappa=0.01,
)

# --- Carico verticale a direzione FISSA (dead force) ---
inp.systems.sett.s1.xloads.dead_forces = True

# Indice (0-based) del nodo di punta nel file structuralGrid: e' l'ULTIMA
# riga del file (la riga 0 e' sempre il nodo incastrato). Calcolato qui
# leggendo il file cosi' non serve contare le righe a mano / rischiare
# un errore di indice.
_n_grid_rows = sum(
    1 for line in open(inp.fem.folder / "structuralGrid")
    if line.strip() and not line.strip().startswith("#")
)
tip_node_index = _n_grid_rows - 1

# [[indice_nodo, indice_dof]]
#   indice_dof : 0=Fx 1=Fy 2=Fz 3=Mx 4=My 5=Mz nel sistema di riferimento
#                locale del nodo (che a trave indeformata coincide con
#                quello globale). Scegli l'indice (1 o 2) corrispondente
#                alla direzione "verticale" nel tuo modello.
inp.systems.sett.s1.xloads.dead_points = [[tip_node_index, 1]]

# Tabella di interpolazione del carico: x = ascissa "pseudo-tempo" di
# rampa, dead_interpolation = valori del carico [N] agli stessi punti.
# Il carico viene applicato a gradini crescenti per aiutare la
# convergenza del solutore di Newton (non e' tempo fisico, e' solo
# un parametro di carico incrementale da 0 al valore finale).
inp.systems.sett.s1.xloads.x = [0.0, 1.0]
inp.systems.sett.s1.xloads.dead_interpolation = [
    [0.0, -1000.0]
]

# Punti (valori di x) in cui il sistema statico viene effettivamente
# risolto. Con un solo step [1.0] si risolve solo al carico finale;
# se il Newton non converge in un colpo solo, aggiungi step intermedi,
# es. [0.25, 0.5, 0.75, 1.0].
inp.systems.sett.s1.t = [1.0]

# ---------------------------------------------------------------------
config = configuration.Config(inp)
sol = feniax.feniax_main.main(input_obj=config)

# 'sol' contiene i risultati (es. sol.staticsystem_s1.ra = posizione dei
# nodi ad ogni step di carico, .Cab = terne locali deformate, .q = stati
# modali). Per il confronto con Nastran ti interessera' tipicamente lo
# spostamento del nodo di punta: ra[-1, :, indice_nodo] - X0[:, indice_nodo]
