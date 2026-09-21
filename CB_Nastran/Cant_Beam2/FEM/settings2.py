"""
Main FENIAX per la trave a sbalzo cant_beam_modal103 (Nastran SOL 103 + DMIGPCH).

Modello: 11 GRID lungo x (0 -> 1000 mm, passo 100), nodo 1 incastrato (SPC1 123456),
a-set = nodi 2..11 -> Ka/Ma condensate 60x60.
Unita': mm, t, s -> forze in N, E = 210000 MPa, rho = 7.85e-9 t/mm^3.

Carico: forza verticale statica in punta, "dead" (direzione fissa nello spazio),
per confronto con analisi statica lineare Nastran.

!!! PREREQUISITO IMPORTANTE (vedi nota in fondo): la Ma estratta dal .pch attuale
!!! e' una matrice di massa LUMPED, singolare (nessuna inerzia rotazionale).
!!! Va rigenerata con PARAM,COUPMASS,1 prima che questo script possa girare.
"""

import datetime
import pathlib

import feniax.feniax_main
import feniax.preprocessor.configuration as configuration
from feniax.preprocessor.inputs import Inputs

inp = Inputs()

# ---------------------------------------------------------------------
# 1) MODELLO FEM
# ---------------------------------------------------------------------
inp.engine = "intrinsicmodal"

# Una sola componente strutturale, senza rami. La chiave "c1" DEVE coincidere
# con il nome componente nell'ultima colonna di FEM/structuralGrid.
inp.fem.connectivity = {"c1": None}

# Cartella con Ka.npy, Ma.npy e structuralGrid
inp.fem.folder = pathlib.Path("./FEM/")

# 10 nodi liberi x 6 DoF = 60 -> al massimo 60 modi.
# Con tutti i modi la soluzione intrinseca coincide con il modello condensato.
inp.fem.num_modes = 60

# FENIAX risolve Ka*phi = w^2*Ma*phi direttamente dalle matrici condensate:
# non servono eigenvals.npy / eigenvecs.npy.
inp.fem.eig_type = "scipy"

# ---------------------------------------------------------------------
# 2) DRIVER / SIMULAZIONE
# ---------------------------------------------------------------------
inp.driver.typeof = "intrinsic"
inp.driver.sol_path = pathlib.Path(
    f"./results_{datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"
)
inp.simulation.typeof = "single"

# ---------------------------------------------------------------------
# 3) SISTEMA "s1": statica con carico dead in punta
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

inp.systems.sett.s1.xloads.dead_forces = True

# Nodo di punta = ultima riga di structuralGrid (riga 0 = nodo incastrato).
# Qui: 1 incastrato + 10 liberi -> indice 10.
TIP_NODE = 10

# DoF: 0=Fx 1=Fy 2=Fz 3=Mx 4=My 5=Mz.
# Verificato dalle matrici: la flessione in Z e' la direzione CEDEVOLE
# (I_eff = 1616 mm^4), quella in Y la rigida (I_eff = 5927 mm^4).
inp.systems.sett.s1.xloads.dead_points = [[TIP_NODE, 2]]

# Carico finale [N]. Attenzione al livello: con la Ka condensata la statica
# lineare da' w_tip = -0.9525 mm/N, quindi
#     10 N  -> -9.5 mm  (0.95% di L, regime pienamente lineare)
#    100 N  -> -95  mm  (9.5% di L, non linearita' geometrica gia' visibile)
#   1000 N  -> -952 mm  (95% di L, grandi spostamenti: Nastran lineare non e'
#                        piu' un riferimento valido)
# Per il primo confronto con SOL 101 conviene restare a 10 N.
FORCE = 10.0
inp.systems.sett.s1.xloads.x = [0.0, 1.0]
inp.systems.sett.s1.xloads.dead_interpolation = [[0.0, -FORCE]]

# Step di carico in cui si risolve l'equilibrio. Un solo step basta a questo
# livello di carico; se il Newton non converge, usa [0.25, 0.5, 0.75, 1.0].
inp.systems.sett.s1.t = [1.0]

# ---------------------------------------------------------------------
config = configuration.Config(inp)
sol = feniax.feniax_main.main(input_obj=config)

# --- confronto rapido con Nastran ------------------------------------
import numpy as np

X0 = np.array(config.fem.X)              # (Nn, 3) coordinate indeformate
ra = np.array(sol.staticsystem_s1.ra)    # (n_step, 3, Nn) posizioni deformate
u_tip = ra[-1, :, TIP_NODE] - X0[TIP_NODE]
print(f"\nSpostamento nodo di punta [mm]: ux={u_tip[0]:.4f} uy={u_tip[1]:.4f} uz={u_tip[2]:.4f}")
print(f"Riferimento statica lineare (Ka condensata): uz = {-0.952455 * FORCE:.4f} mm")

# ======================================================================
# NOTA SULLA MATRICE DI MASSA
# ----------------------------------------------------------------------
# Il .pch attuale contiene MAAX solo per le componenti 1,2,3 (traslazioni):
# e' la massa LUMPED di default di Nastran, senza inerzia rotazionale.
# Espansa a 60x60 ha rango 30 -> singolare, e scipy.linalg.eigh(Ka, Ma)
# fallisce con "B is not positive definite".
#
# Fix: aggiungere al .bdf, nel BULK DATA,
#     PARAM,COUPMASS,1
# e rilanciare SOL 103. Si ottiene la massa consistente (coupled), con termini
# anche sui DoF rotazionali -> Ma definita positiva. E' quello che fanno gli
# esempi del repo FENIAX (ArgyrisBeam ha Ma 150x150 di rango pieno).
#
# Nota: la massa influenza i MODI, che sono la base su cui FENIAX proietta le
# equazioni. Anche per una soluzione puramente statica la base modale serve,
# quindi la Ma corretta e' indispensabile.
# ======================================================================
