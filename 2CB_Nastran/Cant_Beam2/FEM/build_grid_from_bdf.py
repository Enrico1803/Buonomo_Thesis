"""
Genera il file FEM/structuralGrid richiesto da FENIAX leggendo direttamente
il modello Nastran (.bdf), usando l'utility ufficiale di FENIAX
(feniax.unastran.asetbuilder.BuildAsetModel, la stessa usata negli esempi
BUG e SailPlane del repo).

Perche' dal .bdf e non da .f06/.f04/.log:
  - i GRID (coordinate nodali) sono un INPUT del modello, non un risultato,
    quindi il .bdf e' la sorgente autorevole; f06/f04/log non contengono le
    coordinate a meno di non attivare ECHO=SORT/PUNCH.
  - pyNastran (dipendenza gia' usata da FENIAX) legge il .bdf gestendo
    correttamente small field, large field (GRID*), sistemi di riferimento
    CP/CD, ecc.
  - l'ordinamento fe_order prodotto qui (indice nella lista ORDINATA degli
    ID dell'a-set) e' esattamente l'ordinamento con cui Nastran scrive le
    DMIG di Kaa/Maa nel .pch, quindi grid e matrici restano coerenti.

Uso:
    python build_grid_from_bdf.py
"""

import pathlib

from pyNastran.bdf.bdf import BDF

from feniax.unastran.asetbuilder import BuildAsetModel

# --------------------------- DA COMPILARE ---------------------------
BDF_FILE = "./cant_beam_modal103.bdf"
GRID_OUT = "./FEM/structuralGrid"
KA_FILE = "./FEM/Ka.npy"  # solo per il controllo di coerenza (opzionale)

# Nome della componente strutturale: DEVE coincidere con la chiave usata in
# inp.fem.connectivity dentro settings.py
COMPONENT_NAME = "c1"

# Se li lasci a None vengono dedotti automaticamente dal .bdf:
#   - CLAMPED_NODE: il nodo con SPC 123456
#   - ASET_NODES  : tutti gli altri GRID, ordinati per ID crescente
# Compilali a mano solo se il tuo modello e' piu' complesso (piu' vincoli,
# nodi non in ordine geometrico, rami multipli).
CLAMPED_NODE = None
ASET_NODES = None
# ----------------------------------------------------------------------

bdf = BDF(debug=False)
bdf.read_bdf(BDF_FILE, validate=False)

# --- nodo incastrato: cercato tra gli SPC/SPC1 con tutti e 6 i DoF vincolati
if CLAMPED_NODE is None:
    clamped_candidates = []
    for spc_list in bdf.spcs.values():
        for spc in spc_list:
            comps = getattr(spc, "components", None) or getattr(spc, "constraints", "")
            if set(str(comps)) >= set("123456"):
                clamped_candidates += list(getattr(spc, "nodes", []))
    assert len(set(clamped_candidates)) == 1, (
        f"Attesi 1 nodo incastrato, trovati: {sorted(set(clamped_candidates))}. "
        "Compila CLAMPED_NODE a mano."
    )
    CLAMPED_NODE = clamped_candidates[0]

# --- nodi dell'a-set: tutti i GRID tranne quello incastrato
if ASET_NODES is None:
    ASET_NODES = sorted(nid for nid in bdf.nodes if nid != CLAMPED_NODE)

print(f"Nodo incastrato (fe_order = -1): {CLAMPED_NODE}")
print(f"Nodi a-set ({len(ASET_NODES)}): {ASET_NODES}")

model = BuildAsetModel(
    {COMPONENT_NAME: ASET_NODES},
    bdf=bdf,
    clamped_node=CLAMPED_NODE,
)

pathlib.Path(GRID_OUT).parent.mkdir(parents=True, exist_ok=True)
model.write_grid(GRID_OUT)

print("\nGriglia scritta in:", GRID_OUT)
print(model.df.to_string(index=False))

# --- controlli di coerenza -------------------------------------------------
n_dof = 6 * len(ASET_NODES)
print(f"\nDoF attesi nelle matrici condensate: {len(ASET_NODES)} nodi x 6 = {n_dof}")

ka_path = pathlib.Path(KA_FILE)
if ka_path.exists():
    import numpy as np

    Ka = np.load(ka_path)
    print(f"Ka.npy: shape {Ka.shape}", "-> OK" if Ka.shape[0] == n_dof else "-> MISMATCH!")

# indice di riga del nodo di punta (serve in settings.py per dead_points)
print(
    f"Indice del nodo di punta da usare in dead_points: {len(ASET_NODES)} "
    "(riga 0 = nodo incastrato)"
)
