"""
Converte l'output del secondo run Nastran (cant_beam_modal103.bdf, SOL 103 +
PARAM,EXTOUT,DMIGPCH) nei file che FENIAX si aspetta come input strutturale:

    ./FEM/Ka.npy            -> matrice di rigidezza condensata (Kaa)
    ./FEM/Ma.npy            -> matrice di massa condensata (Maa)
    ./FEM/structuralGrid    -> coordinate + ordine FE + componente di ogni nodo

Si basa sulle utility che il team FENIAX usa nei propri esempi
(feniax.unastran.matrixbuilder, feniax.unastran.asetbuilder), applicate
al modello della trave a sbalzo.

"""
import pathlib
import numpy as np
from pyNastran.bdf.bdf import BDF

import feniax.unastran.matrixbuilder as matrixbuilder
from feniax.unastran.asetbuilder import BuildAsetModel

# --- INPUT: file generati dal run Nastran SOL 103 (cant_beam_modal103.bdf) ---
PCH_FILE = "cant_beam_modal103.pch"   # scritto da PARAM,EXTOUT,DMIGPCH
BDF_FILE = "cant_beam_modal103.bdf"   # lo stesso file che hai lanciato

# --- OUTPUT: cartella FEM che FENIAX andra' a leggere ---
OUT_DIR = pathlib.Path("./FEM")
OUT_DIR.mkdir(exist_ok=True)

# 1) Estrai le matrici condensate Kaa, Maa dal file .pch (record DMIG)
id_list, Kaa, Maa = matrixbuilder.read_pch(PCH_FILE)
np.save(OUT_DIR / "Ka.npy", Kaa)
np.save(OUT_DIR / "Ma.npy", Maa)
print(f"Kaa shape: {Kaa.shape}   (atteso: 60x60 = 10 nodi liberi x 6 dof)")
print(f"Maa shape: {Maa.shape}")

# 2) Costruisci la griglia strutturale (coordinate + ordine FE + componente)
#    Nodo 1 = incastro (escluso dall'a-set, marcato fe_order = -1 da FENIAX)
#    Nodi 2..11 = resto della trave, un solo componente "beam"
bdf = BDF()
bdf.read_bdf(BDF_FILE, validate=False)

clamped_node = 1
components_ids = {"beam": list(range(2, 12))}  # nodi Nastran 2,3,...,11

model = BuildAsetModel(components_ids, bdf, clamped_node=clamped_node)
model.write_grid(OUT_DIR / "structuralGrid")

print("\nFile generati in ./FEM: Ka.npy, Ma.npy, structuralGrid")
print("\nMappa nodo Nastran -> indice nel vettore ridotto (a-set):")
print(model.asets_ids_fe)
print("\n(il nodo 11, la punta libera dove avevamo applicato la forza in Nastran,")
print(" dovrebbe corrispondere all'indice piu' alto, cioe' 9)")
