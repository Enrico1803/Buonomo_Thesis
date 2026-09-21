"""
Converte l'output dei run Nastran (SOL 103 + PARAM,EXTOUT,DMIGPCH) in Ka.npy,
Ma.npy, structuralGrid (e, se disponibili, Kgg.npy/Mgg.npy globali).

VERSIONE AUTOSUFFICIENTE: non richiede il pacchetto FENIAX installato.
Le funzioni sotto sono copiate da feniax/unastran/matrixbuilder.py e
feniax/unastran/asetbuilder.py (repo ufficiale FENIAX) - la logica e'
identica, ma senza dipendere da JAX, cosi' puoi lanciarlo direttamente
sul Python di Windows, senza WSL.

Prerequisiti (nel tuo ambiente Python, va bene anche su Windows):
    pip install pyNastran pandas numpy

Quando in futuro installerai FENIAX per intero (in WSL, per lanciare
davvero il modello ridotto), potrai sostituire queste funzioni con
"import feniax.unastran.matrixbuilder as matrixbuilder" ecc. - il
comportamento e i file prodotti sono gli stessi.

Uso:
    python nastran_to_feniax.py
"""
import pathlib
import numpy as np
import pandas as pd
from pyNastran.bdf.bdf import BDF


# =====================================================================
# Da feniax/unastran/matrixbuilder.py
# =====================================================================
def node_id_dic(lines):
    dmig = 0
    j = 0
    id_list = []
    nodes_list = []
    indices = []
    id_dic = {}
    for i in range(len(lines)):
        if lines[i][0] == "DMIG":
            dmig += 1
            if dmig == 2:
                break
        if lines[i][0] == "DMIG*":
            if lines[i][4] not in nodes_list:
                id_list.append([j, int(lines[i][4])])
                nodes_list.append(lines[i][4])
                j = j + 1
            indices.append([])
            k = 0
        elif lines[i][0] == "*":
            indices[-1].append(k)
            k = k + 1
    for i in range(len(id_list)):
        id_dic[id_list[i][1]] = i
    nDoF = len(id_list) * 6
    return id_dic, id_list, nDoF, indices


def populate_matrices(lines, nDoF, id_dic):
    matrices = []
    dmig = 0
    DMIG = 0
    mats = {}
    for i in range(len(lines)):
        if lines[i][0] == "DMIG*":
            k_node = lines[i][4]
            k_dof = lines[i][5]
        if lines[i][0] == "*":
            col = 6 * (id_dic[int(lines[i][2])]) + int(lines[i][4]) - 1
            row = 6 * (id_dic[int(k_node)]) + int(k_dof) - 1
            mats[matrices[-1]][row, col] = mats[matrices[-1]][col, row] = float(lines[i][5])
        if lines[i][0] == "DMIG" or lines[i][0] == "DTI":
            dmig = i
            mats[lines[dmig][1]] = np.zeros((nDoF, nDoF))
            DMIG += 1
            if DMIG == 3:
                break
            matrices.append(lines[dmig][1])
    return [mats[matrices[i]] for i in range(len(matrices))]


def readfile_split_pch(filename):
    Nastran2011 = 1
    with open(filename, "r") as file1:
        lines = file1.readlines()
    lines_split = []
    for i in range(len(lines)):
        lines[i] = lines[i].strip("\n")
        word = []
        for j in range(0, 33, 8):
            word.append(lines[i][j: j + 8].strip())
        if Nastran2011:
            word.append(lines[i][40:57].strip().replace("D", "E"))
        else:
            word.append(lines[i][40:57].strip())
        lines_split.append(word)
    return lines_split


def read_pch(pchfname):
    lines = readfile_split_pch(pchfname)
    id_dic, id_list, nDoF, indices = node_id_dic(lines)
    Kaa, Maa = populate_matrices(lines, nDoF, id_dic)
    return id_list, Kaa, Maa


# =====================================================================
# Da feniax/unastran/asetbuilder.py
# =====================================================================
class BuildAsetModel:
    def __init__(self, components_ids, bdf=None, bdf_file=None, clamped_node=None):
        self.components_ids = components_ids
        self.clamped_node = clamped_node
        self.component_names = list(components_ids.keys())
        self.asets_ids = None
        self.asets_ids_ordered = None
        self.asets_ids_fe = None
        self.grid = None
        if bdf is None:
            bdf_obj = BDF()
            bdf_obj.read_bdf(bdf_file)
            self.bdf = bdf_obj
        else:
            self.bdf = bdf
        self._get_asets()
        self._get_grid()

    def _get_asets(self):
        self.asets_ids = []
        for vi in self.components_ids.values():
            self.asets_ids += vi
        self.asets_ids_ordered = sorted(self.asets_ids)
        self.asets_ids_fe = {
            ai: self.asets_ids_ordered.index(ai) for ai in self.asets_ids
        }
        if self.clamped_node is not None:
            assert self.clamped_node not in self.asets_ids, "Clamped node in ASETids"

    def _get_grid(self):
        self.grid = dict()
        self.grid["x"] = []
        self.grid["y"] = []
        self.grid["z"] = []
        self.grid["fe_order"] = list()
        self.grid["components"] = list()
        if self.clamped_node is not None:
            x1, x2, x3 = self.bdf.Node(self.clamped_node).get_position()
            self.grid["x"].append(x1)
            self.grid["y"].append(x2)
            self.grid["z"].append(x3)
            self.grid["fe_order"].append(-1)
            self.grid["components"].append(self.component_names[0])
        for ai in self.asets_ids:
            x1, x2, x3 = self.bdf.Node(ai).get_position()
            self.grid["x"].append(x1)
            self.grid["y"].append(x2)
            self.grid["z"].append(x3)
        self.grid["fe_order"] += list(self.asets_ids_fe.values())
        self.grid["components"] += [
            k for k, v in self.components_ids.items() for _ in v
        ]
        self.df = pd.DataFrame(self.grid)

    def write_grid(self, file_name):
        self.df.to_csv(file_name, sep=" ", header=False, index=False)
        with open(file_name, "r") as file:
            original_content = file.read()
        with open(file_name, "w") as file:
            file.write("# VARIABLES = x y z fe_order components\n")
            file.write(original_content)


# =====================================================================
# 1) Matrici CONDENSATE (a-set, 60x60) - queste alimentano FENIAX
# =====================================================================
PCH_ASET = "cant_beam_modal103.pch"
BDF_ASET = "cant_beam_modal103.bdf"

OUT_DIR = pathlib.Path("./FEM")
OUT_DIR.mkdir(exist_ok=True)

id_list, Kaa, Maa = read_pch(PCH_ASET)
np.save(OUT_DIR / "Ka.npy", Kaa)
np.save(OUT_DIR / "Ma.npy", Maa)
print(f"[a-set] Kaa shape: {Kaa.shape}   (atteso 60x60 = 10 nodi liberi x 6 dof)")
print(f"[a-set] Maa shape: {Maa.shape}")

bdf = BDF()
bdf.read_bdf(BDF_ASET, validate=False)
clamped_node = 1
components_ids = {"beam": list(range(2, 12))}  # nodi Nastran 2,3,...,11
model = BuildAsetModel(components_ids, bdf, clamped_node=clamped_node)
model.write_grid(OUT_DIR / "structuralGrid")
print(f"\nMappa nodo Nastran -> indice nel vettore ridotto (a-set): {model.asets_ids_fe}")
print("(il nodo 11, la punta, dovrebbe corrispondere all'indice 9)")

# =====================================================================
# 2) Matrici GLOBALI (g-set, 66x66, libera-libera) - solo ispezione
#    (richiede di aver gia' lanciato cant_beam_global_KM.bdf)
# =====================================================================
PCH_GSET = "cant_beam_global_KM.pch"
OUT_DIR_FULL = pathlib.Path("./FEM_full")
OUT_DIR_FULL.mkdir(exist_ok=True)

try:
    id_list_g, Kgg, Mgg = read_pch(PCH_GSET)
    np.save(OUT_DIR_FULL / "Kgg.npy", Kgg)
    np.save(OUT_DIR_FULL / "Mgg.npy", Mgg)
    print(f"\n[g-set] Kgg shape: {Kgg.shape}   (atteso 66x66 = 11 nodi x 6 dof)")
    print(f"[g-set] Mgg shape: {Mgg.shape}")
except FileNotFoundError:
    print(f"\n[g-set] {PCH_GSET} non trovato: nessun problema, non ti serve subito.")
