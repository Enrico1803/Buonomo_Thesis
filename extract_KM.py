#!/usr/bin/env python3
"""
Estrae le matrici di massa e rigidezza (DMIG simmetriche) da un file .pch
prodotto da Nastran con PARAM,EXTOUT,DMIGPCH (o EXTSEOUT...,DMIGPCH) e le
salva in formato .npy.

Come viene individuata la matrice giusta:
  Nastran scrive nel .pch, come entry DMIG separate, sia le matrici fisiche
  K e M (simmetriche, IFO=6) sia tabelle ausiliarie per il recupero output
  (es. MUG1T, MUG1BT, rettangolari, IFO=9) che vengono ignorate. Tra le
  matrici simmetriche trovate, questo script assegna a "stiffness" quella
  il cui nome inizia per K e a "mass" quella il cui nome inizia per M
  (case-insensitive). Se il file contiene piu' matrici simmetriche o nomi
  non standard, usa --stiffness-name/--mass-name per indicare esplicitamente
  quali usare (lo script stampa comunque tutti i nomi trovati).

Formato atteso: DMIG in large-field format (marcatore "DMIG*" sulle righe di
definizione colonna), che e' quello prodotto da PARAM,EXTOUT,DMIGPCH.

Uso da VS Code (Run Python File / F5):
    Imposta PCH_FILE (e opzionalmente OUTPUT_DIR) qui sotto nella sezione
    CONFIGURAZIONE, poi esegui il file senza altri argomenti. Lo script
    puo' stare in una cartella qualunque: i percorsi sono indipendenti
    dalla posizione dello script.

Uso da riga di comando (se preferito, sovrascrive la CONFIGURAZIONE qui sotto):
    python3 extract_KM.py modello.pch
    python3 extract_KM.py modello.pch -o cartella_output
    python3 extract_KM.py modello.pch --stiffness-name KAAX --mass-name MAAX
    python3 extract_KM.py modello.pch --dof-per-node 6

Output (nella cartella OUTPUT_DIR / -o, default = cartella del file .pch):
    K.npy          matrice di rigidezza, densa, simmetrica, shape (N, N)
    M.npy          matrice di massa,     densa, simmetrica, shape (N, N)
    dof_order.npy  shape (N, 2) int: riga i -> [node_id, componente(1-6)]
                   stessa numerazione/ordine per righe e colonne di K e M
"""

# ============================================================================
# CONFIGURAZIONE — modifica qui il percorso del file .pch da leggere.
# Usata quando lo script viene lanciato senza argomenti da riga di comando
# (es. col tasto Run/F5 di VS Code). Se invece lanci lo script dal terminale
# passando un argomento (es. "python extract_KM.py modello.pch"), quello ha
# la precedenza su quanto scritto qui.
# ============================================================================
PCH_FILE = r"/home/enrico_buonomo/thesis/feniax-mac-thesis/CB_Nastran/Cant_Beam3/cant_beam_modal3.pch"

# Cartella dove salvare K.npy, M.npy, dof_order.npy.
# None = stessa cartella di PCH_FILE. Altrimenti scrivi un percorso, es.:
# OUTPUT_DIR = r"C:\percorso\alla\cartella\output"
OUTPUT_DIR = None
# ============================================================================

import argparse
import os
import re
import sys

import numpy as np


def _to_float(tok):
    """Converte un token numerico Nastran in float, gestendo l'eventuale
    notazione esponenziale compressa senza 'E' (es. '1.234-5' -> 1.234e-5)."""
    tok = tok.strip()
    if not tok:
        return 0.0
    if 'E' not in tok.upper():
        m = re.match(r'^([+-]?\d*\.?\d+)([+-]\d+)$', tok)
        if m:
            tok = f"{m.group(1)}E{m.group(2)}"
    return float(tok)


def parse_dmig(path):
    """Legge tutte le entry DMIG (large-field) di un file .pch.

    Ritorna un dict {nome_matrice: {'ifo': int, 'tin': int, 'ncol': int,
                                     'entries': [(GJ, CJ, G, C, val), ...]}}
    dove (GJ,CJ) e' la colonna e (G,C) la riga di ciascun termine non nullo.
    """
    with open(path, "r", errors="replace") as f:
        lines = [l.rstrip("\r\n") for l in f]

    mats = {}
    current_name = None
    current_col = None
    saw_large_field_marker = False

    for line in lines:
        if not line.strip():
            continue

        # --- header di una nuova matrice DMIG (small-field, campi da 8) ---
        if line[:4] == "DMIG" and line[4:8].strip() == "" and not line.startswith("DMIG*"):
            name = line[8:16].strip()
            try:
                ifo = int(line[24:32])
                tin = int(line[32:40])
            except ValueError:
                ifo, tin = None, None
            ncol_field = line[64:72].strip() if len(line) >= 72 else ""
            ncol = int(ncol_field) if ncol_field else None
            current_name = name
            current_col = None
            mats[name] = {"ifo": ifo, "tin": tin, "ncol": ncol, "entries": []}
            continue

        # --- riga di definizione colonna (large-field): "DMIG*   NAME  GJ  CJ" ---
        if line.startswith("DMIG*"):
            saw_large_field_marker = True
            name = line[8:24].strip()
            if name not in mats:
                # matrice non vista come header 'DMIG' puro (non dovrebbe succedere,
                # ma per sicurezza la registriamo comunque)
                mats[name] = {"ifo": None, "tin": None, "ncol": None, "entries": []}
            current_name = name
            gj = int(line[24:40])
            cj = int(line[40:56])
            current_col = (gj, cj)
            continue

        # --- riga di continuazione con un termine (G, C, valore) ---
        if line.startswith("*") and current_name is not None and current_col is not None:
            try:
                g = int(line[8:24])
                c = int(line[24:40])
                val = _to_float(line[40:56])
            except ValueError:
                continue
            gj, cj = current_col
            mats[current_name]["entries"].append((gj, cj, g, c, val))
            continue

        # qualunque altra entry (DTI, ecc.) chiude semplicemente il contesto corrente
        current_col = None

    if not saw_large_field_marker:
        raise RuntimeError(
            "Non ho trovato righe 'DMIG*' (formato large-field) nel file. "
            "Questo script si aspetta l'output di PARAM,EXTOUT,DMIGPCH; se il "
            "tuo .pch usa un formato diverso (small-field), va adattato."
        )

    return mats


def build_dense_matrix(entries, node_ids, dof_per_node):
    """Costruisce la matrice densa simmetrica N x N a partire dalle entry
    sparse (GJ,CJ,G,C,val), con N = len(node_ids) * dof_per_node."""
    node_index = {n: i for i, n in enumerate(node_ids)}
    n = len(node_ids) * dof_per_node

    def gidx(node, comp):
        if comp < 1 or comp > dof_per_node:
            raise ValueError(
                f"Componente {comp} fuori range 1..{dof_per_node} per il nodo {node}: "
                f"probabilmente --dof-per-node non e' corretto per questo modello."
            )
        return node_index[node] * dof_per_node + (comp - 1)

    M = np.zeros((n, n), dtype=float)
    for gj, cj, g, c, val in entries:
        col = gidx(gj, cj)
        row = gidx(g, c)
        M[row, col] = val
        M[col, row] = val  # la matrice e' simmetrica (IFO=6): valore replicato
    return M


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    # pch_file e -o sono ora OPZIONALI: se non li passi da riga di comando
    # (es. quando lanci lo script da VS Code con Run/F5), vengono usati
    # PCH_FILE/OUTPUT_DIR definiti nella sezione CONFIGURAZIONE in cima al file.
    ap.add_argument("pch_file", nargs="?", default=None,
                     help="file .pch prodotto da Nastran (PARAM,EXTOUT,DMIGPCH). "
                          "Se omesso, viene usato PCH_FILE definito in cima allo script.")
    ap.add_argument("-o", "--output-dir", default=None,
                     help="cartella di output per K.npy/M.npy/dof_order.npy "
                          "(default: OUTPUT_DIR definito in cima allo script, "
                          "oppure la cartella del file .pch se anche quello e' None)")
    ap.add_argument("--stiffness-name", default=None,
                     help="nome esplicito della matrice DMIG di rigidezza (es. KAAX). "
                          "Se omesso, viene scelta l'unica matrice simmetrica il cui "
                          "nome inizia per 'K'.")
    ap.add_argument("--mass-name", default=None,
                     help="nome esplicito della matrice DMIG di massa (es. MAAX). "
                          "Se omesso, viene scelta l'unica matrice simmetrica il cui "
                          "nome inizia per 'M' (escluse tabelle non fisiche come MUG1T).")
    ap.add_argument("--dof-per-node", type=int, default=6,
                     help="numero di gradi di liberta' per nodo (default 6, standard "
                          "per GRID Nastran: 3 traslazioni + 3 rotazioni)")
    args = ap.parse_args()

    # riga di comando ha la precedenza; altrimenti si usa la CONFIGURAZIONE in cima al file
    pch_file = args.pch_file or PCH_FILE
    output_dir_cfg = args.output_dir or OUTPUT_DIR

    if not os.path.isfile(pch_file):
        sys.exit(f"File non trovato: {pch_file}\n"
                  f"Modifica PCH_FILE in cima allo script (o passa il percorso da riga di comando).")

    out_dir = output_dir_cfg or os.path.dirname(os.path.abspath(pch_file)) or "."
    os.makedirs(out_dir, exist_ok=True)

    mats = parse_dmig(pch_file)

    # matrici simmetriche (IFO=6): sono le uniche candidate ad essere K/M fisiche
    symmetric = {name: m for name, m in mats.items() if m["ifo"] == 6 and m["entries"]}

    print(f"File letto: {pch_file}")
    print("Matrici DMIG trovate nel file:")
    for name, m in mats.items():
        kind = "simmetrica (IFO=6)" if m["ifo"] == 6 else f"IFO={m['ifo']}"
        print(f"  - {name:10s} {kind:22s} ncol={m['ncol']}  n_entries={len(m['entries'])}")

    if not symmetric:
        sys.exit("Nessuna matrice simmetrica (IFO=6) trovata: nulla da estrarre come K/M.")

    def pick(explicit_name, prefix, exclude_substr=()):
        if explicit_name:
            if explicit_name not in symmetric:
                sys.exit(f"Matrice '{explicit_name}' non trovata (o non simmetrica) nel file.")
            return explicit_name
        candidates = [n for n in symmetric
                      if n.upper().startswith(prefix)
                      and not any(s in n.upper() for s in exclude_substr)]
        if len(candidates) == 1:
            return candidates[0]
        if len(candidates) == 0:
            sys.exit(f"Nessuna matrice simmetrica il cui nome inizia per '{prefix}' trovata. "
                      f"Specificala esplicitamente con --{'stiffness' if prefix=='K' else 'mass'}-name.")
        sys.exit(f"Trovate piu' matrici candidate per '{prefix}': {candidates}. "
                  f"Specifica quale usare con --{'stiffness' if prefix=='K' else 'mass'}-name.")

    k_name = pick(args.stiffness_name, "K")
    m_name = pick(args.mass_name, "M", exclude_substr=("UG",))  # esclude MUG1T/MUG1BT

    print(f"\nUso '{k_name}' come matrice di rigidezza (K) e '{m_name}' come matrice di massa (M).")

    # DOF/nodi: unione dei nodi visti in K e M, cosi' entrambe le matrici
    # finiscono con la stessa dimensione e lo stesso ordinamento di riga/colonna
    node_ids = set()
    for name in (k_name, m_name):
        for gj, cj, g, c, val in symmetric[name]["entries"]:
            node_ids.add(gj)
            node_ids.add(g)
    node_ids = sorted(node_ids)
    n_expected = len(node_ids) * args.dof_per_node

    K = build_dense_matrix(symmetric[k_name]["entries"], node_ids, args.dof_per_node)
    M = build_dense_matrix(symmetric[m_name]["entries"], node_ids, args.dof_per_node)

    print(f"\nNodi individuati ({len(node_ids)}): {node_ids}")
    print(f"Dimensione matrici: {K.shape} (atteso {n_expected}x{n_expected} "
          f"con {args.dof_per_node} dof/nodo)")

    ncol_k = symmetric[k_name]["ncol"]
    ncol_m = symmetric[m_name]["ncol"]
    if ncol_k is not None and ncol_k != n_expected:
        print(f"ATTENZIONE: l'header di {k_name} dichiara NCOL={ncol_k}, diverso dalla "
              f"dimensione ricostruita {n_expected}. Verifica --dof-per-node.")
    if ncol_m is not None and ncol_m != n_expected:
        print(f"ATTENZIONE: l'header di {m_name} dichiara NCOL={ncol_m}, diverso dalla "
              f"dimensione ricostruita {n_expected}. Verifica --dof-per-node.")

    # controlli di coerenza minimi prima di salvare
    sym_err_K = np.max(np.abs(K - K.T))
    sym_err_M = np.max(np.abs(M - M.T))
    print(f"Errore di asimmetria K: {sym_err_K:.3e}  |  M: {sym_err_M:.3e}  (atteso 0)")

    k_out = os.path.join(out_dir, "K.npy")
    m_out = os.path.join(out_dir, "M.npy")
    dof_out = os.path.join(out_dir, "dof_order.npy")

    np.save(k_out, K)
    np.save(m_out, M)
    dof_order = np.array([[n, c] for n in node_ids for c in range(1, args.dof_per_node + 1)],
                          dtype=int)
    np.save(dof_out, dof_order)

    print(f"\nSalvati:\n  {k_out}\n  {m_out}\n  {dof_out}")
    print("dof_order[i] = [node_id, componente(1-6)] della riga/colonna i di K e M.")


if __name__ == "__main__":
    main()
