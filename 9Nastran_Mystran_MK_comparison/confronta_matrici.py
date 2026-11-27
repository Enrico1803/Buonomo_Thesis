#!/usr/bin/env python3
"""
confronta_matrici.py - Confronta le matrici K e M esportate da Nastran (OUTPUT4) e da MYSTRAN (.F06).

Esempi
------
# set G (matrici "grezze", prima di vincoli e RBE)
python confronta_matrici.py --modello run_mystran_matrici.bdf --set G \
    --a nastran:nastran_KGG.op4,nastran_MGG.op4 --b mystran:run_mystran_matrici.F06

# set A (dopo RBE e SPC: sono le matrici che entrano nel problema agli autovalori)
python confronta_matrici.py --modello run_mystran_matrici.bdf --set A --modi 10 \
    --a nastran:nastran_KAA.op4,nastran_MAA.op4 --b mystran:run_mystran_matrici.F06

Sorgenti possibili per --a / --b
  nastran:K.op4,M.op4    file OUTPUT4 (binari a 32 o 64 bit, o ASCII; densi o sparsi) letti con pyyeti
  mystran:file.F06       stampe di PARAM PRTSTIFF / PRTMASS nel file .F06 di MYSTRAN
  mtx:K.mtx,M.mtx        file Matrix Market KLL/MLL del fork MYSTRAN 18.a (DEBUG,206,1); solo --set A

Requisiti:  pip install pyyeti scipy numpy   (pyNastran non serve piu')
"""
import argparse
import os
import re
import sys
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla


# --------------------------------------------------------------------------------------
# 1) Elenco ordinato dei gradi di liberta' (DOF) ricavato dal modello .bdf
# --------------------------------------------------------------------------------------
def _nas_float(txt):
    """Numero in formato Nastran: accetta 1.5, .5, 1.5E-3, 1.5D-3 e la forma compatta 1.5-3."""
    t = txt.strip().upper().replace('D', 'E')
    if not t:
        return 0.0
    try:
        return float(t)
    except ValueError:
        m = re.match(r'^([+-]?[0-9.]+)([+-][0-9]+)$', t)
        if m:
            return float(f"{m.group(1)}E{m.group(2)}")
        raise


def _nas_int(txt, default=0):
    t = txt.strip()
    return int(t) if t else default


def _read_bulk_cards(path, wanted, in_bulk=False, cards=None):
    """Legge le schede del Bulk Data (campo corto, largo '*' e libero ','), seguendo gli INCLUDE.
    Restituisce una lista di (nome, [campi...]) per le schede in 'wanted'."""
    if cards is None:
        cards = []
    folder = os.path.dirname(os.path.abspath(path))
    current = None

    def flush():
        if current is not None and current[0] in wanted:
            cards.append((current[0], current[1]))

    with open(path, 'r', errors='replace') as f:
        lines = f.read().splitlines()
    for raw in lines:
        line = raw.split('$', 1)[0].rstrip('\r').expandtabs(8)
        up = line.strip().upper()
        if not up:
            continue
        if up.startswith('BEGIN') and 'BULK' in up:
            in_bulk = True
            continue
        if up.startswith('ENDDATA'):
            break
        if up.startswith('INCLUDE'):
            m = re.search(r"'([^']+)'", line) or re.search(r'"([^"]+)"', line)
            inc = m.group(1).strip() if m else line.split()[1]
            inc_path = inc if os.path.isabs(inc) else os.path.join(folder, inc)
            if not os.path.exists(inc_path):          # maiuscole/minuscole diverse
                low = {fn.lower(): fn for fn in os.listdir(os.path.dirname(inc_path) or '.')}
                alt = low.get(os.path.basename(inc_path).lower())
                if alt is None:
                    sys.exit(f"INCLUDE non trovato: {inc_path}")
                inc_path = os.path.join(os.path.dirname(inc_path), alt)
            flush()
            current = None
            _read_bulk_cards(inc_path, wanted, in_bulk=True, cards=cards)
            continue
        if not in_bulk:
            continue
        first = line[:8]
        is_cont = first[:1] in ('+', '*', ' ', ',') if line else False
        if ',' in line[:10]:                           # campo libero
            parts = [x.strip() for x in line.split(',')]
            if is_cont and current is not None:
                current[1].extend(parts[1:])
            else:
                flush()
                name = parts[0].upper().rstrip('*')
                current = (name, parts[1:])
            continue
        if is_cont and current is not None:
            if first.startswith('*'):                  # continuazione campo largo: 4 campi da 16
                current[1].extend(line[8 + 16 * i: 24 + 16 * i] for i in range(4))
            else:                                      # continuazione campo corto: 8 campi da 8
                current[1].extend(line[8 + 8 * i: 16 + 8 * i] for i in range(8))
            continue
        flush()
        name = first.strip().upper()
        if name.endswith('*'):
            current = (name[:-1], [line[8 + 16 * i: 24 + 16 * i] for i in range(4)])
        else:
            current = (name, [line[8 + 8 * i: 16 + 8 * i] for i in range(8)])
    flush()
    return cards


def dof_lists(bdf_path, spc_id):
    """Restituisce (dof_G, dof_A, coord) dove dof_* sono liste di (grid, componente).
    Legge direttamente il .bdf (GRID, RBE2, RBE3, SPC, SPC1), senza librerie esterne."""
    cards = _read_bulk_cards(bdf_path, {'GRID', 'SPOINT', 'RBE2', 'RBE3', 'SPC', 'SPC1',
                                        'MPC', 'SPCADD', 'RBAR', 'RBE1'}, in_bulk=False)
    coord, cp_not_zero, cd_not_zero = {}, 0, 0
    m_set, s_set = set(), set()
    for name, f in cards:
        f = list(f) + [''] * 16
        if name == 'GRID':
            g = _nas_int(f[0])
            if _nas_int(f[1]):
                cp_not_zero += 1
            if _nas_int(f[5]):
                cd_not_zero += 1
            coord[g] = (_nas_float(f[2]), _nas_float(f[3]), _nas_float(f[4]))
        elif name == 'RBE2':
            cm = f[2].strip()
            for gtxt in f[3:]:
                if gtxt.strip():
                    try:
                        g = int(gtxt)
                    except ValueError:          # ALPHA/TREF in coda alla scheda
                        break
                    for c in cm:
                        m_set.add((g, int(c)))
        elif name == 'RBE3':
            refg, refc = _nas_int(f[2]), f[3].strip()
            rest = [x.strip().upper() for x in f[4:]]
            if 'UM' in rest:
                um = [x for x in rest[rest.index('UM') + 1:] if x]
                for gtxt, ctxt in zip(um[0::2], um[1::2]):
                    if not gtxt.isdigit():
                        break
                    for c in ctxt:
                        m_set.add((int(gtxt), int(c)))
            else:
                for c in refc:
                    m_set.add((refg, int(c)))
        elif name == 'SPC' and _nas_int(f[0]) == spc_id:
            for gtxt, ctxt in ((f[1], f[2]), (f[4], f[5])):
                if gtxt.strip():
                    for c in ctxt.strip():
                        if c != '0':
                            s_set.add((int(gtxt), int(c)))
        elif name == 'SPC1' and _nas_int(f[0]) == spc_id:
            comps = f[1].strip()
            vals = [x.strip().upper() for x in f[2:] if x.strip()]
            grids = []
            if 'THRU' in vals:
                i = vals.index('THRU')
                grids = list(range(int(vals[i - 1]), int(vals[i + 1]) + 1))
            else:
                grids = [int(x) for x in vals]
            for g in grids:
                for c in comps:
                    s_set.add((g, int(c)))
        elif name in ('MPC', 'RBAR', 'RBE1', 'SPOINT'):
            print(f"ATTENZIONE: scheda {name} non gestita dallo script (set M o G incompleto)")
        elif name == 'SPCADD' and _nas_int(f[0]) == spc_id:
            print("ATTENZIONE: SPCADD non gestito dallo script")
    if cp_not_zero:
        print(f"ATTENZIONE: {cp_not_zero} GRID con CP != 0: le coordinate non sono nel sistema base "
              "(influisce solo sui controlli di moto rigido e massa totale)")
    if cd_not_zero:
        print(f"ATTENZIONE: {cd_not_zero} GRID hanno CD != 0: i DOF sono nel loro sistema locale.")
    grids = sorted(coord)
    dof_G = [(g, c) for g in grids for c in range(1, 7)]
    overlap = m_set & s_set
    if overlap:
        print(f"ATTENZIONE: {len(overlap)} DOF sono sia dipendenti (RBE) sia vincolati (SPC)")
    dof_A = [d for d in dof_G if d not in m_set and d not in s_set]
    print(f"Modello: {len(grids)} GRID -> G-set {len(dof_G)} DOF, "
          f"m-set {len(m_set)}, s-set {len(s_set)}, A-set {len(dof_A)} DOF")
    return dof_G, dof_A, coord


# --------------------------------------------------------------------------------------
# 2) Lettura delle matrici
# --------------------------------------------------------------------------------------
def read_op4_matrix(path):
    """Legge un file OUTPUT4 (binario o ASCII, denso o sparso/BIGMAT).
    Prima prova pyyeti, che riconosce anche i file con interi a 64 bit scritti
    da MSC Nastran su Windows (versione ILP64); poi pyNastran come riserva."""
    import os
    if not os.path.exists(path):
        folder = os.path.dirname(path) or '.'
        simili = [f for f in os.listdir(folder) if f.lower() == os.path.basename(path).lower()]
        hint = f" Forse intendevi '{simili[0]}' (in Linux maiuscole e minuscole contano)." if simili else ""
        sys.exit(f"File non trovato: {path}.{hint}")
    try:
        from pyyeti.nastran import op4
        data = op4.read(path, sparse=True)
        name, mat = next(iter(data.items()))
        if isinstance(mat, tuple):
            mat = mat[0]
    except ImportError:
        print("  pyyeti non installato (pip install pyyeti): provo con pyNastran")
        from pyNastran.op4.op4 import read_op4
        data = read_op4(path)
        name, obj = next(iter(data.items()))
        mat = obj.data if hasattr(obj, 'data') else obj[1]      # pyNastran >= 1.4 / versioni vecchie
    if len(data) != 1:
        print(f"  {path}: contiene {list(data)} -> uso {name}")
    mat = sp.csr_matrix(mat)
    if mat.shape[0] == mat.shape[1] and mat.nnz:
        up, lo = sp.triu(mat, k=1).nnz, sp.tril(mat, k=-1).nnz
        if (up == 0) != (lo == 0):          # salvato un solo triangolo: completo la matrice
            mat = (mat + sp.triu(mat, k=1).T + sp.tril(mat, k=-1).T).tocsr()
            print(f"  {path}: conteneva un solo triangolo, ricostruita la matrice simmetrica")
    print(f"  letto {name} da {path}: {mat.shape[0]}x{mat.shape[1]}, {mat.nnz} termini non nulli")
    return mat


_ROW = re.compile(r'^\s+\d+\s+(\d+)-(\d)\s+(\d+)-(\d)\s+(\S+)')
_HDR = re.compile(r'(STIFFNESS MATRIX|MASS MATRIX|mass matrix,)\s+(\w+)\s+\(with PARAM SPARSTOR = (\w+)')


def read_mystran_f06(path, wanted, dofs):
    """Legge dal .F06 di MYSTRAN le matrici stampate con PRTSTIFF/PRTMASS.
    wanted: nomi da leggere, es. {'KGG','MGGC','MGGE'}; dofs: lista ordinata (grid, comp)."""
    index = {d: i for i, d in enumerate(dofs)}
    n = len(dofs)
    store = {}
    current, sym = None, False
    rows, cols, vals = [], [], []
    missing = 0
    t0 = time.time()

    def close_block():
        nonlocal rows, cols, vals
        if current is not None:
            a = sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
            if sym:      # SPARSTOR = SYM: stampato solo il triangolo superiore
                a = a + sp.triu(a, k=1).T
            store[current] = a.tocsr()
        rows, cols, vals = [], [], []

    with open(path, 'r', errors='replace') as f:
        for line in f:
            if 'NONZERO TERMS OF SPARSE' in line or '>> LINK' in line:
                close_block()
                current = None
                continue
            m = _HDR.search(line)
            if m:
                name = m.group(2)
                if name in wanted:
                    current, sym = name, (m.group(3) == 'SYM')
                continue
            if current is None:
                continue
            m = _ROW.match(line)
            if m:
                r = index.get((int(m.group(1)), int(m.group(2))))
                c = index.get((int(m.group(3)), int(m.group(4))))
                if r is None or c is None:
                    missing += 1
                    continue
                rows.append(r)
                cols.append(c)
                vals.append(float(m.group(5)))
    close_block()
    print(f"  letto {path} in {time.time() - t0:.0f} s: trovate {sorted(store)}")
    if missing:
        print(f"  ATTENZIONE: {missing} termini con DOF non presenti nell'elenco del set scelto")
    return store


def read_mtx(path, n):
    """Matrix Market scritto dal fork MYSTRAN 18.a (DEBUG,206,1).
    ATTENZIONE: l'intestazione dice 'symmetric' ma il file contiene ENTRAMBI i triangoli,
    quindi va letto come 'general' (scipy.io.mmread raddoppierebbe i termini fuori diagonale)."""
    t0 = time.time()
    d = np.loadtxt(path, comments='%')
    nr, nc = int(d[0, 0]), int(d[0, 1])
    d = d[1:]
    if (nr, nc) != (n, n):
        print(f"  ATTENZIONE: {path} e' {nr}x{nc}, il set scelto ha {n} DOF")
    mat = sp.csr_matrix((d[:, 2], (d[:, 0].astype(int) - 1, d[:, 1].astype(int) - 1)), shape=(nr, nc))
    upper = sp.triu(mat, k=1).nnz
    lower = sp.tril(mat, k=-1).nnz
    if upper == 0 or lower == 0:            # un solo triangolo: completa la matrice
        mat = mat + sp.triu(mat, k=1).T + sp.tril(mat, k=-1).T
    print(f"  letto {path} in {time.time() - t0:.0f} s: {nr}x{nc}, {mat.nnz} termini non nulli")
    return mat.tocsr()


def load_source(spec, set_name, dofs):
    kind, _, paths = spec.partition(':')
    if kind == 'nastran':
        k_path, m_path = paths.split(',')
        return read_op4_matrix(k_path), read_op4_matrix(m_path)
    if kind == 'mystran':
        if set_name == 'G':
            s = read_mystran_f06(paths, {'KGG', 'MGGC', 'MGGE', 'MGGS'}, dofs)
            mgg = sum(s[k] for k in ('MGGC', 'MGGE', 'MGGS') if k in s)
            return s['KGG'], mgg
        s = read_mystran_f06(paths, {'KAA', 'MAA'}, dofs)
        return s['KAA'], s['MAA']
    if kind == 'mtx':
        if set_name != 'A':
            sys.exit("I file .mtx del fork contengono KLL/MLL: usali con --set A")
        k_path, m_path = paths.split(',')
        return read_mtx(k_path, len(dofs)), read_mtx(m_path, len(dofs))
    sys.exit(f"Sorgente sconosciuta: {spec}")


# --------------------------------------------------------------------------------------
# 3) Confronti
# --------------------------------------------------------------------------------------
def fro(a):
    return sp.linalg.norm(a) if sp.issparse(a) else np.linalg.norm(a)


def compare(name, A, B, dofs, la, lb):
    print(f"\n=== {name}: {la} (A) contro {lb} (B) ===")
    if A.shape != B.shape:
        print(f"  DIMENSIONI DIVERSE: {A.shape} contro {B.shape} -> controllare set e ordine dei DOF")
        return
    print(f"  dimensione {A.shape[0]} x {A.shape[1]}   non nulli: A={A.nnz}  B={B.nnz}")
    for lab, M in ((la, A), (lb, B)):
        print(f"  simmetria {lab}: ||M-M^T||/||M|| = {fro(M - M.T) / fro(M):.2e}")
    D = (A - B).tocsr()
    D.eliminate_zeros()
    rel = fro(D) / fro(A)
    print(f"  differenza relativa (Frobenius) ||A-B||/||A|| = {rel:.3e}")
    if D.nnz:
        coo = D.tocoo()
        k = np.argmax(np.abs(coo.data))
        r, c = coo.row[k], coo.col[k]
        print(f"  differenza massima {coo.data[k]:+.4e} in riga {dofs[r][0]}-{dofs[r][1]}, "
              f"colonna {dofs[c][0]}-{dofs[c][1]} (A={A[r, c]:.4e}, B={B[r, c]:.4e})")
    da, db = A.diagonal(), B.diagonal()
    comp = np.array([d[1] for d in dofs])
    print("  diagonale per componente (differenza relativa |a-b|/max|a|,|b|):")
    for c in range(1, 7):
        sel = comp == c
        den = np.maximum(np.abs(da[sel]), np.abs(db[sel]))
        ok = den > 0
        if not ok.any():
            print(f"    comp {c}: tutti zero in entrambe")
            continue
        e = np.abs(da[sel][ok] - db[sel][ok]) / den[ok]
        print(f"    comp {c}: mediana {np.median(e):.2e}   massimo {e.max():.2e}   (DOF non nulli: {ok.sum()})")


def rigid_body_modes(dofs, coord):
    """Matrice R (n x 6) dei moti rigidi rispetto all'origine del sistema base."""
    n = len(dofs)
    R = np.zeros((n, 6))
    for i, (g, c) in enumerate(dofs):
        x, y, z = coord[g]
        if c <= 3:
            R[i, c - 1] = 1.0
            # u = t + theta x r
            if c == 1:
                R[i, 4], R[i, 5] = z, -y
            elif c == 2:
                R[i, 3], R[i, 5] = -z, x
            else:
                R[i, 3], R[i, 4] = y, -x
        else:
            R[i, c - 1] = 1.0
    return R


def checks_G(K, M, dofs, coord, label):
    R = rigid_body_modes(dofs, coord)
    KR = K @ R
    print(f"  [{label}] moto rigido su KGG libera: ||K R||/(||K||·||R||) = "
          f"{np.linalg.norm(KR) / (fro(K) * np.linalg.norm(R)):.2e}  (deve essere ~0)")
    MR = R.T @ (M @ R)
    print(f"  [{label}] massa totale da MGG (Rᵀ M R)[0,0] = {MR[0, 0]:.6e}")


def modes(K, M, n, label):
    t0 = time.time()
    if K.shape[0] <= 3000:                      # modelli piccoli: soluzione densa
        import scipy.linalg as la
        w, v = la.eig(K.toarray(), M.toarray())
        ok = np.isfinite(w) & (np.abs(w.imag) <= 1e-9 * np.abs(w.real) + 1e-12)
        w, v = w.real[ok], v.real[:, ok]
        order = np.argsort(w)[:n]
        lam, phi = w[order], v[:, order]
    else:                                       # modelli grandi: Lanczos con shift-invert
        sigma = -1.0      # piccolo shift negativo: K vincolata e' definita positiva
        lam, phi = sla.eigsh(K.tocsc(), k=n, M=M.tocsc(), sigma=sigma, which='LM',
                             ncv=max(2 * n + 1, 40))
        order = np.argsort(lam)
        lam, phi = lam[order], phi[:, order]
    f = np.sqrt(np.abs(lam)) / (2 * np.pi)
    print(f"  [{label}] {n} autovalori calcolati in {time.time() - t0:.0f} s")
    return f, phi


def mac(phiA, phiB, M):
    num = (phiA.T @ (M @ phiB)) ** 2
    da = np.einsum('ij,ij->j', phiA, M @ phiA)
    db = np.einsum('ij,ij->j', phiB, M @ phiB)
    return num / np.outer(da, db)


# --------------------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--modello', required=True, help='.bdf del modello (con gli INCLUDE)')
    p.add_argument('--set', choices=['G', 'A'], required=True)
    p.add_argument('--spc', type=int, default=1, help='id del set SPC (default 1)')
    p.add_argument('--a', required=True, help='sorgente A, es. nastran:KAA.op4,MAA.op4')
    p.add_argument('--b', required=True, help='sorgente B, es. mystran:run.F06')
    p.add_argument('--modi', type=int, default=0, help='(solo set A) numero di modi da confrontare')
    args = p.parse_args()

    dof_G, dof_A, coord = dof_lists(args.modello, args.spc)
    dofs = dof_G if args.set == 'G' else dof_A
    la, lb = args.a.split(':')[0], args.b.split(':')[0]
    print("\nLettura delle matrici...")
    KA, MA = load_source(args.a, args.set, dofs)
    KB, MB = load_source(args.b, args.set, dofs)

    compare(f"K{args.set*2}", KA, KB, dofs, la, lb)
    compare(f"M{args.set*2}", MA, MB, dofs, la, lb)

    if args.set == 'G':
        print("\n=== Controlli fisici (set G) ===")
        checks_G(KA, MA, dofs, coord, la)
        checks_G(KB, MB, dofs, coord, lb)
    elif args.modi > 0:
        print(f"\n=== Primi {args.modi} modi da (KAA, MAA) ===")
        fA, pA = modes(KA, MA, args.modi, la)
        fB, pB = modes(KB, MB, args.modi, lb)
        MAC = mac(pA, pB, MA)
        print(f"  {'modo':>4} {'f ' + la + ' [Hz]':>16} {'f ' + lb + ' [Hz]':>16} {'diff %':>8} {'MAC':>6}")
        for i in range(args.modi):
            print(f"  {i + 1:4d} {fA[i]:16.5f} {fB[i]:16.5f} {100 * (fB[i] - fA[i]) / fA[i]:8.3f} {MAC[i, i]:6.3f}")


if __name__ == '__main__':
    main()
