"""
ucrm_tacs.py is composed by instruments that are ncessary to obtain M and K matrices and to compute the derivatives wrt the thicknesses.

This file should NOT be run on its own. It is imported by the other scripts.

Functions:
  1. model_creation(...)            reads the BDF and builds the TACS model
  2. assemble_KM(...)               assembles K and M and makes a copy in scipy
  3. gdl                            erases the RBE and the SPC
  4. natural_modes(...)             eigenvalues and eigenvectors of Kff and Mff
  5. set_thicknesses(...)           chenges the thickness (project variables)
  6. prodotto_dK / prodotto_dM      analitical derivatives analitiche  psi^T (dK/dx) phi
"""

import io                           # Necessary to write text
import os                           # Necessary to build the files path
import contextlib

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla
import pyNastran.bdf.bdf as pnb
from tacs import pyTACS, TACS, constitutive, elements

# CHOLMOD (in scikit-sparse) makes the factorization faster. If it isnt present it is possible to use SuperLU from scipy (slower)
try:                                    
    from sksparse.cholmod import cho_factor as _cho_factor

    def _cholmod(A):
        return _cho_factor(A).solve
except ImportError:
    try:                                # versioni precedenti
        from sksparse.cholmod import cholesky as _cholesky

        def _cholmod(A):
            return _cholesky(A)
    except ImportError:
        _cholmod = None


# Paths
FOLDER = os.path.dirname(os.path.abspath(__file__))                           # this line identifies the folder in which this code is present
MODEL_BDF = os.path.join(FOLDER, "FEM", "run_uCRM-9_modal_coarse.bdf")
RESULTS = os.path.join(FOLDER, "results")                                     # this is the folder where M and K matrices are saved


# ---------------------------------------------------------------------------
# 1. MODEL CONSTRUCTION
# ---------------------------------------------------------------------------

# Every CQUADR element becomes 3 TACS elements sovrapposti
# The "copy elements"'s ID have the following offset: ID = ID_ORIGINAL + 100_000_000 (layer 1) + 200_000_000 (layer 2)
ELEMENTS_OFFSET = 100_000_000
PROPERTY_OFFSET = 100_000
LAYERS_OFFSET = 1.0


def _Q_from_mat2(mat):
    """
    Output: [Q11, Q12, Q16, Q22, Q26, Q66] from a MAT2 card. 
    In Nastran card MAT2 the elements are G11, G12, G13, G22, G23, G33. 
    """
    return np.array([mat.G11, mat.G12, mat.G13, mat.G22, mat.G23, mat.G33], dtype=float)


def add_layers(bdf):
    """
    Input: Nastran bdf
    The standard procedure used by TACS cannot represent adequately the behavior of the structure becuase it uses only MID1. 
    This function is a possible solution. It adds to each CQUADR element of the bdf 2 other "fake elements". 
    So 1 CQUADR becomes 3 Quad4Shell that are attached to the same 3 nodes (in this way their stiffness is summed).
    Together these 3 can represent accurately the behavior of the original CQUADR.
    These copies are necessary to represent MID2 and MID4. MID1 = membrane; MID2 = bending; MID3 = transversal shear; MID4 = coupling between membrane and bending
    Then every CQUAD becomes 3 elements that are superimposed. The drawbqck is that there are way more elements compared to before.
    Output: New bdf file with 75165 quads and 726 pshell
    """
    quads = [e for e in bdf.elements.values() if e.type in ("CQUADR", "CQUAD4")]    # output of this line: the list of the 25055 elements
    pids = sorted({e.pid for e in quads})                                           # output of this line: the 242 PSHELL
    for layer in (1, 2):

        for pid in pids:            # for each pshell
            p = bdf.properties[pid]
            bdf.add_pshell(pid + layer * PROPERTY_OFFSET, mid1=p.mid1, t=p.t,       # creates a new pshell card whose ID is pid + layer * 100_000
                           mid2=p.mid2, twelveIt3=p.twelveIt3, mid3=p.mid3,
                           tst=p.tst, nsm=0.0, mid4=p.mid4)
            
        for e in quads:             # for each quad creates a new CQUADR copy
            bdf.add_cquadr(e.eid + layer * ELEMENTS_OFFSET,
                           e.pid + layer * PROPERTY_OFFSET,
                           e.node_ids, theta_mcid=e.theta_mcid)
    bdf.cross_reference()
    return bdf      


def exact_callback(bdf):
    """
    This function for every PSHELL creates the material, the constitutive and the element in TACS.
    Input: bdf file of the structure
    """
    numero_dv = {}                                                                  # PSHELL originale -> numero della variabile TACS
    primo_elemento = {}

    for e in bdf.elements.values():                                                 # cycle for each element of the structure. everytime he finds an element with a new PSHELL he saves it
        if e.type in ("CQUADR", "CQUAD4") and e.pid not in primo_elemento:
            primo_elemento[e.pid] = e
    o = LAYERS_OFFSET

    def elemCallBack(dvNum, compID, compDescript, elemDescripts, globalDVs, **kwargs):
        pid = kwargs["propID"]                 # ID della PSHELL nel BDF
        base = pid % PROPERTY_OFFSET          # PSHELL originale
        strato = pid // PROPERTY_OFFSET       # 0, 1 oppure 2
        p = bdf.properties[base]
        T, I_factor, ts = p.t, p.twelveIt3, p.tst
        G1 = _Q_from_mat2(p.mid1_ref)
        G2 = _Q_from_mat2(p.mid2_ref)
        G4 = _Q_from_mat2(p.mid4_ref)
        G3 = p.mid3_ref
        rho = p.mid1_ref.rho

        Q_sum = (I_factor * G2 - G1) / (12.0 * o**2)
        Q_diff = G4 / o
        if strato == 0:
            numero_dv[base] = dvNum            # new design variable
            tNum = dvNum
            Q = G1 - Q_sum
            offset, density = 0.0, rho
            # TACS moltiplica il taglio per kcorr = 5/6: lo compensiamo
            G13, G23 = G3.G11 * ts / (5.0 / 6.0), G3.G22 * ts / (5.0 / 6.0)
        else:
            tNum = numero_dv[base]             # stessa variabile dello strato 0
            sign = 1.0 if strato == 1 else -1.0
            Q = 0.5 * (Q_sum + sign * Q_diff)
            offset, density, G13, G23 = sign * o, 0.0, 0.0, 0.0

        nu12, nu21 = Q[1] / Q[3], Q[1] / Q[0]
        d = 1.0 - nu12 * nu21
        material = constitutive.MaterialProperties(
            rho=density, E1=Q[0] * d, E2=Q[3] * d, nu12=nu12,
            G12=Q[5], G13=G13, G23=G23)
        ply = constitutive.OrthotropicPly(1.0, material)
        con = constitutive.SmearedCompositeShellConstitutive(
            [ply], T, np.zeros(1), np.ones(1),
            thickness_dv_num=tNum, thickness_lb=1e-4, thickness_ub=1.0,
            t_offset=offset)

        axis = primo_elemento[pid].material_coordinate_system()[2]
        transformation = elements.ShellRefAxisTransform(axis)
        return [elements.Quad4Shell(transformation, con) for _ in elemDescripts]

    return elemCallBack


def model_creation(bdf_path, model="exact", silent=True):
    """
    This function reads the BDF file and gives in output the pyTACS object initialized
    Input: bdf path file, which kind of model should be used, 

    model="exact"       : PSHELL with MID1-MID4 reproduced accurately, 1 design variable per PSHELL.
    model="automatic"   : automatic behavior of pyTACS (only MID1, no design variable).
    """
    exit = io.StringIO()                                                            # fake file in the RAM. it is not saved. necessary becuase otherwise TACS gives a warning for every PSHELL. With silent False, instead these messages are shown
    with contextlib.redirect_stdout(exit) if silent else contextlib.nullcontext():
        if model == "automatic":
            fea = pyTACS(bdf_path)
            fea.initialize()                                                        # in the automatic case TACS uses its callback, only MID1 and a constant thickness
        else:
            bdf = pnb.read_bdf(bdf_path, xref=True, validate=False, debug=None)     # the bdf file is read with pyNastran
            add_layers(bdf)                                                         # for every element the 2 copies/fake elements are added
            fea = pyTACS(bdf)                                                       # the pyTACS object of this bdf (the one with fake elements also) is created
            fea.initialize(exact_callback(fea.getBDFInfo()))
    return fea


# ---------------------------------------------------------------------------
# 2. K AND M ASSEMBLY 
# ---------------------------------------------------------------------------

def KM_ASSEMBLY(fea):
    """
    This function assembles K and M matricesas scipy matrices CSR. 
    These are the K_GG and M_GG matrices. The constrained dof's will be removed in anoter function.
    d.o.f order: (u, v, w, rotx, roty, rotz)
    """
    matrices = []
    for kind in (TACS.STIFFNESS_MATRIX, TACS.MASS_MATRIX):
        A = fea.assembler.createMat()                               # createMat() creates an empty matrix with dimension 6x6 for each couple of nodes that are in the same element.
        fea.assembler.assembleMatType(kind, A, applyBCs=False)      # for each element TACS computes the 24x24 matrix and sums it in the global matrix. here the true element and the 2 fake ones are summed together 
        bsr = A.getMat()[0]                                 
        matrices.append(bsr.tocsr(copy=True))                       # tocsr(copy=True) converts the BSR matrix into a CSR type and makes a copy
    return matrices[0], matrices[1]


# ---------------------------------------------------------------------------
# 3. DOFS/ g -> n (no RBE) -> f (no SPC)
# ---------------------------------------------------------------------------

class DOF:
    """
    G = all  the dofs of the structure
    M = dofs that depend on the RB constraints (RBE2 and RBE3)
    S = dofs that depend on the SPC
    F = what remains
    """

    def __init__(self, fea, K):
        asm = fea.assembler
        bdf = fea.getBDFInfo()
        self.n_nodes = asm.getNumNodes()             # number of nodes of the structure
        n_tot = 6 * self.n_nodes                     # number of dofs

        grids = list(fea.meshLoader.nastranToTACSNodeIDDict.keys())             # list command puts in a list a dictionary that has as keys all the ID's of the Nastran GRID
        locals = fea.getLocalNodeIDsFromGlobal(grids, nastranOrdering=True)     # list that identifies the ID of all the TACS elements
        grid_a_tacs = dict(zip(grids, locals))                                  # zip identifies how the elements couple in the 2 lists and makes a dictionary 

        def node_tacs(grid):
            return grid_a_tacs[grid]

        mult = np.array(fea.getLocalMultiplierNodeIDs(), dtype=int)             # this row identifies the number of the nodes that pyTacs added to represent the RBE
        self.dof_multipliers = (6 * mult[:, None] + np.arange(6)).ravel()       # identifies in a vector all the dofs of the nodes related to RBE
        fisici = np.setdiff1d(np.arange(n_tot), self.dof_multipliers)           # these are the nodes that are in the G set

        v = asm.createVec()                                                     # this is a vector with all the constrained dofs
        v.getArray()[:] = 1.0
        asm.applyBCs(v)
        self.dof_spc = np.where(v.getArray() == 0.0)[0]                         # these are the nodes that are in the S set

        dip = []
        for rbe in bdf.rigid_elements.values():
            if rbe.type == "RBE2":
                for g in rbe.dependent_nodes:
                    dip += [6 * node_tacs(g) + int(c) - 1 for c in str(rbe.cm)]
            elif rbe.type == "RBE3":
                dip += [6 * node_tacs(rbe.refgrid) + int(c) - 1 for c in str(rbe.refc)]
        self.dependant_dofs = np.array(dip, dtype=int)                          # these are the nodes that are in the M set

        pos = -np.ones(n_tot, dtype=int)
        pos[fisici] = np.arange(len(fisici))
        C = K[self.dof_multipliers][:, fisici].tocsr()
        C = C[np.diff(C.indptr) > 0]           
        dip_p = pos[self.dependant_dofs]
        ind_p = np.setdiff1d(np.arange(len(fisici)), dip_p)
        Cm = C[:, dip_p].toarray()
        Cn = C[:, ind_p].tocsc()
        columns = np.where(np.diff(Cn.indptr) > 0)[0]
        G_dense = -np.linalg.solve(Cm, Cn[:, columns].toarray())
        G = sp.lil_matrix((len(dip_p), len(ind_p)))
        G[:, columns] = G_dense
        G = sp.csr_matrix(G)
        G.data[np.abs(G.data) < 1e-14 * np.abs(G.data).max()] = 0.0
        G.eliminate_zeros()
        T = sp.vstack([sp.identity(len(ind_p), format="csr"), G]).tocsr()
        T = T[np.argsort(np.concatenate([ind_p, dip_p]))]

        ipos = -np.ones(len(fisici), dtype=int)
        ipos[ind_p] = np.arange(len(ind_p))
        spc_n = ipos[pos[self.dof_spc]]
        free_n = np.setdiff1d(np.arange(len(ind_p)), spc_n)
        self.fisici = fisici
        self.T_gf = T[:, free_n].tocsr()     # u_g = T_gf u_f
        self.n_f = len(free_n)

        tacs_a_grid = {t: g for g, t in grid_a_tacs.items()}
        g_dof = fisici[ind_p[free_n]]
        self.etichette_f = np.array([(tacs_a_grid[i // 6], i % 6 + 1) for i in g_dof])

    def reduce(self, K, M):
        """
        K_ff = T^T K_gg T  e  M_ff = T^T M_gg T
        """
        Kgg = K[self.fisici][:, self.fisici]
        Mgg = M[self.fisici][:, self.fisici]
        Kff = (self.T_gf.T @ Kgg @ self.T_gf).tocsc()
        Mff = (self.T_gf.T @ Mgg @ self.T_gf).tocsc()
        return Kff, Mff

    def expand(self, u_f):
        """
        Start from a vector of the f set obtains the vector of the g set that TACS knows how to use.
        """
        u = np.zeros(6 * self.n_nodes)
        u[self.fisici] = self.T_gf @ u_f
        return u


# ---------------------------------------------------------------------------
# 4. EIGENVALUE PROBLEM
# ---------------------------------------------------------------------------

class Factorization:
    """
    Solves  (K - sigma M) x = b.
    """

    def __init__(self, Kff, Mff, sigma):
        A = (Kff - sigma * Mff).tocsc()
        if _cholmod is not None:
            self.solve = _cholmod(A)
        else:
            self.solve = sla.splu(A, permc_spec="MMD_AT_PLUS_A").solve


def natural_modes(Kff, Mff, n_modes=10, sigma=-1.0, fatt=None):
    """
    First n_modes eigenvalues lambda = omega^2 and Phi modes (normalized wrt the mass: Phi^T M Phi = I) of K where phi = lambda M phi.
    """
    if fatt is None:
        fatt = Factorization(Kff, Mff, sigma)
    n = Kff.shape[0]
    OPinv = sla.LinearOperator((n, n), matvec=fatt.solve, dtype=float)
    lam, Phi = sla.eigsh(Kff, k=n_modes, M=Mff, sigma=sigma, OPinv=OPinv,
                         which="LM", tol=1e-12)
    order = np.argsort(lam)
    lam, Phi = lam[order], Phi[:, order]
    Phi = Phi / np.sqrt(np.einsum("ij,ij->j", Phi, Mff @ Phi))
    return lam, Phi


def hz_frequencies(lam):
    return np.sqrt(np.abs(lam)) / (2.0 * np.pi)


# ---------------------------------------------------------------------------
# 5. DESIGN VARIABLES
# ---------------------------------------------------------------------------

def set_thickness(fea, x):
    """
    Assign the vector of x-thicknesses to TACS (one per PSHELL).
    """
    v = fea.assembler.createDesignVec()
    v.getArray()[:] = x
    fea.assembler.setDesignVars(v)


# ---------------------------------------------------------------------------
# 6. ANALITICAL DERIVATIVES:  psi^T (dK/dx) phi   and   psi^T (dM/dx) phi
# ---------------------------------------------------------------------------
"""
    TACS dynamic residual is R = K(x) u + M(x) u_tt.
    addAdjointResProducts computes  psi^T dR/dx  analytically.
    When u = phi and u_tt = 0  ->  psi^T (dK/dx) phi
    When u = 0  and u_tt = phi ->  psi^T (dM/dx) phi
"""

def _product(fea, psi, phi, quale):
    asm = fea.assembler
    v_psi, v_phi, zero = asm.createVec(), asm.createVec(), asm.createVec()
    v_psi.getArray()[:] = psi
    v_phi.getArray()[:] = phi
    if quale == "K":
        asm.setVariables(v_phi, zero, zero)
    else:
        asm.setVariables(zero, zero, v_phi)
    dfdx = asm.createDesignVec()
    asm.addAdjointResProducts([v_psi], [dfdx])
    dfdx.beginSetValues(TACS.ADD_VALUES)
    dfdx.endSetValues(TACS.ADD_VALUES)
    asm.setVariables(zero, zero, zero)        # rimette a zero lo stato
    return dfdx.getArray().copy()


def dK_product(fea, psi, phi):
    """
    Vector (one per variable) of  psi^T (dK/dx_i) phi.
    psi and phi are full vectors of TACS
    """
    return _product(fea, psi, phi, "K")


def dM_product(fea, psi, phi):
    """
    Vector (one per variable) of  psi^T (dM/dx_i) phi.
    """
    return _product(fea, psi, phi, "M")
