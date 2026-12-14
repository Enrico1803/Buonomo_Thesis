"""
ucrm_aero_package.py contains the tools to obtain the unsteady aerodynamic matrices (AIC) of the uCRM-9 wing with
PanelAero and to connect them to the structural modes computed with TACS.

This file should NOT be run on its own. It is imported by extract_AIC_Qhh.py.

Functions:
  1. read_caero1(...)                           reads the CAERO1 cards and identifies the 4 corner points of every aerodynamic panel
  2. build_aerogrid(...)                        builds the "aerogrid" dictionary used by PanelAero
  3. mirror_left(...)                           creates the left half wing
  4. aic_symmetric(...)                         AIC matrices Qjj(Ma, k) of the half wing
  5. read_wingbox(...) / spline_nodes(...)      structural nodes used as centres of the spline for splining
  6. rbf_coupling_matrix(...)                   coupling matrix H of Rendall & Allen
  7. aero_spline(...)                           H at the 25% points (l) and at the 75% points (j) of every panel
                                                (method "rbf" = Rendall & Allen, or "tps2d_rigid_chord" = IPS + rigid chord)
  8. modal_translations(...)                    translations of the spline nodes taken from eigenvectors.npy / etichette_f.npy
  9. generalized_aero_forces(...)               generalized aerodynamic forces Qhh(Ma, k) = Phi^T (aero) Phi

Conventions:
    -axes: x downstream, y towards the right wing tip, z up
    -downwash w_j positive = positive angle of attack ; 
    -Delta Cp = Qjj * w_j / V
    -aerodynamic force acting on a panel = q * Delta cp * A * N
    -reduced frequency k = omega * c_ref / (2 V)  (Nastran definition). PanelAero instead wants omega / V = 2 k / c_ref: conversion done inside aic_symmetric().
"""

import copy
import re
import time
import numpy as np
from scipy.linalg import lu_factor, lu_solve


# ---------------------------------------------------------------------------
# 1. CAERO1 READING
# ---------------------------------------------------------------------------
def _nastran_float(s):
    """
    Converts a Nastran number into a float that can be read by Python.

    Input: nastran number
    Output: float
    """
    s = s.strip()       # erases the empty spaces at the beginning, and end, of a line
    if s == "":
        return 0.0      # if the row is empty the output is 0.0                                
    try:
        return float(s)
    except ValueError:
        m = re.match(r"^([+-]?[0-9.]+)([+-][0-9]+)$", s)
        return float(m.group(1) + "E" + m.group(2))


def _fields(line):
    """
    This function splits a Nastran card in its fields.
    If there are commas these are used to split the card in the different fields.
    Otherwise it uses the fact that Nastran card have a standard length of 80 characters divided in 10 fields by 8 characters each.

    Input: Nastran card
    Output: the fieds
    """
    line = line.rstrip("\n\r")          # erases \n or \r from the end of each row
    if "," in line:
        return [f.strip() for f in line.split(",")]
    line = line.ljust(80)
    return [line[i:i + 8].strip() for i in range(0, 80, 8)]


def read_caero1(path):
    """
    Input: the path of a CAERO1 file.
    Output: ID of each panel, its 4 corners and their coordinates (n_panels, 4, 3)

         4 o---------o 3        1 = leading edge of the root
           |         |          2 = trailing edge of the inner side
    u -->  | l  k  j |          3 = trailing edge of the outer side
           |         |          4 = leading edge of tip
         1 o---------o 2

    l is the point where there is the line of vortices or doublets
    j is the control point: the point where it is required that the flow follow the surface.
    """
    with open(path) as fid:
        lines = [l for l in fid if l.strip() and not l.lstrip().startswith("$")]    # the CAERO1 file is read. the comments and the empty lines are ignored
    corners, ids = [], []                                                           # 2 empty lists where the corners and the IDs of the panels will be saved

    i = 0
    while i < len(lines):
        f = _fields(lines[i])                                                       # every bulk Nastran card is split in its fields
        if f[0].upper().startswith("CAERO1"):
            eid, nspan, nchord = int(f[1]), int(f[4] or 0), int(f[5] or 0)          # it reads the ID of the CAERO1 card, the number of panels along the chord and the number along the span
            if f[3] not in ("", "0"):                                               # verifies that all the CAERO1 cards are expressed wrt the reference system
                raise ValueError(f"Error! Only the basic coordinate system is supported")
            if nspan == 0 or nchord == 0:
                raise ValueError(f"CAERO1 {eid}: something wrong regarding the numer of panels along span or length (or both)")
            g = _fields(lines[i + 1])                                               # the code moves to the second line of CAERO1 card
            p1 = np.array([_nastran_float(v) for v in g[1:4]])                      # p1 is composed by the coordinates (x,y,z) of point 1
            x12 = _nastran_float(g[4])                                              # chord at the root
            p4 = np.array([_nastran_float(v) for v in g[5:8]])                      # p4 is composed by the coordinates (x,y,z) of point 4
            x43 = _nastran_float(g[8])                                              # chord at the tip
            p2 = p1 + [x12, 0.0, 0.0]                                               # p2 is composed by the coordinates (x,y,z) of point 2
            p3 = p4 + [x43, 0.0, 0.0]                                               # p3 is composed by the coordinates (x,y,z) of point 3

            s = np.linspace(0.0, 1.0, nspan + 1)                                    # discretization of the wing along the span
            c = np.linspace(0.0, 1.0, nchord + 1)                                   # discretization of the wing along the chord

            le = p1[None, :] + s[:, None] * (p4 - p1)                               # LE points coordinates
            te = p2[None, :] + s[:, None] * (p3 - p2)                               # TE points coordinates
            G = le[None, :, :] + c[:, None, None] * (te - le)[None, :, :]           # interpolatio to find the corner points of all the panels

            n = 0
            for js in range(nspan):
                for jc in range(nchord):
                    corners.append([G[jc, js], G[jc + 1, js], G[jc + 1, js + 1], G[jc, js + 1]])    # the corners are saved in the order shown in the drawing in the description of this function
                    ids.append(eid + n)
                    n += 1
            i += 2                                                                  # +2 because each CAERO1 card is composed by 2 rows
        else:
            i += 1
    return np.array(corners), np.array(ids)


# ---------------------------------------------------------------------------
# 2. AEROGRID
# ---------------------------------------------------------------------------

def build_aerogrid(corners, ids=None):
    """
                                l2
                     4 o-----------------o 3          1 = LE of the inner side (root)
                       |  .P3______      |
    y                  |  |              |            2 = TE of the inner side
    |               b1 | l.      .k  .j  | b2         3 = TE of the outer side
    |                  |  |              |
    |                  |  .P1_____       |            4 = LE of the outer side (tip)
    |_______x        1 o-----------------o 2
                                l1

    Input: panelization obtained with read_caero1 function (corners and ID of each panel)
    Output: for each panel: ID, lm (vector where the 3 points l, k, j lay), area, unit normal, positions of l,k and j,
            numbers of panels and position of all the corners
    """
    p1, p2, p3, p4 = corners[:, 0], corners[:, 1], corners[:, 2], corners[:, 3]     # the 4 corners are separated
    l1, l2, b1, b2 = p2 - p1, p3 - p4, p4 - p1, p3 - p2                             # computation of the edge vectors
    lm, bm = 0.5 * (l1 + l2), 0.5 * (b1 + b2)                                       # computation of the mean vectors of each panel
    N = np.cross(l1, b1)                                                            # normal to the plane that contains these 2 vectors (cross product between the two)
    N = N / np.linalg.norm(N, axis=1)[:, None]                                      # each normal vector is normalized with its own euclidean norm
    n = len(corners)                                                                # number of grid nodes

    return {"ID": np.arange(n) if ids is None else np.asarray(ids),
            "l": lm[:, 0].copy(),                                   # mean chord of the panel
            "A": np.linalg.norm(np.cross(lm, bm), axis=1),          # area of the panel
            "N": N,                                                 # unit normal
            "offset_l": p1 + 0.25 * lm + 0.5 * b1,                  # 25% chord
            "offset_k": p1 + 0.50 * lm + 0.5 * b1,                  # 50% chord
            "offset_j": p1 + 0.75 * lm + 0.5 * b1,                  # 75% chord
            "offset_P1": p1 + 0.25 * l1,                            # P1 is one end of the doublet / vortex line
            "offset_P3": p4 + 0.25 * l2,                            # P3 is the other end of the doublet / vortex line
            "n": n,                                                 # number of panels
            "corners": corners}                                     # coordinates of all the corners



def mirror_left(corners):
    """
    This function builds the geometry of the left half wing starting from the geometry of the right half. 
    The corner points are re-ordered so that also the left panels are defined from LEFT to RIGHT and the normal is towards positive values of z.
    (x, y, z) --> (x, -y, z)
    """
    c = corners.copy()
    c[:, :, 1] *= -1.0
    return c[:, [3, 2, 1, 0], :]


def full_span_aerogrid(corners):
    """
    This function build the aerogrid of the complete wing.

    It is necessary to consider the whole wing, and not just half, becuase in a panel method every panel induces a veocity on the others.
    Due to this the results obtained using only 1 half of the wing would not be realistic.

    Even if the full wing is regarded the number of unknown is not incremented.
    That's because the motion is considered either symmetric or antisymmetric.
    Therefore once the unknown is computed for a certain panel on the wing it can be mirrored. The sign is +/- depending on the fact that the mode is symmetric / antisymmetric.
    """
    return build_aerogrid(np.concatenate([corners, mirror_left(corners)]))  # mirroring, then concatenate and finally building of the mesh


# ---------------------------------------------------------------------------
# 3. AIC MATRICES
# ---------------------------------------------------------------------------

def aic_symmetric(aerogrid_full, Ma_list, k_list, c_ref, symmetry="symmetric", method="quartic", verbose=True):
    """
    Qjj of the half wing for every Mach number and every reduced frequency k = omega c_ref / (2V).
    Delta cp = Qjj (n x n) * w_j / V

    
    w_j is the downwash: velocity of the flow normal to the surface of the panel. Derives from the movement of the structure.
    l is the point where there is the line of vortices or doublets
    j is the control point: the point where it is required that the flow follow the surface.     
    Q_ij is the downwash that a unit pressure jump on panel j induces at the control point of panel i.


    The complete wing is built (all panels left -> right) and the symmetry is applied afterwards:
        symmetric motion     : Qjj = Q_RR + Q_RL
        antisymmetric motion : Qjj = Q_RR - Q_RL


    Full explanation of the "method" at https://elib.dlr.de/136536/
    "method" selects how the kernel of the DLM is integrated along the doublet line of each panel. It can be either "quartic" or "parabolic"

    Output: complex array of dimension (n_Ma, n_k, n panels half wing, n panels half wing).
            For each pair of Mach and K it contains the AIC matrix of the right halfwing
    """
    from panelaero import VLM, DLM

    n2 = aerogrid_full["n"]                                                 # number of panels on both the halfwings
    n = n2 // 2
    sign = {"symmetric": 1.0, "antisymmetric": -1.0}[symmetry]              # positive sign for a symmetric motion; negative sign for an antisymmetric motion
    rhs = np.vstack([np.eye(n), sign * np.eye(n)])                          # the downwash of each panel happens also on the correspective on the other half wing. positive / negative depending on symmetric / antisymmetric motion
    out = np.zeros((len(Ma_list), len(k_list), n, n), dtype=complex)        # array vector for the output 

    for im, Ma in enumerate(Ma_list):
        t0 = time.time()
        A_vlm, _ = VLM.calc_Ajj(copy.deepcopy(aerogrid_full), Ma)           # VLM steady matrix. Depends only on geometry and Ma value

        for ik, k in enumerate(k_list):
            A = A_vlm.astype(complex)
            if k > 0.0:                                                     # if k is different from 0 the unsteady part is added to the steady one using DLM
                A = A + DLM.calc_Ajj(copy.deepcopy(aerogrid_full), Ma, 2.0 * k / c_ref, method=method)      # DLM
            
            out[im, ik] = -np.linalg.solve(A, rhs)[:n]
            if verbose:
                print(f" For Ma = {Ma:.3f} and k = {k:6.3f} the necessary time is ({time.time() - t0:5.1f} s)")
    return out


# ---------------------------------------------------------------------------
# 4. STRUCTURAL NODES
# ---------------------------------------------------------------------------

def read_wingbox(path):
    """
    Reader of uCRM-9_wingbox_coarse.bdf (only this bdf because the wingbox is the only component that gets meshed)

    Output: dictionary with structural nodes ids, coordinates, elements, family of every pid and SPC dofs of every grid.
    """
    grids, quads, family, spc = {}, [], {}, {}
    current = None
    with open(path) as fid:
        lines = fid.readlines()
    i = 0
    while i < len(lines):
        L = lines[i]
        if L.startswith("$"):
            if "family" in L:
                current = L.split("family")[1].strip()              # if there is a comment with the word family in it: it memories the family of this group
        elif L.startswith("GRID*"):
            L2 = lines[i + 1]
            grids[int(L[8:24])] = (_nastran_float(L[40:56]), _nastran_float(L[56:72]), _nastran_float(L2[8:24]))
            i += 1
        elif L.startswith("GRID"):
            f = _fields(L)
            grids[int(f[1])] = tuple(_nastran_float(v) for v in f[3:6])
        elif L.startswith("CQUADR") or L.startswith("CQUAD4"):
            f = _fields(L)
            pid = int(f[2])
            quads.append((int(f[1]), pid, [int(v) for v in f[3:7]]))
            family.setdefault(pid, current)
        elif L.startswith("SPC1"):
            f = _fields(L)
            comps = f[2]
            for v in f[3:9]:
                if v:
                    spc.setdefault(int(v), set()).update(int(c) for c in comps)
        elif L.startswith("SPC") and not L.startswith(("SPCADD", "SPCD")):
            f = _fields(L)
            for g, c in ((f[2], f[3]), (f[5], f[6])):
                if g:
                    spc.setdefault(int(g), set()).update(int(ch) for ch in c)
        i += 1
    ids = np.array(sorted(grids))
    return {"ids": ids, "xyz": np.array([grids[g] for g in ids]), "quads": quads, "family": family, "spc": spc}


def spline_nodes(wingbox, skins=("WING_L_SKIN", "WING_U_SKIN"), frame=("WING_RIBS", "WING_SPARS")):
    """
    This function decides which structural nodes can be used as center of the spline.

    Notice that this function works only if the bdf file has a classificaton of the different families (like in the uCRM9 case)

    Output: grid ids and coordinates (n_s, 3).
    """
    on_skin, on_frame = set(), set()                                            # 2 empty sets are created. in these there qre the nodes that belong to at least 1 element of the skin and to 1 element of ribs/spars 
    
    for eid, pid, nodes in wingbox["quads"]:                                    # for all the elements in the bdf file
        name = wingbox["family"][pid] or ""                                     # identifies (if he manages) the family of eah element
        if name.startswith(skins):                                              # if the element belongs to the skin the 4 nodes of it are added to the skin set 
            on_skin.update(nodes)
        if frame is not None and name.startswith(frame):                        # same but for ribs or spars
            on_frame.update(nodes)
    sel = np.array(sorted(on_skin if frame is None else on_skin & on_frame))    # this line finds the nodes that belong to both the skin and the frame. puts all these nodes in an array
    pos = {g: k for k, g in enumerate(wingbox["ids"])}                          # this is a dictionary that relates to each node ID the coordinates of the node
    return sel, wingbox["xyz"][[pos[g] for g in sel]]


# ---------------------------------------------------------------------------
# 5. SPLINE: RADIAL BASIS FUNCTIONS OF RENDALL & ALLEN
# ---------------------------------------------------------------------------
""""
For every displacement componenet the spline looks for a function of the type:
s(x) = Σᵢ gamma_i · phi (‖x - x_i‖) + a_0 + a_x·x + a_y·y + a_z·z

Where:  xi are the structural nodes (not all, just those used for the splining)
        phi the RBF
        gamma_i the weights of the RBF
        a_0 + a_x·x + a_y·y + a_z·z is a linear polynomial

There are n structural nodes (those used for the splining only) + 4 unknowns
"""
def _wendland_c0(r, R):
    """
    Wendland_C0 type of basis function.
    r is the distance between 2 generic points; R is the support radius (defines the influence area of the RBF)
    """                             
    xi = np.clip(r / R, 0.0, 1.0)                       # xi is the non-dimensionalized coordinate. = 0 at the center and = 1 at R and beyond
    return (1 - xi)**2                                  # wendland function: φ(ξ) = (1 − ξ)^2

def _wendland_c2(r, R):
    """
    Wendland_C2 type of basis function.
    r is the distance between 2 generic points; R is the support radius (defines the influence area of the RBF)
    """                             
    xi = np.clip(r / R, 0.0, 1.0)                       # xi is the non-dimensionalized coordinate. = 0 at the center and = 1 at R and beyond
    return (1.0 - xi) ** 4 * (4.0 * xi + 1.0)           # wendland function: φ(ξ) = (1 − ξ)^4 * (4ξ + 1)

def _wendland_c4(r, R):
    """
    Wendland_C4 type of basis function.
    r is the distance between 2 generic points; R is the support radius (defines the influence area of the RBF)
    """                             
    xi = np.clip(r / R, 0.0, 1.0)                       # xi is the non-dimensionalized coordinate. = 0 at the center and = 1 at R and beyond
    return (1 - xi)**6 * (35*xi**2 + 18*xi + 3)         # wendland function

def _gaussian(r, R):
    """
    gaussian type of basis function.
    r is the distance between 2 generic points; R is the support radius (defines the influence area of the RBF)
    """                             
    xi = r / R                                          # xi is the non-dimensionalized coordinate. = 0 at the center and = 1 at R and beyond
    return np.exp(-xi**2)                               # gaussian function

def _thin_plate(r, R=None):                         
    """
    This is another type of RBF called TPS. 
    The difference wrt wendland is that it doesnt use a support radius and therefore its value is not null over a certain distance.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(r > 0.0, r ** 2 * np.log(r), 0.0)   # TPS: phi(r) = r² ln r with φ(0) = 0


BASIS = {"wendland_c2": _wendland_c2, "tps": _thin_plate, "gaussian": _gaussian, "wendland_c0": _wendland_c0, "wendland_c4": _wendland_c4}


def _distance(A, B, bias):
    """
    Input: A and B are 2 sets of nodes, bias has a weight for each coordinate
    Output: biased distance between the 2 points A and B

    Biased norm: sqrt(kx dx^2 + ky dy^2 + kz dz^2), bias = (kx, ky, kz).
    The coefficients is a measure of how much a given axis direction is insignificant for building the interpolation.

    If, for example, bias=(1.0, 100.0, 1.0) the distance along y is sqrt(100) times more important than the distance along x or z.
    But remember that a big distance implies that the RBF has a small influence. 
    Therefore a big y coefficient implies that the interpolation is strongly influenced by the points in the xz (chordwise) plane.

    """
    d2 = np.zeros((len(A), len(B)))                                     # matrix with the square of the distance
    for c in range(A.shape[1]):
        d2 += bias[c] * (A[:, c][:, None] - B[:, c][None, :]) ** 2      # squared biased distance between points A and B
    return np.sqrt(d2)


def rbf_coupling_matrix(xs, xa, basis="wendland_c2", support_radius=200.0, bias=(1.0, 100.0, 1.0)):
    """
    This function builds the coupling matrix H: u_a = H u_s and f_s = H^T f_a

    Input:  Coordinates of the N structural nodes used as RBF centres. xs is an array of dimension (N, d)
            Coordinates of the aerodynamic points where the interpolation is evaluated. xa is an array of dimension (Na, d)
            type of RBF (the basis). one can either use: "wendland_c0", "wendland_c2", "wendland_c4", "gaussian" or "tps"
            support radius 
            bias
    
    Output: H : (Na, N) array

    Matematical formulation:

    P = [1  xs]                       shape (N, d+1)    ,  rows [1  x_i  y_i  z_i]
    Phi_ij = phi(||xs_i - xs_j||)     shape (N, N)

           | 0   P^T |                                   |  0  |   d+1 rows
    C_ss = |         |   shape (N+d+1, N+d+1),     X_s = |     |
           | P   Phi |                                   | x_s |   N rows

    X_s = C_ss a
    """

    f = BASIS[basis]                                                    # choooses the type of RBF that will be used
    ns, d = xs.shape                                                    # structural points used for the splining and 2D or 3D space (3 for RBF and 2 for TPS)
    P = np.hstack([np.ones((ns, 1)), xs])                               # values of the monome for the linear polynomial [1 x y z]

    C = np.zeros((ns + d + 1, ns + d + 1))                              # System matrix. Dimension: (ns + d + 1) x (ns + d + 1)
    C[:d + 1, d + 1:] = P.T                                             # top right block
    C[d + 1:, :d + 1] = P                                               # bottom left block
    C[d + 1:, d + 1:] = f(_distance(xs, xs, bias), support_radius)      # bottom right block

    A = np.hstack([np.ones((len(xa), 1)), xa, f(_distance(xa, xs, bias), support_radius)])

    Z = lu_solve(lu_factor(C), A.T)                                     # CZ = A^T --> Z = C^-1 A^T
    return Z[d + 1:, :].T


def box_edges(wingbox, front="WING_SPARS/LE_SPAR", rear="WING_SPARS/TE_SPAR", band=0.4):
    """
    This function identifies the average position of the spar nodes. Booth x and y coordinates.
    Its like if we were drawing 2 lines that allow to understand where the front and rear spar are positioned.

    Input: dictionary with the infos regarding the structural mesh, family name of front and rear spar
    Output: x of the front and rear spar as a function of y.    
    """
    pos = {g: k for k, g in enumerate(wingbox["ids"])}
    sets = {front: set(), rear: set()}                  # creation of a dictionary with 2 empty sets. One for the IDs of the nodes of the front spar and the other with the IDs of the nodes of the rear spar

    for eid, pid, nodes in wingbox["quads"]:            # this cycle allows to identify the sets of the front and rear nodes spar
        name = wingbox["family"][pid] or ""
        for key in sets:
            if name.startswith(key):
                sets[key].update(nodes)

    XF = wingbox["xyz"][[pos[g] for g in sets[front]]]  # coordinates of the nodes of the front spar
    XR = wingbox["xyz"][[pos[g] for g in sets[rear]]]   # coordinates of the nodes of the rear spar

    y = np.linspace(wingbox["xyz"][:, 1].min(), wingbox["xyz"][:, 1].max(), 300)    # creation of an array of 300 values between min y coordinate and max y coordinate
    xf = np.array([XF[np.abs(XF[:, 1] - yy) < band, 0].mean() for yy in y])         # this line allows to compute the average x of the front spar for every point (of the 300)
    xr = np.array([XR[np.abs(XR[:, 1] - yy) < band, 0].mean() for yy in y])         # this line allows to compute the average x of the rear spar for every point (of the 300)
    return y, xf, xr


def _rigid_chord_rows(H_of, P, edges, margin):
    """
    This function allows to connect the structural nodes displacements to the aerodynamic nodes that are outside the wingbox.
    The solution is that outside the wingbox, the displacement varies linearly along the chord.
    """
    y = P[:, 1]                                                                 # this function computes the y coordinate of all the aerodynamic points

    a, b = np.interp(y, edges[0], edges[1]), np.interp(y, edges[0], edges[2])   # a and b are the coordinates of front and rear spar
    xF, xR = a + margin * (b - a), b - margin * (b - a)                         # xF and xR are the coordinates of 2 structural point close to the spars but slightly inside the wingbox
    
    H = H_of(P)                         # TPS interpolation at the actual position of the aerodynamic point
    HF = H_of(np.c_[xF, y])             # TPS interpolation near the front spar
    HR = H_of(np.c_[xR, y])             # TPS interpolation near the rear spar
    
    out = (P[:, 0] < xF) | (P[:, 0] > xR)                       # identifies the points outside the wingbox
    t = ((P[:, 0] - xF) / (xR - xF))[:, None]                   # t is the non dimensionalized coordinate that states where the point is wrt to front and rear spar
    H[out] = (HF + t * (HR - HF))[out]                          # H(x,y) = H_F(y) + t*(H_R(y) - H_F(y))
    return H


def aero_spline(wingbox, aerogrid, method="rbf", basis="wendland_c2", support_radius=200.0, bias=(1.0, 100.0, 1.0),
                margin=0.02, skins=("WING_L_SKIN", "WING_U_SKIN"), frame=("WING_RIBS", "WING_SPARS")):
    """
    This function actually builds the H matrix for the splining.
    It gives H at the 25% points (l, where the force acts) and at the 75% points (j, where the downwash is imposed).

    Input: structural mesh, aerodynamic mesh, method, rbf type, support radius, bias for the distance, margin (used only by tps2d_rigid_chord) and which sets of structural nodes should be used for the splining

    method = "rbf"              : rbf approach explaind in Rendall and Allen paper (3D field)
    method = "tps2d_rigid_chord": tps only in the xy plane, only structural nodes of the bottom skin, no biased norm. Outside the wingbox, linear variation of the displacement along the chord.
    """
    n = aerogrid["n"]                                                                               # panels number       
    pts = np.vstack([aerogrid["offset_l"], aerogrid["offset_j"]])                                   # array with all the l and j points of the aerodynamic mesh

    if method == "rbf":
        ids, xs = spline_nodes(wingbox, skins, frame)
        H = rbf_coupling_matrix(xs, pts, basis=basis, support_radius=support_radius, bias=bias)
        options = {"basis": basis, "support_radius": support_radius, "bias": bias}

    elif method == "tps2d_rigid_chord":
        ids, xs = spline_nodes(wingbox, skins=("WING_L_SKIN",))
        edges = box_edges(wingbox)
        H = _rigid_chord_rows(lambda P: rbf_coupling_matrix(xs[:, :2], P[:, :2], basis="tps", bias=(1.0, 1.0)), pts, edges, margin)
        options = {"margin": margin}
    else:
        raise ValueError(method)
    
    return {"grid_ids": ids, "xyz": xs, "H_l": H[:n], "H_j": H[n:], "method": method, "options": options,
            "dx_lj": aerogrid["offset_j"][:, 0] - aerogrid["offset_l"][:, 0]}


# ---------------------------------------------------------------------------
# 6. MODES ON THE SPLINE NODES
# ---------------------------------------------------------------------------

def modal_translations(Phi_f, labels_f, grid_ids, spc):
    """
    This function, using TACS eigenvectors, identifies the structural displacement u_s necessary to find the aerodynamic ones: u_a = H u_s

    Input:
        Phi_f:      eigenvector matrix (n_f, m). Every column is a mode. Every row is a dof of the set f
        labels_f:   matrix that states to which node every row of Phi_f is related
        grid_ids:   IDs of the center of each spline
        spc:        dictionary with the set of all the constrained dofs
    Output   : U = translations u_x, u_y, u_z of the spline nodes.
    """

    row = {(int(g), int(c)): r for r, (g, c) in enumerate(labels_f)}        # dictionary that states every node dof to which row of labels_f is related
    U = np.zeros((3, len(grid_ids), Phi_f.shape[1]))                        # array for the final result
    missing = []
    for i, g in enumerate(grid_ids):                                        # cycle over the structural nodes used for the splining
        for c in (1, 2, 3):                                                 # cycle over the 3 tranlsations (x,y,z)
            r = row.get((int(g), c))                                        # lookf for the row of the dof considered
            if r is not None:
                U[c - 1, i] = Phi_f[r]                                      # Phi_f[r] is the value of that dof across all the modes combined
            
            elif c not in spc.get(int(g), ()):                              # this elif occurs if the dof is not in the f set
                missing.append((int(g), c))
    
    if missing:
        raise ValueError(f"{len(missing)} dofs are neither in the f set nor constrained by SPC.")
    return U


# ---------------------------------------------------------------------------
# 7. GENERALIZED AERODYNAMIC FORCES
# ---------------------------------------------------------------------------

def panel_displacements(spl, aerogrid, U):
    """
    Normal displacement at l and at j and slope of every panel for every mode.
    h = N . u = N_y u_y + N_z u_z (u_x does not produce downwash).
    Output: h_l, h_j, slope (n_panels, m)
    """
    Ny, Nz = aerogrid["N"][:, 1][:, None], aerogrid["N"][:, 2][:, None]
    h_l = Ny * (spl["H_l"] @ U[1]) + Nz * (spl["H_l"] @ U[2])
    h_j = Ny * (spl["H_j"] @ U[1]) + Nz * (spl["H_j"] @ U[2])
    return h_l, h_j, (h_j - h_l) / spl["dx_lj"][:, None]


def generalized_aero_forces(Qjj, k_list, c_ref, spl, aerogrid, U):
    """
    Qhh (n_Ma, n_k, m, m): the generalized aerodynamic force on mode r due to mode s is  q_inf * Qhh[r, s] * eta_s.
        w_j / V = -( dh/dx + i (2k / c_ref) h_j )        (rotation + plunge velocity, harmonic motion e^{i omega t})
        Delta cp = Qjj w_j / V ,   F_panel = q_inf Delta cp A (along N, applied at l)
        Qhh = h_l^T diag(A) Qjj W                        (virtual work of the panel forces on the modal displacement)
    Flutter equation (p-k):  [ p^2 Mhh + Khh - q_inf Qhh(Ma, k) ] eta = 0 , with Mhh = I, Khh = diag(omega^2) for
    mass-normalized modes.
    """
    h_l, h_j, slope = panel_displacements(spl, aerogrid, U)
    A = aerogrid["A"][:, None]
    out = np.zeros(Qjj.shape[:2] + (h_l.shape[1], h_l.shape[1]), dtype=complex)
    for ik, k in enumerate(k_list):
        W = -(slope + 1j * (2.0 * k / c_ref) * h_j)
        for im in range(Qjj.shape[0]):
            out[im, ik] = h_l.T @ (A * (Qjj[im, ik] @ W))
    return out