"""
This function scales a Nastran FEM model into a smaller version of the structure.

All the dimensions are multiplied by lambda (default 1/5), while Young's
modulus, Poisson's ratio and density are unchanged (same material).
Lumped masses follow the same logic: mass x lambda^3, inertias x lambda^5.

The input files must contain bulk data only, like the uCRM-9 files:
no executive or case control, no BEGIN BULK. 

The scaled files are written in large field format (16 characters).
"""

import argparse
import datetime
import io
import os
import sys

import numpy as np
from pyNastran.bdf.bdf import BDF

# ---------------------------------------------------------------------------
# CONFIGURATION (the following are the parameters used when the script is run without arguments)
# ---------------------------------------------------------------------------
LAMBDA = 1.0 / 5.0
INPUT_FILES = [
    'uCRM-9_wingbox_coarse.bdf',
    'uCRM-9_engine_mass_coarse.bdf',
    'uCRM-9_LETE_masses_coarse.bdf',
    'uCRM-9_fuel_mass_20_percent_coarse.bdf',
]
OUTPUT_DIR = 'scaled_model_1_5'                     # folder where the output files are saved

# ---------------------------------------------------------------------------
# set with all the card names for which the scrpt does the scaling
SCALED_CARDS = {'GRID', 'CORD2R', 'PSHELL','CQUADR', 'CONM2'}

# set with the unchaged card names
UNCHANGED_CARDS = { 'MAT2', 'RBE2', 'RBE3', 'SPC', 'ENDDATA'}

SHELLS = {'CQUADR'}


def read_bdf_file(path, xref=False):
    """
    This function reads a bulk-data-only file.

    Input: path of the file
    """
    model = BDF(debug=None)                         # creation of an empty model
    model.read_bdf(path, punch=True, xref=xref)     # fills the model. punch = True means that the file contains only bulk data. No SOL, CEND or BEGIN BULK
    return model


def check_cards(model, path):
    """
    Stops the script if the file contains cards without a scaling rule.
    """
    unknown = sorted(set(model.card_count) - SCALED_CARDS - UNCHANGED_CARDS)            # unknown contains the cards for which there is not a scaling rule
    if unknown:                                                                         # If there are unknown cards the script is interrupted and the following message is shown
        sys.exit(f'\nERROR: {os.path.basename(path)} contains cards without a scaling rule. The cards that give problem are: {", ".join(unknown)}.\n')


def scale_point(xyz, coord_type, lam):
    """
    Scales a point given in the coordinates of a rectangular ('R': x, y, z), 
    cylindrical ('C': R, theta, z) or spherical ('S': R, theta, phi) system. 
    The angles are not scaled.

    Input: coordinates; type of ref system, value of lambda
    Output: coordinates of the nodes scaled
    """
    p = np.array(xyz, dtype=float)                  # creates a copy of the coordinates as a numpy vector
    if coord_type == 'R':
        p *= lam                                    # if the ref syst is rectangular the coord are multiplied per lambda
    elif coord_type == 'C':
        p[[0, 2]] *= lam                            # if the ref syst is cylindr the rotation is not multiplied
    elif coord_type == 'S':
        p[0] *= lam                                 # if the ref syst is spherical only the radius is scaled (the 2 angle no)
    else:
        raise ValueError(f'unknown coordinate system type: {coord_type}')
    return p


def scale_model(model, lam):
    """
    Applies the geometric scaling to the model saved in memory.

    Input: original model, lambda value
    """
    def coord_type(cid):
        return model.coords[cid].Type               # output: 'R', 'C' or 'S'

    for node in model.nodes.values():                               # for each node of the ref model
        node.xyz = scale_point(node.xyz, coord_type(node.cp), lam)  # coordinates of the nodes in the scaled configuration

    for cid, cs in model.coords.items():
        if cid != 0 and cs.type in ('CORD2R', 'CORD2C', 'CORD2S'):
            t = coord_type(cs.rid)                                  # type of the coordinate system
            cs.e1 = scale_point(cs.e1, t, lam)
            cs.e2 = scale_point(cs.e2, t, lam)
            cs.e3 = scale_point(cs.e3, t, lam)

    # PSHELL
    for prop in model.properties.values():
        if prop.type != 'PSHELL':                                   # only PSHELL properties are accepted
            continue
        if prop.t is not None:
            prop.t *= lam                                           # if there is a thickness its value is multiplied per lambda

        # When reading, pyNastran sets Z1/Z2 to the default -T/2, +T/2 of the
        # original model: if they are not scaled, the old values end up in the file.
        if prop.z1 is not None:
            prop.z1 *= lam
        if prop.z2 is not None:
            prop.z2 *= lam

        if prop.nsm:
            prop.nsm *= lam                                         # if the mass per unit area is different from 0 also this one is scaled

    # Shell elements (this block is not necessary for the uCRM)
    for elem in model.elements.values():                            # cycle on all the elements
        if elem.type not in SHELLS:                                 # if an element is not a shell it is skipped
            continue
        if elem.zoffset:                                            # if the ZOFFSET is =! from 0 the value is scaled
            elem.zoffset *= lam
        if elem.tflag == 0:                                         # if TFLAG = 0 the values have to be scaled
            for name in ('T1', 'T2', 'T3', 'T4'):
                value = getattr(elem, name, None)
                if value is not None:
                    setattr(elem, name, value * lam)

    # CONM2 (lumped masses)
    for mass in model.masses.values():                              # cycle on all the lumped masses
        mass.mass *= lam**3                                         # the concentrated mass is scaled
        mass.X = lam * np.asarray(mass.X, dtype=float)              # the offsets are scaled
        mass.I = lam**5 * np.asarray(mass.I, dtype=float)           # the 6 inertias are scaled

    # SPC
    # An SPC card specifies 1. which node is constrained, 2. which dof's are locked and 3. the magnitude by which those dof's are to be displaced. 
    # The first two parameters clearly do not scale; only the third one might. It only scales if its value is non-zero; otherwise, it is irrelevant.
    # The script accepts only 0 displacements because in Nastran an imposed displacement refers to both translations and rotations. Then one cannot scale using lambda because, otherwise, also the rotation would be scaled
    for spc_list in model.spcs.values():
        for spc in spc_list:
            if spc.type == 'SPC' and any(d for d in spc.enforced):
                sys.exit(f'\nERROR: SPC {spc.conid} has non-zero enforced displacements. This case is not implemented in this code.')


def output_name(path, lam):
    """
    uCRM-9_wingbox_coarse.bdf -> uCRM-9_wingbox_coarse_scale_1_5.bdf
    """
    base, ext = os.path.splitext(os.path.basename(path))
    inverse = 1.0 / lam
    label = f'scale_1_{round(inverse)}'
    return f'{base}_{label}{ext or ".bdf"}'


def write_bdf_file(model, path_out, path_in, lam):
    """
    This function writes the scaled model bdf in large field format.
    """
    text = io.StringIO()
    model.write_bdf(text, size=16, is_double=False, enddata=False, close=False)
    header = (
        '$ ----------------------------------------------------------------------\n'
        f'$ Geometric scaling of {os.path.basename(path_in)} with lambda = {lam:g} \n'
        '$ E, nu and rho unchanged. \n'
        '$ ----------------------------------------------------------------------\n')
    with open(path_out, 'w', encoding='utf-8') as f:
        f.write(header + text.getvalue())


def main():
    parser = argparse.ArgumentParser(
        description='Geometric scaling of Nastran bulk data files (E, nu, rho unchanged).')
    
    parser.add_argument('file', nargs='*', help='bulk data files to scale (default: INPUT_FILES in the script)')
    parser.add_argument('--scale', type=float, default=LAMBDA, help=f'length scale factor lambda (default {LAMBDA:g})')
    parser.add_argument('--out', default=OUTPUT_DIR, help=f'output folder (default {OUTPUT_DIR})')
    args = parser.parse_args()

    input_files = args.file or INPUT_FILES
    lam = args.scale                                        # lambda value
    if lam <= 0.0:
        sys.exit('ERROR: lambda must be positive.')
    for p in input_files:                                   # error if one of the input files is not found
        if not os.path.isfile(p):
            sys.exit(f'ERROR: file not found: {p}')
    
    os.makedirs(args.out, exist_ok=True)                    # output folder

    print(f'GEOMETRIC SCALING  lambda = {lam:g} ')
    print(f'{datetime.datetime.now():%Y-%m-%d %H:%M}')

    for p in input_files:                                               # cycle over the input files
        model = read_bdf_file(p)
        check_cards(model, p)
        
        scale_model(model, lam)                                         # scaling of the model
        out_path = os.path.join(args.out, output_name(p, lam))          # output path
        write_bdf_file(model, out_path, p, lam)

if __name__ == '__main__':
    main()