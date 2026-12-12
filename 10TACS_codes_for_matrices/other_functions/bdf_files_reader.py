"""
This python file reads the bdf of the wing in 2 modes:
  1. Automatic (standard) reading of pyTACS
  2. Other approach that uses 3 layers
"""

import warnings
from collections import Counter

from tacs import pyTACS
import ucrm_tacs_package as ut

warnings.filterwarnings("ignore", category=DeprecationWarning)

# ----------------------------------------------------------------------
# (1) Automatic Reading
# ----------------------------------------------------------------------
print("======= Automatic Reading =======")
fea = pyTACS(ut.MODEL_BDF)                                                        # pyTACS reads the bdf file and all his INCLUDE

bdf = fea.getBDFInfo()                                                            # this command gives in output a pynastran bdf object zith all the infos in the bdf file
print("The following are parameters from the bdf file:")
print("number of nodes:", len(bdf.nodes), " number of elements:", len(bdf.elements),
      " masses:", len(bdf.masses), " RBE:", len(bdf.rigid_elements))
print("types of elements:", dict(Counter(e.type for e in bdf.elements.values())))

fea.initialize()                                                                  # creates the elements for TACS 
print("nodes in TACS:", fea.assembler.getNumNodes(), "(These are both the nodes of the GRID and the fake ones related to RBE)")
print("elements in TACS:", fea.assembler.getNumElements())
print("'fake' nodes related to the multipliers:", len(fea.getLocalMultiplierNodeIDs()))

# ----------------------------------------------------------------------
# (2) 3 layers approach
# ----------------------------------------------------------------------
print("\n====== 3 layers approach ======")
fea_e = ut.model_creation(ut.MODEL_BDF, model="exact", silent = "True")
x0 = fea_e.getOrigDesignVars()     # valori iniziali delle variabili
print("elements present in the TACS model:", fea_e.assembler.getNumElements())
print("design variables (1 for each PSHELL card):", len(x0))
