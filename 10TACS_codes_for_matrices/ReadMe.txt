Last updated: December 12, 2026 at 18:00


This folder contains the Python pipeline developed to:
1. Compute the flutter speed of the uCRM9 wing.
2. Reduce the original FEM model, provided in Nastran BDF format, to a geometrically similar model with dimensions scaled down by a factor of 5 (1:5 scale).
3. Optimize the reduced model so that its structural dynamic behaviour reproduces that of the original full-scale structure.


Folder structure

The main folder contains the following Python scripts:
ucrm_tacs_package.py
extract_K_M_matrices.py
ucrm_aero_package.py
extract_AIC_Qhh.py
ucrm_flutter_package.py
flutter_analysis.py


The main subfolders are organized as follows:


FEM/
Contains the original Nastran BDF files describing the uCRM9 wing FEM model.


other_functions/
Contains additional Python scripts used for post-processing, result verification, and auxiliary operations, such as reading binary files.


scaled_model_1_5/
Contains the BDF files of the geometrically scaled (1:5) wing model, together with scale_fem.py, the Python script used to generate them from the original FEM model.


Flutter_with_Nastran/
Contains the files related to the flutter analysis performed using MSC Nastran, including the input BDF files, supporting scripts, and simulation results.

3_layers_K_M_matrices/
extract_K_M_matrices.py output files obtained with the 3 layers approach explained in extract_K_M_matrices.py

automatic_K_M_matrices/
extract_K_M_matrices.py output files obtained with the TACS standard approach
