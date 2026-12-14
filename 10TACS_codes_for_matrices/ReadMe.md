Last update of this ReadMe file: December 14, 2026 at 18:30



\################################################################################################



This folder contains the Python pipeline developed to:

1\. Compute the flutter speed of the uCRM9 wing.

2\. Reduce the original FEM model, provided in Nastran BDF format, to a geometrically similar model with dimensions scaled down by a factor of 5 (1:5 scale).

3\. Optimize the reduced model so that its structural dynamic behaviour reproduces that of the original full-scale structure.



\################################################################################################



### Folder structure

The main folder contains the following Python scripts. The pipeline has three stages. Each stage has a package.



ucrm\_tacs\_package.py      : collection of functions necessary to build the TACS model from the BDF (standard pyTACS model or 3 layer model), 
                              assemble K and M, remove the RBE and SPC DOFs, and solve the eigenvalue problem.

extract\_K\_M\_matrices.py  : this python file builds the structural model, assembles K and M, reduces the matrices to the F set, 
                              solves the eigenvalue problem keeping only the first N modes wanted. Results saved in `results/tacs/`.

ucrm\_aero\_package.py      : collection of functions necessary to read the CAERO1 panels, compute the unsteady AIC matrices with PanelAero, 
                              build the spline between structural and aerodynamic points, and compute the generalized aerodynamic forces.

extract\_AIC\_Qhh.py        : this python file computes the AIC matrices of the wing for the chosen Mach numbers and reduced frequencies, 
                              builds the spline and projects the aerodynamic forces on the structural modes. Results saved in `results/aero/`.

ucrm\_flutter\_package.py   : collection of functions necessary to build the reduced modal model, solve the flutter equation with the p-k method, 
                              follow the modes with the MAC, find flutter and divergence speeds and draw the plots.

flutter\_analysis.py        : computes the flutter speed of the wing with the PK method at constant altitude, together with the divergence speed. 
                              draws the V-f, V-g, root locus and mode participation plots. Results saved in `results/flutter/`.



\################################################################################################



### Subfolders:

The main subfolders are organized as follows:





#### FEM/

Contains the original Nastran BDF files describing the uCRM9 wing FEM model.





#### scaled\_model\_1\_5/

Contains the BDF files of the geometrically scaled (1:5) wing model, together with scale\_fem.py, the Python script used to generate them from the original FEM model.





#### Flutter\_with\_Nastran/

Contains the files related to the flutter analysis performed using MSC Nastran, including the input BDF files, supporting scripts, and simulation results.




#### results

Contains the following folders:

##### 3\_layers\_K\_M\_matrices/

extract\_K\_M\_matrices.py output files obtained with the 3 layers approach explained in extract\_K\_M\_matrices.py





##### automatic\_K\_M\_matrices/

extract\_K\_M\_matrices.py output files obtained with the TACS standard approach



