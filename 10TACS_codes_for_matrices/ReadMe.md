Last updated: December 12, 2026 at 18:00



\################################################################################################



This folder contains the Python pipeline developed to:

1\. Compute the flutter speed of the uCRM9 wing.

2\. Reduce the original FEM model, provided in Nastran BDF format, to a geometrically similar model with dimensions scaled down by a factor of 5 (1:5 scale).

3\. Optimize the reduced model so that its structural dynamic behaviour reproduces that of the original full-scale structure.



\################################################################################################



#### Folder structure

The main folder contains the following Python scripts:



ucrm\_tacs\_package.py      :

extract\_K\_M\_matrices.py  : this python file uses the function written in ucrm tacs package to build the model, 
                              assemble K and M matrices, reduce the matrices to the F set, solve the eigenvalue problem 
                              keeping only the first N modes wanted.

ucrm\_aero\_package.py      :

extract\_AIC\_Qhh.py        :

ucrm\_flutter\_package.py   :

flutter\_analysis.py        :



\################################################################################################



#### Subfolders:

The main subfolders are organized as follows:





##### FEM/

Contains the original Nastran BDF files describing the uCRM9 wing FEM model.





##### other\_functions/

Contains additional Python scripts used for post-processing, result verification, and auxiliary operations, such as reading binary files.





##### scaled\_model\_1\_5/

Contains the BDF files of the geometrically scaled (1:5) wing model, together with scale\_fem.py, the Python script used to generate them from the original FEM model.





##### Flutter\_with\_Nastran/

Contains the files related to the flutter analysis performed using MSC Nastran, including the input BDF files, supporting scripts, and simulation results.





##### 3\_layers\_K\_M\_matrices/

extract\_K\_M\_matrices.py output files obtained with the 3 layers approach explained in extract\_K\_M\_matrices.py





##### automatic\_K\_M\_matrices/

extract\_K\_M\_matrices.py output files obtained with the TACS standard approach



