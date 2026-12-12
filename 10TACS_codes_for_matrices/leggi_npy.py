import numpy as np
import os

eigenvalues = np.load("3_layers_K_M_matrices/eigenvalue.npy")
print(eigenvalues)
print("##############################################")

eigenvalues2 = np.load("automatic_K_M_matrices/eigenvalue.npy")
print(eigenvalues2)

# hz = np.load("results/hz_frequencies.npy")
# print(hz)