import numpy as np

np.set_printoptions(threshold=np.inf)
K = np.load("/home/enrico_buonomo/thesis/feniax-mac-thesis/CB_Nastran/Cant_Beam2/K.npy")
M = np.load("/home/enrico_buonomo/thesis/feniax-mac-thesis/CB_Nastran/Cant_Beam2/M.npy")

print("========================================")
print("La matrice è:", K)
print("========================================")
print("\n Dimensione:", K.shape)
print("========================================")

print("\n La matrice è:", M)
print("========================================")
print("\n Dimensione:", M.shape)