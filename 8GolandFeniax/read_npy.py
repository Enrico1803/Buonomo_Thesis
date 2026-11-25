import numpy as np

np.set_printoptions(threshold=np.inf)
K = np.load("/home/enrico_buonomo/thesis/feniax-mac-thesis/8GolandFeniax/risultati_dinamica_coppia/DynamicSystem_s1/t.npy")
# M = np.load("/home/enrico_buonomo/thesis/feniax-mac-thesis/CB_Nastran/Cant_Beam2/M.npy")


print("========================================")
print("La matrice è:", K)
print("========================================")

"""
print("\n La matrice è:", M)
print("========================================")
print("\n Dimensione:", M.shape)
"""