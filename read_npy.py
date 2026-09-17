import numpy as np

np.set_printoptions(threshold=np.inf)
K = np.load("/home/enrico_buonomo/progetti/FENIAX/examples/ArgyrisBeam/FEM/Ka.npy")

print(K)
print(K.shape)