"""
Ordine dei DOF per nodo: [u (assiale), v (trasversale), theta (rotazione)].
Nessun vincolo applicato: K e M sono quelle della struttura libera (33 x 33).
"""

import os
import numpy as np


# ---------------------------------------------------------------
# MATRICI LOCALI DELL'ELEMENTO
# DOF: [u1, v1, theta1, u2, v2, theta2]
# ---------------------------------------------------------------
def element_stiffness(E, A, J, l):
    EA_l  = E * A / l
    EJ_l3 = E * J / l**3
    EJ_l2 = E * J / l**2
    EJ_l  = E * J / l
    return np.array([
        [ EA_l,   0,         0,        -EA_l,   0,         0       ],
        [ 0,      12*EJ_l3,  6*EJ_l2,   0,     -12*EJ_l3,  6*EJ_l2 ],
        [ 0,      6*EJ_l2,   4*EJ_l,    0,     -6*EJ_l2,   2*EJ_l  ],
        [-EA_l,   0,         0,         EA_l,   0,         0       ],
        [ 0,     -12*EJ_l3, -6*EJ_l2,   0,      12*EJ_l3, -6*EJ_l2 ],
        [ 0,      6*EJ_l2,   2*EJ_l,    0,     -6*EJ_l2,   4*EJ_l  ],
    ])


def element_mass(rho, A, l):
    m_ax   = rho * A * l / 6.0
    m_bend = rho * A * l / 420.0
    return np.array([
        [2*m_ax,   0,              0,               m_ax,     0,              0             ],
        [0,        156*m_bend,     22*l*m_bend,      0,        54*m_bend,     -13*l*m_bend   ],
        [0,        22*l*m_bend,    4*l**2*m_bend,    0,        13*l*m_bend,   -3*l**2*m_bend ],
        [m_ax,     0,              0,               2*m_ax,    0,              0             ],
        [0,        54*m_bend,      13*l*m_bend,      0,        156*m_bend,    -22*l*m_bend   ],
        [0,       -13*l*m_bend,   -3*l**2*m_bend,    0,       -22*l*m_bend,    4*l**2*m_bend ],
    ])


# ---------------------------------------------------------------
# ASSEMBLAGGIO come funzione
# ---------------------------------------------------------------
def crea_MK(E, A, J, rho, L, n_elements):

    # np.broadcast_to trasforma un numero singolo in un array di n_elements valori tutti uguali;
    # se e' gia' un array della lunghezza giusta, lo lascia com'e'.
    E   = np.broadcast_to(np.asarray(E,   dtype=float), (n_elements,))
    A   = np.broadcast_to(np.asarray(A,   dtype=float), (n_elements,))
    J   = np.broadcast_to(np.asarray(J,   dtype=float), (n_elements,))
    rho = np.broadcast_to(np.asarray(rho, dtype=float), (n_elements,))

    n_nodes = n_elements + 1
    l = L / n_elements              # lunghezza di ciascun elemento
    dof_per_node = 3                # u, v, theta
    n_dof = n_nodes * dof_per_node

    K = np.zeros((n_dof, n_dof))
    M = np.zeros((n_dof, n_dof))

    for e in range(n_elements):
        # Le matrici K e M si calcolano qui, DENTRO il ciclo, e non fuori
        # perche' ogni elemento ha le sue proprieta' E[e], A[e], J[e], rho[e]
        Ke = element_stiffness(E[e], A[e], J[e], l)
        Me = element_mass(rho[e], A[e], l)

        n1, n2 = e, e + 1
        dofs = [3*n1, 3*n1 + 1, 3*n1 + 2, 3*n2, 3*n2 + 1, 3*n2 + 2]
        for i in range(6):
            for j in range(6):
                K[dofs[i], dofs[j]] += Ke[i, j]
                M[dofs[i], dofs[j]] += Me[i, j]

    return K, M


# ---------------------------------------------------------------
# Se lanci direttamente questo file (python modello_numerico.py) fa quello che faceva il tuo
# script: crea la trave uniforme e salva i .npy. Se invece il file viene importato da main.py,
# questo blocco NON viene eseguito.
# ---------------------------------------------------------------
if __name__ == "__main__":
    K, M = crea_MK(E=210e3, A=1e3, J=8.33e4, rho=7.85e-9, L=1000, n_elements=10)
    here = os.path.dirname(os.path.abspath(__file__))
    np.save(os.path.join(here, "K.npy"), K)
    np.save(os.path.join(here, "M.npy"), M)
    print(f"K shape: {K.shape}, M shape: {M.shape} - salvate in {here}")
