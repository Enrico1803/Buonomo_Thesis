"""
Matrici K e M di ma scritte con JAX.

    - modello_numerico.py : come Nastran -> dK/dx e dM/dx solo con differenze finite
    - modello_jax.py      : formule note -> dK/dx e dM/dx esatte con AD
"""

import jax.numpy as jnp


def element_stiffness(E, A, J, l):
    EA_l  = E * A / l
    EJ_l3 = E * J / l**3
    EJ_l2 = E * J / l**2
    EJ_l  = E * J / l
    return jnp.array([
        [ EA_l,   0.,        0.,       -EA_l,   0.,        0.      ],
        [ 0.,     12*EJ_l3,  6*EJ_l2,   0.,    -12*EJ_l3,  6*EJ_l2 ],
        [ 0.,     6*EJ_l2,   4*EJ_l,    0.,    -6*EJ_l2,   2*EJ_l  ],
        [-EA_l,   0.,        0.,        EA_l,   0.,        0.      ],
        [ 0.,    -12*EJ_l3, -6*EJ_l2,   0.,     12*EJ_l3, -6*EJ_l2 ],
        [ 0.,     6*EJ_l2,   2*EJ_l,    0.,    -6*EJ_l2,   4*EJ_l  ],
    ])


def element_mass(rho, A, l):
    m_ax   = rho * A * l / 6.0
    m_bend = rho * A * l / 420.0
    return jnp.array([
        [2*m_ax,   0.,             0.,              m_ax,     0.,             0.            ],
        [0.,       156*m_bend,     22*l*m_bend,     0.,       54*m_bend,     -13*l*m_bend   ],
        [0.,       22*l*m_bend,    4*l**2*m_bend,   0.,       13*l*m_bend,   -3*l**2*m_bend ],
        [m_ax,     0.,             0.,              2*m_ax,   0.,             0.            ],
        [0.,       54*m_bend,      13*l*m_bend,     0.,       156*m_bend,    -22*l*m_bend   ],
        [0.,      -13*l*m_bend,   -3*l**2*m_bend,   0.,      -22*l*m_bend,    4*l**2*m_bend ],
    ])


def crea_MK(E, A, J, rho, L, n_elements):
    
    # jnp.broadcast_to trasforma un numero singolo in un array di n_elements con valori tutti uguali;
    # se e' gia' un array della lunghezza giusta, lo lascia com'e'.
    E   = jnp.broadcast_to(jnp.asarray(E,   dtype=float), (n_elements,))
    A   = jnp.broadcast_to(jnp.asarray(A,   dtype=float), (n_elements,))
    J   = jnp.broadcast_to(jnp.asarray(J,   dtype=float), (n_elements,))
    rho = jnp.broadcast_to(jnp.asarray(rho, dtype=float), (n_elements,))

    n_nodes = n_elements + 1
    l = L / n_elements
    n_dof = 3 * n_nodes

    K = jnp.zeros((n_dof, n_dof))
    M = jnp.zeros((n_dof, n_dof))

    for e in range(n_elements):
        Ke = element_stiffness(E[e], A[e], J[e], l)
        Me = element_mass(rho[e], A[e], l)
        n1, n2 = e, e + 1
        dofs = jnp.array([3*n1, 3*n1 + 1, 3*n1 + 2, 3*n2, 3*n2 + 1, 3*n2 + 2])
        # jnp.ix_(dofs, dofs) seleziona il blocco 6x6 (righe dofs, colonne dofs) in un colpo solo:
        # equivale ai due cicli for i / for j del tuo script
        K = K.at[jnp.ix_(dofs, dofs)].add(Ke)
        M = M.at[jnp.ix_(dofs, dofs)].add(Me)

    return K, M
