"""
The MAC is:

            (phi_r^T phi_m)^2
MAC = ------------------------------------
        (phi_r^T phi_r) * (phi_m^T phi_m)

 =1 if the 2 modes have the same shape
 =0 if the 2 modes are othogonals

The element [i, j] of the MAC matrix gives the relation among reference mode i and current mode j.
"""

import jax
import jax.numpy as jnp

def mac_matrix(phi_rif, phi_corr):
    """
    This function creates the MAC matrix among the reference and the current modes.

    Input: phi_rif (reference modes), phi_corr (current modes)
    Output: MAC matrix
    """

    return (phi_rif.T @ phi_corr) ** 2 / (jnp.sum(phi_rif ** 2, axis=0)[:, None] * jnp.sum(phi_corr ** 2, axis=0)[None, :])


def compute_mac(phi_rif, phi_corr, unique_pairing=True):
    """
    Unique_pairing :
        False: For each reference mode I take the current mode with the highest value of MAC.
                2 reference modes can be related to the same current mode
        True: Every reference mode can be used just once 

    Output:
        mac_tracciato: (N,) MAC value between the reference mode i and the related current mode
        idx: (N,) index (column of phi_corr) of the current mode related to the reference mode i
    """
    mac = mac_matrix(phi_rif, phi_corr)        # (N x M)
    N = mac.shape[0]                                          

    mac_fisso = jax.lax.stop_gradient(mac)     # The choice of the MAC cannot be derived. This command is necessay to stop AD

    if not unique_pairing:
        idx = jnp.argmax(mac_fisso, axis=1)    # For each row (reference mode) the max value is identified 
    else:

        idx = jnp.zeros(N, dtype=int)
        lavoro = mac_fisso
        n_col = mac.shape[1]
        for _ in range(N):                                    
            pos = jnp.argmax(lavoro)                          
            i, j = pos // n_col, pos % n_col
            idx = idx.at[i].set(j)
            lavoro = lavoro.at[i, :].set(-1.0).at[:, j].set(-1.0)

    mac_tracciato = mac[jnp.arange(N), idx]

    return mac_tracciato, idx
