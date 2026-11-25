"""
                       |phi_r^H phi_m|^2
    MAC = ------------------------------------
           (phi_r^H phi_r) * (phi_m^H phi_m)

    where ^H = conjugate transpose.

"""

import jax
import jax.numpy as jnp


def mac_matrix(phi_rif, phi_corr):
    """
    This function creates the MAC matrix using the reference and the current modes.

    phi_rif  : matrix (n_dof x N), each column is a reference mode
    phi_corr : matrix (n_dof x M), each column is a current mode
    return   : real matrix (N x M). The element [i, j] of the MAC matrix shows the relation between the reference mode i and the current mode j.
    """

    norma_rif = jnp.sum(jnp.abs(phi_rif) ** 2, axis=0)        # (N,)  1 value for each reference mode
    norma_corr = jnp.sum(jnp.abs(phi_corr) ** 2, axis=0)      # (M,)  1 value for each current mode

    denominator = norma_rif[:, None] * norma_corr[None, :]   # (N x M)

    return jnp.abs(phi_rif.conj().T @ phi_corr) ** 2 / denominator


def compute_mac(phi_rif, phi_corr, unique_pairing=False):
    """
    unique_pairing :
        False: for each reference mode i take the current mode with the highest MAC. 
                There is the chance that 2 reference modes can be paired with the same current mode.
        True: The most similar couples are paired and each current mode can be used only once.

    return:
        mac_tracciato : (N,) MAC between the reference mode i and the current that has been paired
        idx           : (N,) index of which current mode has been paired to the reference mode i
    """
    mac = mac_matrix(phi_rif, phi_corr)
    N = mac.shape[0]

    mac_fisso = jax.lax.stop_gradient(mac)

    if not unique_pairing:
        idx = jnp.argmax(mac_fisso, axis=1)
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
