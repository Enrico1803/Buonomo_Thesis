"""
Il MAC tra due vettori phi_r (riferimento) e phi_m (corrente) e':

                     (phi_r^T phi_m)^2
    MAC = ------------------------------------
           (phi_r^T phi_r) * (phi_m^T phi_m)

    - vale 1 se i due modi hanno la stessa forma (anche se hanno ampiezza o segno diversi);
    - vale 0 se i due modi sono ortogonali (forme completamente diverse).
"""

import jax
import jax.numpy as jnp

def matrice_mac(phi_rif, phi_corr):
    """
    Questa funzione crea la matrice MAC tra tutti i modi di riferimento e i modi correnti.

    phi_rif  : matrice (n_dof x N), ogni colonna e' un modo di riferimento
    phi_corr : matrice (n_dof x M), ogni colonna e' un modo corrente
    return   : matrice (N x M). L'elemento [i, j] della matrice MAC indica la relazione tra il modo di riferimento i e il  modo corrente j.
    """
    # Elevo al quadrato perchè così il segno non conta piu'
    numeratore = (phi_rif.T @ phi_corr) ** 2                  # Matrice N x M

    # Denominatore: norma al quadrato di ciascun modo.
    norma_rif = jnp.sum(phi_rif ** 2, axis=0)                 # (N,)  un valore per modo di riferimento
    norma_corr = jnp.sum(phi_corr ** 2, axis=0)               # (M,)  un valore per modo corrente

    #   norma_rif[:, None]  trasforma il vettore (N,) in una colonna (N x 1)
    #   norma_corr[None, :] trasforma il vettore (M,) in una riga    (1 x M)
    denominatore = norma_rif[:, None] * norma_corr[None, :]   # (N x M)

    return numeratore / denominatore


def calcola_mac(phi_rif, phi_corr, abbinamento_unico=False):
    """
    abbinamento_unico :
        False (come nel paper): per ogni modo di riferimento si prende il modo corrente
              con MAC massimo. Due modi di riferimento POTREBBERO essere abbinati allo stesso modo corrente.
        True: si abbinano le coppie piu' simili e ogni modo corrente puo' essere usato una sola volta

    return:
        mac_tracciato : (N,) MAC tra il modo di riferimento i e il modo corrente a esso abbinato
        idx           : (N,) indice (colonna di phi_corr) del modo corrente abbinato al modo di riferimento i
    """
    mac = matrice_mac(phi_rif, phi_corr)                      # (N x M)
    N = mac.shape[0]                                          # .shape = dimensioni della matrice

    # La SCELTA dell'abbinamento e' un'operazione senza derivata.
    # jax.lax.stop_gradient dice a JAX di non derivare attraverso questa scelta.
    # La derivata passera' comunque attraverso i valori del MAC dei modi scelti (ultima riga della funzione).
    mac_fisso = jax.lax.stop_gradient(mac)

    if not abbinamento_unico:
        # jnp.argmax(A, axis=1) restituisce, per ogni riga (modo di riferimento), la posizione del valore massimo.
        idx = jnp.argmax(mac_fisso, axis=1)                   # (N,)
    else:
        # Abbinamento unico: N volte si cerca la coppia con MAC piu' alto in tutta la matrice,
        # la si fissa, e si eliminano la sua riga e la sua colonna mettendole a -1.
        idx = jnp.zeros(N, dtype=int)
        lavoro = mac_fisso
        n_col = mac.shape[1]
        for _ in range(N):                                    # "_" = variabile del ciclo che non ci serve
            pos = jnp.argmax(lavoro)                          # posizione del massimo nella matrice "srotolata"
            i, j = pos // n_col, pos % n_col                  # riga = divisione intera, colonna = resto
            idx = idx.at[i].set(j)
            lavoro = lavoro.at[i, :].set(-1.0).at[:, j].set(-1.0)

    # Per ogni modo di riferimento i (righe 0, 1, ..., N-1) si prende il MAC nella colonna idx[i].
    # jnp.arange(N) = [0, 1, ..., N-1]; mac[righe, colonne] prende gli elementi a coppie (righe[k], colonne[k]).
    mac_tracciato = mac[jnp.arange(N), idx]                   # (N,)

    return mac_tracciato, idx
