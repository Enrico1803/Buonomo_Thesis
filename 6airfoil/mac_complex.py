"""
Il MAC tra due vettori phi_r (riferimento) e phi_m (corrente) e':

                       |phi_r^H phi_m|^2
    MAC = ------------------------------------
           (phi_r^H phi_r) * (phi_m^H phi_m)

    dove ^H = trasposto coniugato (per vettori reali coincide con ^T).

    - vale 1 se i due modi hanno la stessa forma (anche se hanno ampiezza o segno diversi;
      per vettori complessi: anche se differiscono per un fattore complesso qualsiasi, cioe' una fase);
    - vale 0 se i due modi sono ortogonali (forme completamente diverse).

Modifica rispetto alla versione per modi reali:
    con .T e **2 su vettori complessi il numeratore e le norme diventano numeri complessi
    senza significato. Con il coniugato e il modulo il MAC torna reale e compreso tra 0 e 1.
    Per vettori reali il risultato e' identico a prima.
"""

import jax
import jax.numpy as jnp


def matrice_mac(phi_rif, phi_corr):
    """
    Questa funzione crea la matrice MAC tra tutti i modi di riferimento e i modi correnti.

    phi_rif  : matrice (n_dof x N), ogni colonna e' un modo di riferimento (reale o complesso)
    phi_corr : matrice (n_dof x M), ogni colonna e' un modo corrente (reale o complesso)
    return   : matrice reale (N x M). L'elemento [i, j] della matrice MAC indica la relazione
               tra il modo di riferimento i e il modo corrente j.
    """
    # phi_rif.conj().T = trasposto coniugato (per un vettore reale conj() non fa nulla).
    # Il modulo al quadrato rende il numeratore reale e fa si' che segno e fase non contino piu'.
    numeratore = jnp.abs(phi_rif.conj().T @ phi_corr) ** 2    # Matrice N x M, reale

    # Denominatore: norma al quadrato di ciascun modo, sum |phi_k|^2 (reale e positiva).
    norma_rif = jnp.sum(jnp.abs(phi_rif) ** 2, axis=0)        # (N,)  un valore per modo di riferimento
    norma_corr = jnp.sum(jnp.abs(phi_corr) ** 2, axis=0)      # (M,)  un valore per modo corrente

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
    mac = matrice_mac(phi_rif, phi_corr)                      # (N x M), reale
    N = mac.shape[0]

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
