"""
Confronto energia dei modi di vibrare della struttura per diverse dimensioni della mesh.
"""

import numpy as np
import jax.numpy as jnp
from portale_fem import build_portale
from main_portale import modal_analysis

def calcola_frazioni_energia(phi, Ka_parts):
    """
    Calcola la frazione di energia di deformazione per: 
    [assiale, torsione, flessione nel piano, flessione fuori piano]
    Matematicamente l'energia di deformazione di un singolo modo è: E = /phi^T K /phi
    """
    E = jnp.einsum("im,kij,jm->mk", phi, Ka_parts, phi) 
    # In questa riga calcoliamo E usando però non K ma le parti di K. Quindi troviamo l'energia di deformazione assiale, torsionale, fless nel piano e fless fuori dal piano
    return E / E.sum(1, keepdims=True)

def ottieni_etichette(frac):
    """
    Genera le etichette 'F1', 'P1', 'T1', 'A1' basate sull'energia dominante.
    Per farlo legge le percentuali di energia calcolate per ogni modo e individua l'energia dominante
    """
    codici = ["A", "T", "P", "F"]
    counts = {c: 0 for c in codici}
    labels = []
    for f in frac:
        c = codici[int(np.argmax(f))]
        counts[c] += 1
        labels.append(f"{c}{counts[c]}")
    return labels

def confronta_energia_modi():
    n_el_1 = 5
    n_el_2 = 30
    n_modi = 10

    # 1. Costruzione modelli
    modello_1 = build_portale(num_elements=n_el_1)
    modello_2 = build_portale(num_elements=n_el_2)

    # 2. Analisi modale
    lam_1, phi_1 = modal_analysis(modello_1["Ka"], modello_1["Ma"], num_modes=n_modi)
    lam_2, phi_2 = modal_analysis(modello_2["Ka"], modello_2["Ma"], num_modes=n_modi)

    # 3. Calcolo energie di deformazione
    frac_1 = np.asarray(calcola_frazioni_energia(phi_1, modello_1["Ka_parts"]))
    frac_2 = np.asarray(calcola_frazioni_energia(phi_2, modello_2["Ka_parts"]))

    # 4. Generazione etichette
    labels_1 = ottieni_etichette(frac_1)
    labels_2 = ottieni_etichette(frac_2)

    # 5. Stampa tabellare del confronto
    print("--- Confronto Energie (5 elementi vs 30 elementi) ---")
    print(f"{'Modo':<5} | {'Label 5 el':<12} | {'Label 30 el':<12} | {'Energia Dominante 5 el':<25} | {'Energia Dominante 30 el':<25}")
    print("-" * 85)
    
    for m in range(n_modi):
        # Identifica l'indice dell'energia dominante (0=A, 1=T, 2=P, 3=F)
        idx_dom_5 = np.argmax(frac_1[m])
        idx_dom_30 = np.argmax(frac_2[m])
        
        # Estrae la percentuale
        perc_5 = frac_1[m, idx_dom_5] * 100
        perc_30 = frac_2[m, idx_dom_30] * 100
        
        print(f"{m+1:<5} | {labels_1[m]:<12} | {labels_2[m]:<12} | {perc_5:>5.1f}%                     | {perc_30:>5.1f}%")

if __name__ == "__main__":
    confronta_energia_modi()