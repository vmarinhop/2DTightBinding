# %% PACKAGES ##################################################################
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from itertools import product
# %% PACKAGES ##################################################################


# %% BUILD HAMILTONIAN #########################################################
################################################################################    
# any site can be written as:
# r_alpha = \sum_i n_ia_i + d_alpha
# with alpha, i = 0, 1 and n_i are integers
# running from 0 to L - 1
############################ BUILDING BLOCKS ###################################
def index_with_pbc(i, L):  
    return i%L

def flat_idx(n, L):
    return (n[0]%L) + (n[1]%L)*L

def neighbors(x, y):
    return [(x + 1, y), (x, y + 1)]
    
def empty_Hamiltonian(N):
    H = np.zeros([N**2, N**2], dtype = complex)
    return H
############################ BUILDING BLOCKS ###################################

############################ FIRST-NEIGHBORS ###################################
def fill_H1N(L, hopping_strength, on_site_strength,
             hopping_disorder_strength, on_site_disorder_strength,  
             disorder_configuration = None, p_disorder = 0.5,
             disorder_type='bimodal'
             ):
    
    H1N = empty_Hamiltonian(L)
    
    if disorder_configuration is None or len(disorder_configuration) == 0:
        disorder_realization = np.random.uniform(0.0, 1.0, L**2)
    else:
        disorder_realization = disorder_configuration

    # --- Disordered Case ---
    if hopping_disorder_strength > 0.0 or on_site_disorder_strength > 0.0:
        
        for i, j in product(range(L), repeat = 2):
            nFrom = i + j*L
            for ni, nj in neighbors(i, j):
                nTo = index_with_pbc(ni, L) + index_with_pbc(nj, L)*L
                
                if nFrom < nTo:
                    if disorder_type == 'bimodal':
                        sign = 1 if disorder_realization[nTo] > p_disorder else -1
                        val = hopping_strength*(1 + sign*hopping_disorder_strength)
                    elif disorder_type == 'uniform':
                        val = hopping_disorder_strength*disorder_realization[nTo]
                    else:
                        raise ValueError("disorder_type must be 'bimodal' or 'uniform'")
                        
                    H1N[nFrom, nTo] = val
                    H1N[nTo, nFrom] = val

        if disorder_type == 'bimodal':
            for i, j in product(range(L), repeat=2):
                nFrom = i + j*L
                sign = 1 if disorder_realization[nFrom] > p_disorder else -1
                H1N[nFrom, nFrom] = on_site_strength*(1 + sign*on_site_disorder_strength)
        
        elif disorder_type == 'uniform':
            H1N += on_site_disorder_strength*np.diag(disorder_realization)

    # --- Clean / No Disorder Case ---
    else:
        for i, j in product(range(L), repeat=2):
            nFrom = i + j*L
            H1N[nFrom, nFrom] = on_site_strength 
            
            for ni, nj in neighbors(i, j):
                nTo = index_with_pbc(ni, L) + index_with_pbc(nj, L)*L
                if nFrom < nTo:
                    H1N[nFrom, nTo] = hopping_strength
                    H1N[nTo, nFrom] = hopping_strength

    return H1N
############################ FIRST-NEIGHBORS ###################################
# %% BUILD HAMILTONIAN #########################################################

# %% SPECTRAL/WAVEFUNCTION STATISTICS ##########################################
########################## INVERSE PARTICIPATION RATIO #########################
def compute_IPR(Psi):
    store_IPR = []
    for wf in Psi:
        store_IPR.append(np.sum(np.abs(wf)**4))
    return np.array(store_IPR) 
########################## INVERSE PARTICIPATION RATIO #########################
########################## CONSECUTIVE GAP RATIO ###############################
def compute_r(Eigvals):
    Eigvals = np.array(Eigvals)
    N = len(Eigvals)
    bandCenter = int(N/2)
    subset = np.arange(bandCenter - 2, bandCenter + 3, dtype = int)
    delta = np.diff(Eigvals)
    num = delta[1 : ] + 1e-8
    denom = delta[0 : -1] + 1e-8
    ratio = num/denom
    return np.minimum(ratio, 1/ratio)
########################## CONSECUTIVE GAP RATIO ###############################
# %% SPECTRAL/WAVEFUNCTION STATISTICS ##########################################





