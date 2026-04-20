# %% PACKAGES ##################################################################
from joblib import Parallel, delayed
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import aux_physics as aux
import pandas as pd
import numpy as np
import itertools
import time
# %% PACKAGES ##################################################################

# %% PARALLEL COMPUTATION ######################################################
def solve_single_realization(L, hopping_strength, on_site_strength,
                             hopping_disorder_strength, on_site_disorder_strength, realization_idx):
    
    rng = np.random.RandomState(realization_idx)
    disorder = rng.uniform(0.0, 1.0, L**2)
    
    H1 = aux.fill_H1N(L, hopping_strength, on_site_strength,
                      hopping_disorder_strength, on_site_disorder_strength, disorder)
    
    evals, U = np.linalg.eigh(H1)
    results = []

    IPR = aux.compute_IPR(U)
    results.append({'L': L,
                       'hopping_strength': hopping_strength,
                       'on_site_strength': on_site_strength,
                       'hopping_disorder': hopping_disorder_strength,
                       'on_site_disorder': on_site_disorder_strength,
                       'realization': realization_idx,
                       'IPR': IPR.tolist(),
                       'eigvals': evals.tolist(),
                       'eigenfunction0': U[ : , int(L**2/2) - 1].tolist(),
                       'eigenfunction1': U[ : , int(L**2/2)].tolist(),
                       'eigenfunction2': U[ : , int(L**2/2) + 1].tolist(),
                       })           
    return results

def tight_binding_disordered(L, hoppingArray, onsiteArray, hoppingDisorder, onsiteDisorder, configurations):   
    parameters = itertools.product(
                    [L],
                    hoppingArray,
                    onsiteArray,
                    [hoppingDisorder],
                    [onsiteDisorder],
                    range(configurations)
                    )

    results = Parallel(n_jobs = -1, verbose = 10)(
                delayed(solve_single_realization)(*params) 
                for params in parameters
                )
    all_results_lists = results
    flat_data = [item for sublist in all_results_lists for item in sublist]
    return pd.DataFrame(flat_data)
###################### RUN COMPUTATION #########################################
def compute_tight_binding(L, hoppingArray, onsiteArray, hoppingDisorderArray, onsiteDisorderArray, configurations):
    listDFs = []
    for hoppingDisorder in hoppingDisorderArray:
        for onsiteDisorder in onsiteDisorderArray:
            if hoppingDisorder > 0.0 or onsiteDisorder > 0.0:
                a = time.time()
                VG = tight_binding_disordered(L, hoppingArray, onsiteArray, hoppingDisorder, onsiteDisorder, configurations)
                listDFs.append(VG)
                print(time.time() - a)
            else:
                a = time.time()
                VG = tight_binding_disordered(L, hoppingArray, onsiteArray, hoppingDisorder, onsiteDisorder, 1)
                listDFs.append(VG)
                print(time.time() - a)
    return pd.concat(listDFs, ignore_index = True)
###################### RUN COMPUTATION #########################################
# %% PARALLEL COMPUTATION ######################################################

























        



