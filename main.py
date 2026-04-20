# %% PACKAGES ##################################################################
import os
import sys
project_root = os.path.dirname(__file__)
sys.path.append(os.path.join(project_root, 'modules'))
import numpy as np
import aux_simulations as aux
import time
from pathlib import Path
# %% PACKAGES ##################################################################

# %% RUN SIMULATIONS ###########################################################
def run_computation():
    Ls = np.array([36])
    hoppingArray = np.array([1.00])
    onsiteArray = np.array([1.00])
    hoppingDisorderArray = np.array([0.00, 5.00])
    onsiteDisorderArray = np.array([0.50, 20.0])
    configurations = 100
    for L in Ls:
        print(f"Starting the computation for L = {L}")
        df = aux.compute_tight_binding(L, hoppingArray, onsiteArray, hoppingDisorderArray, onsiteDisorderArray, configurations)
        output_dir = Path("data")
        output_dir.mkdir(parents = True, exist_ok = True)
        out_name = (f"tight_binding_data_L{L}_"
                    f"t{hoppingArray[0]:.2f}_{hoppingArray[-1]:.2f}_"
                    f"E{onsiteArray[0]:.2f}_{onsiteArray[-1]:.2f}_"
                    f"tD{hoppingDisorderArray[0]:.2f}_{hoppingDisorderArray[-1]:.2f}_"
                    f"ED{onsiteDisorderArray[0]:.2f}_{onsiteDisorderArray[-1]:.2f}_"
                    f"S{configurations}.csv")
        full_path = output_dir / out_name
        df.to_csv(full_path, index = False)
        print(f'File saved to {out_name}...')
# %% RUN SIMULATIONS ###########################################################
    
# %% CORE PART #################################################################
def main(mode):
    if mode == 'tight_binding':
        run_computation()
    
    else:
        print('No function found...')
# %% CORE PART #################################################################

if __name__ == "__main__":
    print('---------------------------------------------')
    a = time.time()
    main(mode = 'tight_binding')
    print(time.time() - a)
    print('---------------------------------------------')