# %% PACKAGES ##################################################################
import os
import sys
project_root = os.path.dirname(__file__)
sys.path.append(os.path.join(project_root, 'modules'))
import glob
import pandas as pd
import aux_plotting as auxPL
# %% PACKAGES ##################################################################

# %% LOAD DATA #################################################################
def loadData(dataType):
    if dataType == 'tight_binding':
        files = glob.glob("data/tight_binding_data_L*.csv")
        if not files:
            print("No data files found!")
            return pd.DataFrame()
        
        print(f"Combining {len(files)} files...")
        return pd.concat([pd.read_csv(f) for f in files], ignore_index = True)
# %% LOAD DATA #################################################################

# %% DATA MANIPULATION #########################################################
################################################################################
DF = loadData('tight_binding')
auxPL.plotDOS(DF)
auxPL.plotSpectralStats(DF)
auxPL.plotWavefunctions(DF, 'Spectral_r')
################################################################################
# %% DATA MANIPULATION #########################################################
























