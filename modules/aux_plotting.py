# %% PACKAGES ##################################################################
import os
import sys
project_root = os.path.dirname(__file__)
sys.path.append(os.path.join(project_root, 'modules'))
import numpy as np
import matplotlib.pyplot as plt
import plot_configs as pl
import aux_physics as aux
from itertools import product
# %% PACKAGES ##################################################################

# %% LATTICE PARAMETERS ########################################################
spacing = 1.0
latlength = 1.0
a0 = np.array([0.0, 1.0])
a1 = latlength*np.array([1.0, 0.0])

def position_vector(n0, n1):
    return n0*a0 + n1*a1

def label_site(L, n0, n1):
    return n0 + n1*L

def generate_lattice(L):
    store_sites_A, label_A = [], []
    for i, j in product(range(L), repeat = 2):
        store_sites_A.append(position_vector(i, j))
        label_A.append(label_site(i, j, L))
    return (np.array(store_sites_A), label_A)
# %% LATTICE PARAMETERS ########################################################

# %% PLOT WAVEFUNCTION #########################################################
def plotWavefunctions(DF, cmap = 'viridis', fixed_params = None):
    if fixed_params is None:
        fixed_params = {}
        
    all_params = ['hopping_strength', 'on_site_strength', 'hopping_disorder', 'on_site_disorder']
    
    latex_map = {
        'hopping_strength': r't',
        'on_site_strength': r'\epsilon',
        'hopping_disorder': r'\Delta t',
        'on_site_disorder': r'\Delta\epsilon'
    }
    
    df_filtered = DF.copy()
    for param, val in fixed_params.items():
        df_filtered = df_filtered[df_filtered[param] == val]
        
    varying_params = [p for p in all_params if p not in fixed_params]
    
    LArray = df_filtered['L'].unique()
    if len(LArray) == 0:
        print("No data found for the given parameters.")
        return
    L = LArray[0]
    
    pl.apply_mpl_defaults()

    if varying_params:
        combinations = df_filtered[varying_params].drop_duplicates().to_dict('records')
    else:
        combinations = [{}]

    for val_dict in combinations:
        current_params = {**fixed_params, **val_dict}
        
        if current_params:
            query_str = " & ".join([f"{k} == {v}" for k, v in current_params.items()])
            spec_df = DF.query(query_str)
        else:
            spec_df = DF 
            
        if spec_df.empty:
            continue
            
        wavefunction = eval(spec_df.reset_index()['eigenfunction1'][0])
        sitesA, labelsA = generate_lattice(L)
        coords = np.vstack([sitesA])
        x, y = coords[:, 0], coords[:, 1]
        
        col1 = np.log(np.abs(wavefunction)**2) / np.log(L**2)
        norm_IPR = np.sum(np.abs(wavefunction)**4)
        
        plt.figure(figsize=(14, 8))        
        sc1 = plt.scatter(x, y, c = col1, s = 40, cmap = cmap, vmin = -1.0, vmax = 0.0)
        plt.colorbar(sc1, fraction = 0.046, label=r"$\log_N(|\psi|^2)$")
        plt.axis('off')
        
        title_left = r"(" + r",~".join([latex_map[k] for k in all_params]) + r",~\mathcal{P}_2)"
        title_right = r"(" + r", ".join([f"{current_params[k]:.3f}" for k in all_params]) + f", {norm_IPR:.4f})"
        plt.title(rf"${title_left} = {title_right}$", pad=12)
        
        pl.set_tick_distribution()
        output_folder = 'plots'
        os.makedirs(output_folder, exist_ok = True)
        
        file_abbr = {
            'hopping_strength': 't',
            'on_site_strength': 'E',
            'hopping_disorder': 'tD',
            'on_site_disorder': 'ED'
        }
        # Use file_abbr[k] instead of k for the prefix
        file_suffix = "_".join([f"{file_abbr[k]}{current_params[k]:.3f}" for k in all_params])
        filename = f'{output_folder}/wavefunction_{file_suffix}.png'
        plt.savefig(filename, dpi = 300, bbox_inches = 'tight')
        plt.show()
# %% PLOT WAVEFUNCTION #########################################################

# %% PLOT DENSITY OF STATES ####################################################
def plotDOS(DF, fixed_params = None, plot_together = None):
    if fixed_params is None:
        fixed_params = {}
    if plot_together is None:
        plot_together = ['hopping_disorder', 'on_site_disorder']
        
    all_params = ['hopping_strength', 'on_site_strength', 'hopping_disorder', 'on_site_disorder']
    
    latex_map = {
        'hopping_strength': r't',
        'on_site_strength': r'\epsilon',
        'hopping_disorder': r'\Delta t',
        'on_site_disorder': r'\Delta\epsilon'
    }
    
    df_filtered = DF.copy()
    for param, val in fixed_params.items():
        df_filtered = df_filtered[df_filtered[param] == val]
        
    plot_separate = [p for p in all_params if p not in fixed_params and p not in plot_together]
    
    def extractSamples(listEigvals):
        storeEigvals = []
        for i in range(len(listEigvals)):
            storeEigvals.append(eval(listEigvals[i]))
        return np.array(storeEigvals).flatten()        
        
    pl.apply_mpl_defaults()

    if plot_separate:
        outer_combinations = df_filtered[plot_separate].drop_duplicates().to_dict('records')
    else:
        outer_combinations = [{}]

    for outer_val in outer_combinations:
        plt.figure(figsize=(14, 12))
        
        df_fig = df_filtered.copy()
        for p, v in outer_val.items():
            df_fig = df_fig[df_fig[p] == v]
            
        if plot_together:
            inner_combinations = df_fig[plot_together].drop_duplicates().to_dict('records')
        else:
            inner_combinations = [{}]
            
        for inner_val in inner_combinations:
            current_params = {**fixed_params, **outer_val, **inner_val}
            
            if current_params:
                query_str = " & ".join([f"{k} == {v}" for k, v in current_params.items()])
                spec_df = DF.query(query_str)
            else:
                spec_df = DF
                
            if spec_df.empty:
                continue
                
            spec = spec_df.reset_index()['eigvals']
            matrix = extractSamples(spec)
            
            label_str = ", ".join([rf"${latex_map.get(k, k)} = {v:.3f}$" for k, v in inner_val.items()])
            plt.hist(matrix, bins = 30, linewidth = 4, histtype = 'step', density = True, label = label_str)
        
        fig_params = {**fixed_params, **outer_val}
        title_str = ", ".join([rf"${latex_map.get(k, k)} = {v:.3f}$" for k, v in fig_params.items()])
        plt.title(f"{title_str}" if title_str else "All Parameters Aggregated", pad = 12)
        
        if plot_together:
            plt.legend()
        
        plt.xlabel(r'$E$')
        plt.ylabel(r'$P(E)$')
        pl.set_tick_distribution()
        output_folder = 'plots'
        os.makedirs(output_folder, exist_ok=True)
        file_abbr = {
            'hopping_strength': 't',
            'on_site_strength': 'E',
            'hopping_disorder': 'tD',
            'on_site_disorder': 'ED'
        }
        file_parts = []
        for k in all_params:
            min_val = df_fig[k].min()
            max_val = df_fig[k].max()
            
            if min_val == max_val:
                file_parts.append(f"{file_abbr[k]}{min_val:.3f}")
            else:
                file_parts.append(f"{file_abbr[k]}{min_val:.3f}to{max_val:.3f}")       
        file_suffix = "_".join(file_parts)
        filename = f'{output_folder}/DOS_{file_suffix}.png' if file_suffix else f'{output_folder}/DOS_all.png'
        plt.savefig(filename, dpi = 300, bbox_inches = 'tight')
        plt.show()
# %% PLOT DENSITY OF STATES ####################################################

# %% PLOT DENSITY OF STATES ####################################################
def plotSpectralStats(DF, fixed_params = None, plot_together = None):
    if fixed_params is None:
        fixed_params = {}
    if plot_together is None:
        plot_together = ['hopping_disorder', 'on_site_disorder']
        
    all_params = ['hopping_strength', 'on_site_strength', 'hopping_disorder', 'on_site_disorder']
    
    latex_map = {
        'hopping_strength': r't',
        'on_site_strength': r'\epsilon',
        'hopping_disorder': r'\Delta t',
        'on_site_disorder': r'\Delta\epsilon'
    }
    
    df_filtered = DF.copy()
    for param, val in fixed_params.items():
        df_filtered = df_filtered[df_filtered[param] == val]
        
    plot_separate = [p for p in all_params if p not in fixed_params and p not in plot_together]
    
    def extractGapRatio(listEigvals):
        storeSpectralStats = []
        for i in range(len(listEigvals)):
            R = aux.compute_r(eval(listEigvals[i]))
            storeSpectralStats.append(R)
        return np.array(storeSpectralStats).flatten()        
        
    pl.apply_mpl_defaults()

    if plot_separate:
        outer_combinations = df_filtered[plot_separate].drop_duplicates().to_dict('records')
    else:
        outer_combinations = [{}]

    for outer_val in outer_combinations:
        plt.figure(figsize=(14, 12))
        
        df_fig = df_filtered.copy()
        for p, v in outer_val.items():
            df_fig = df_fig[df_fig[p] == v]
            
        if plot_together:
            inner_combinations = df_fig[plot_together].drop_duplicates().to_dict('records')
        else:
            inner_combinations = [{}]
            
        for inner_val in inner_combinations:
            current_params = {**fixed_params, **outer_val, **inner_val}
            
            if current_params:
                query_str = " & ".join([f"{k} == {v}" for k, v in current_params.items()])
                spec_df = DF.query(query_str)
            else:
                spec_df = DF
                
            if spec_df.empty:
                continue
                
            spec = spec_df.reset_index()['eigvals']
            matrix = extractGapRatio(spec)
            
            label_str = ", ".join([rf"${latex_map.get(k, k)} = {v:.3f}$" for k, v in inner_val.items()])
            plt.hist(matrix, bins = 30, linewidth = 4, histtype = 'step', density = True, label = label_str)

        X = np.linspace(0.0, 1.0, 1000)
        plt.plot(X, 2/(1 + X)**2, color = 'black', ls = '--', label = r'Poisson')
        plt.plot(X, (27/4)*(X + X**2)/(1 + X + X**2)**(5/2), color = 'black', ls = '--', label = r'Wigner-Dyson')
        
        fig_params = {**fixed_params, **outer_val}
        title_str = ", ".join([rf"${latex_map.get(k, k)} = {v:.3f}$" for k, v in fig_params.items()])
        plt.title(f"{title_str}" if title_str else "All Parameters Aggregated", pad = 12)
        
        if plot_together:
            plt.legend()
        
        plt.xlabel(r'$r$')
        plt.ylabel(r'$P(r)$')
        pl.set_tick_distribution()
        output_folder = 'plots'
        os.makedirs(output_folder, exist_ok=True)
        file_abbr = {
            'hopping_strength': 't',
            'on_site_strength': 'E',
            'hopping_disorder': 'tD',
            'on_site_disorder': 'ED'
        }
        file_parts = []
        for k in all_params:
            min_val = df_fig[k].min()
            max_val = df_fig[k].max()
            
            if min_val == max_val:
                file_parts.append(f"{file_abbr[k]}{min_val:.3f}")
            else:
                file_parts.append(f"{file_abbr[k]}{min_val:.3f}to{max_val:.3f}")       
        file_suffix = "_".join(file_parts)
        filename = f'{output_folder}/gap_ratio_{file_suffix}.png'
        plt.savefig(filename, dpi = 300, bbox_inches = 'tight')
        plt.show()
# %% PLOT DENSITY OF STATES ####################################################