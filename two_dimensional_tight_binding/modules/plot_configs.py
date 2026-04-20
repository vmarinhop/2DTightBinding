# utils/plot_config.py
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib as mpl

def apply_mpl_defaults(font_size: int = 30):
    mpl.rcParams.update({
        "text.usetex": True,
        "text.latex.preamble": r"\usepackage{braket}",
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman"],
        "font.size": font_size,
        "lines.linewidth": 4,
        "lines.markersize": 15,
        "axes.titlesize": font_size,
        "axes.labelsize": font_size,
        "axes.linewidth": 2,
        "xtick.labelsize": font_size,
        "xtick.direction": 'in',
        "xtick.top": True,
        "xtick.bottom": True,
        "xtick.major.size": 9,
        "xtick.major.width": 1.8,
        "xtick.major.pad": 14.5,
        "xtick.minor.size": 6,
        "xtick.minor.width": 1.8,
        "xtick.minor.visible": True,
        "xtick.minor.ndivs": 5,
        "ytick.labelsize": font_size,
        "ytick.direction": 'in',
        "ytick.left": True,
        "ytick.right": True,
        "ytick.major.size": 9,
        "ytick.major.width": 1.8,
        "ytick.major.pad": 10.5,
        "ytick.minor.size": 6,
        "ytick.minor.width": 1.8,
        "ytick.minor.visible": True,
        "ytick.minor.ndivs": 5,
        
        "axes.formatter.useoffset": False,
        "axes.formatter.use_mathtext": True,
        
        "axes.spines.left": True,
        "axes.spines.bottom": True,
        "axes.spines.top": True,
        "axes.spines.right": True,
        
        "legend.fontsize": 24,
        "legend.frameon": False,
        "figure.titlesize": font_size,
        "figure.figsize": (10, 8),
    })

    # custom_colors = [
    #     'black', 'red', 'green',
    # ]
    
    custom_colors = [
        'black', 'red', 'green', 'blue',
        'magenta','cyan', 'brown', 'teal',
        'pink', 'tab:red',
    ]
    
    # custom_colors = [
    #     'black', 'black', 'red', 'red',
    #     'green', 'green', 'blue', 'blue',
    #     'magenta', 'magenta', 'brown', 'brown',
    #     'cyan', 'cyan', 'teal', 'teal',
    #     'pink', 'pink'
    # ]
    
    # custom_colors = [
    #     'black', 'black', 'black', 'black', 
    #     'red', 'red', 'red', 'red', 
    #     'green', 'green', 'green', 'green',
    #     'blue', 'blue', 'blue', 'blue',
    #     'magenta','brown', 'cyan', 'teal'
    # ]
    
    plt.rcParams['axes.prop_cycle'] = plt.cycler(color=custom_colors)


def set_tick_distribution(
    ax=None,
    x_major=None,
    x_minor=None,
    y_major=None,
    y_minor=None,
    auto_ticks=True,
    x_bins=5,
    y_bins=5
):

    if ax is None:
        ax = plt.gca()

    if auto_ticks:
        # Adaptive tick spacing based on data range
        ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=x_bins))
        ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=y_bins))
    else:
        # Fixed tick spacing
        if x_major is not None:
            ax.xaxis.set_major_locator(ticker.MultipleLocator(x_major))
        if x_minor is not None:
            ax.xaxis.set_minor_locator(ticker.MultipleLocator(x_minor))
        if y_major is not None:
            ax.yaxis.set_major_locator(ticker.MultipleLocator(y_major))
        if y_minor is not None:
            ax.yaxis.set_minor_locator(ticker.MultipleLocator(y_minor))

    ax.margins(x = 0.02, y = 0.05)
