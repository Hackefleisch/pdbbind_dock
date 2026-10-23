# thesis_colors.py — dissertation palette for matplotlib
import matplotlib as mpl
from cycler import cycler
from matplotlib.colors import LinearSegmentedColormap

# Core colours: use in this order for categories (max. 4)
BLUE, BURGUNDY, OCHRE, PURPLE = "#2058BC", "#8F1C3D", "#C58501", "#A056FC"
# Light versions: paired condition, bands, fills (not as extra categories)
BLUE_L, BURGUNDY_L, OCHRE_L, PURPLE_L = "#A5CFFE", "#E99BA6", "#F0C98B", "#C89FE7"
# Pale tints: backgrounds, highlight boxes, shaded regions
BLUE_P, BURGUNDY_P, OCHRE_P, PURPLE_P = "#EBF5FF", "#FEEFF1", "#FFF4E1", "#F7F0FD"
# Neutrals
INK, INK2, GRAY, RULE, GRID = "#191E27", "#535861", "#898C92", "#CFD1D5", "#E6E8EB"

SEQ = ["#EBF5FF", "#B5D8FF", "#8CB9F2", "#689AE1", "#4378CE", "#2058BC", "#1A3F8D", "#132862"]
DIV = ["#1A3272", "#1D54B5", "#4880CF", "#7EABE3", "#BAD4F2", "#F3F3F3",
       "#F0C4C9", "#DC8E9A", "#C2596E", "#9F2346", "#65132A"]

for name, stops in {"thesis_seq": SEQ, "thesis_div": DIV}.items():
    if name not in mpl.colormaps:
        cmap = LinearSegmentedColormap.from_list(name, stops)
        mpl.colormaps.register(cmap)
        mpl.colormaps.register(cmap.reversed())

mpl.rcParams.update({
    "axes.prop_cycle": cycler(color=[BLUE, BURGUNDY, OCHRE, PURPLE]),
    "text.color": INK, "axes.labelcolor": INK, "axes.titlecolor": INK,
    "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.labelcolor": INK, "ytick.labelcolor": INK,
    "grid.color": GRID, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False,
    "image.cmap": "thesis_seq",
})
