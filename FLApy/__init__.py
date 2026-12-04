name = "FLApy"
import multiprocessing as _multiprocessing
import os
import sys as _sys
import vtk

try:
    import naturalneighbor
except ImportError:
    # Only require this package on Windows
    if os.name == 'nt': 
        raise ImportError(
            "Critical dependency 'naturalneighbor' is missing.\n"
            "Please run the initialization script once before using FLApy:\n"
            "   python -m FLApy.FLApy_ini"
        )

os.environ['USE_PYGEOS'] = '0'

from FLApy import DataManagement, LAcalculator, LAHanalysis, Visualization
vtk.vtkObject.GlobalWarningDisplayOff()

import pyvista

# pyvista>=0.46 does not expose UniformGrid on the top-level; alias for compatibility
if not hasattr(pyvista, 'UniformGrid') and hasattr(pyvista, 'ImageData'):
    pyvista.UniformGrid = pyvista.ImageData

FLApy_theme = pyvista.themes.DocumentTheme()
FLApy_theme.background = 'white'
FLApy_theme.title = 'FLApy'
FLApy_theme.font.family = 'Times'
FLApy_theme.font.color = 'black'
FLApy_theme.axes.x_color = 'black'
FLApy_theme.axes.y_color = 'black'
FLApy_theme.axes.z_color = 'black'
FLApy_theme.outline_color = 'black'


pyvista.global_theme.load_theme(FLApy_theme)

if _multiprocessing.current_process().name == 'MainProcess':
    print(
        "[FLApy] FLApy Desktop (GUI) v0.1.3 is now available. "
        "We recommend the GUI for interactive forest light analysis.\n"
        "[FLApy] Download: "
        "https://github.com/niB-gnaW/FLApy_GUI_official/releases/tag/v0.1.3",
        file=_sys.stderr,
    )
