"""2 h dry-ish compile run so g01.hdf gets hydraulic property tables. python 120_compile.py <district> <Name> <project_dir>"""
import sys, pandas as pd
sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
import hecras_io as rio
from ras_commander import init_ras_project, RasCmdr
d, N, proj = sys.argv[1:4]; h = f'digital_twin/{d}/{proj}'
t0 = pd.Timestamp('2024-07-01'); rio.set_simulation_window(f'{h}/{N}_2D.p01', t0, t0 + pd.Timedelta(hours=2)); rio.rewrite_precipitation(f'{h}/{N}_2D.u01', [1.0, 1.0, 1.0])
r = RasCmdr.compute_plan('01', ras_object=init_ras_project(h, '7.0.1'), verify=True, dialog_watchdog=False); print('compile run', r)
