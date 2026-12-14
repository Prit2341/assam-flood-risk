"""F1 1D-2D pilot: compile, patch E7 WorldCover face roughness, run (scratch or full), report.
  python scripts/hecras_sivasagar/95_run_1d2d.py compile      # 1 h run -> compiled g01.hdf, then patch roughness
  python scripts/hecras_sivasagar/95_run_1d2d.py run <hours>  # run from 2026-07-05 for <hours> (432 = full window)
"""
import sys, json, time, importlib.util
from pathlib import Path
import numpy as np, pandas as pd, h5py
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from hecras_io import set_simulation_window
from ras_commander import init_ras_project, RasCmdr
BASE = HERE.parents[1] / 'digital_twin/sivasagar'; DST = BASE / 'hecras_c600_d4_grid_1d2d_f2r2'; OUT = BASE / 'results/onedtwod_f2r2'
NAME = 'Sivasagar_2D'; GEO = 'Geometry/2D Flow Areas/Sivasagar_Domain'
spec = importlib.util.spec_from_file_location('r86', HERE / '86_build_landcover_roughness.py'); r86 = importlib.util.module_from_spec(spec); spec.loader.exec_module(r86)
T0 = pd.Timestamp('2026-07-05 00:00')


def compute(hours):
    set_simulation_window(DST / f'{NAME}.p01', T0, T0 + pd.Timedelta(hours=hours))
    ras = init_ras_project(str(DST), '7.0.1'); t = time.time()
    ok = RasCmdr.compute_plan('01', ras_object=ras, verify=True, dialog_watchdog=True)
    print('compute', hours, 'h ->', ok, round(time.time() - t), 's', flush=True)
    return ok


def messages():
    with h5py.File(DST / f'{NAME}.p01.hdf') as f:
        m = f['Results/Summary/Compute Messages (text)'][()] if 'Results/Summary/Compute Messages (text)' in f else b''
        return (m[0] if hasattr(m, '__len__') and not isinstance(m, bytes) else m).decode(errors='ignore')


if sys.argv[1] in ('compile', 'patch'):
    pf_ = DST / f'{NAME}.p01'; pf_.write_text(pf_.read_text().replace('Run HTab= 0', 'Run HTab= -1'))   # compile must build the tables
    if sys.argv[1] == 'compile': compute(1)
    with h5py.File(DST / f'{NAME}.g01.hdf', 'r+') as hdf:
        g = hdf[GEO]; real, internal, face_n, cell_n = r86.native_roughness(g)
        g['Faces Area Elevation Values'][:, 3] = r86.replaced_face_values(g, internal, face_n)
        c = g["Cells Center Manning's n"][:]; c[real] = cell_n; g["Cells Center Manning's n"][:] = c
        u, n = np.unique(np.round(face_n, 3), return_counts=True)
        info = dict(real_cells=int(real.sum()), internal_faces=int(internal.sum()), face_n=dict(zip(map(float, u), map(int, n))),
                    has_1d='Geometry/Cross Sections' in hdf, lateral='Geometry/Structures' in hdf)
    print(json.dumps(info, indent=1)); (OUT / 'compile.json').write_text(json.dumps(info, indent=1))
    print(messages()[-3000:])
else:
    pf = DST / f'{NAME}.p01'; pt = pf.read_text()
    import os as _os
    pt = pt.replace('UNET D1D2 MaxIter= 0 ', f"UNET D1D2 MaxIter= {_os.environ.get('D1D2', '20')} ")   # F2R2: iterate 1D<->2D lateral exchange
    if _os.environ.get('FIXDT', '1') == '1': pt = pt.replace('Computation Time Step Max Doubling=2', 'Computation Time Step Max Doubling=0')
    pf.write_text(pt.replace('Run HTab= -1', 'Run HTab= 0'))
    print('plan', [l for l in pf.read_text().splitlines() if 'D1D2 MaxIter' in l or 'Max Doubling' in l])   # F2R2: keep the patched compiled face tables (no geometry re-preprocess)
    with h5py.File(DST / f'{NAME}.g01.hdf') as f_:
        print('pre-run g01 face n', np.unique(np.round(f_[GEO]['Faces Area Elevation Values'][:, 3], 3)))
    hours = int(sys.argv[2])
    try: ok = compute(hours)
    finally: pf.write_text(pf.read_text().replace('Run HTab= 0', 'Run HTab= -1'))
    msg = messages(); print(msg[-4000:])
    with h5py.File(DST / f'{NAME}.p01.hdf') as f:
        va = f['Results/Unsteady/Summary/Volume Accounting'].attrs
        print({k: va[k] for k in va.keys() if 'Error' in k or 'Precip' in k})
        g = hdf_n = f[GEO]['Faces Area Elevation Values'][:, 3]
        print('face n unique', np.unique(np.round(g, 3))[:10])
