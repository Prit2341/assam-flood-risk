"""H3 build/run (registered TASK.md 20 Nov): E7 with hill rain-on-grid removed inside the two traced inflow basins (pixel coverage share) and the
fitted lumped-model hydrographs (103_h3_calibrate.py) entering through the internal BC lines Dikhow_In / Desang_In.
  python scripts/hecras_sivasagar/104_build_run_h3.py build|run"""
import sys, shutil, json, time
from pathlib import Path
import numpy as np, xarray as xr, h5py
ROOT = Path(__file__).resolve().parents[2]; B = ROOT / 'digital_twin/sivasagar'; OUT = B / 'results/h3_hybrid'
E7 = B / 'hecras_c600_d4_grid_landcoverroughness_faces'; RAMP = B / 'hecras_c600_d4_grid_h3_ramp'; DST = B / 'hecras_c600_d4_grid_h3'; NAME = 'Sivasagar_2D'; AREA = 'Sivasagar_Domain'
sys.path.insert(0, str(Path(__file__).parent)); import hecras_io as hio
def f8(v): return f'{v:8.1f}'[:8].rjust(8)
if sys.argv[1] == 'build':
    from ras_commander.RasUnsteady import RasUnsteady
    if DST.exists(): shutil.rmtree(DST)
    shutil.copytree(RAMP, DST, ignore=shutil.ignore_patterns('*.p01.hdf', '*.tmp.hdf', '*.b01', '*.bco01', '*.ic.o01', '*.x01', '*.log', '*.bak'))
    for fn in (f'{NAME}.p01', f'{NAME}.u01.hdf', 'rain_grid.nc'): shutil.copy(E7 / fn, DST / fn)
    br = np.load(OUT / 'basin_rain.npz'); e7 = xr.open_dataset(E7 / 'rain_grid.nc').load(); net = e7['APCP_surface'].values.copy()
    removed = {}
    for k in ('Dikhow', 'Desang'):
        fr = np.clip(br[f'frac_{k}'], 0, 1); removed[k] = float((net * fr).sum() / 1)  # mm summed over pixels, bookkeeping only
        net = net * (1 - fr)
    e7['APCP_surface'].values[:] = net.astype('float32'); e7.close(); (DST / 'rain_grid.nc').unlink(); e7.to_netcdf(DST / 'rain_grid.nc')
    RasUnsteady._update_precipitation_hdf(DST / f'{NAME}.u01.hdf', DST / 'rain_grid.nc', '.' + chr(92) + 'rain_grid.nc', 'Bilinear', 'APCP_surface')
    u = (E7 / f'{NAME}.u01').read_bytes().decode().split('\r\n'); j = next(i for i, l in enumerate(u) if l.startswith('Boundary Location='))
    blk = []
    for k in ('Dikhow', 'Desang'):
        q = np.load(OUT / f'Q26_{k}.npy'); q = [f8(v) for v in np.r_[q[0], q]]; assert len(q) == 433
        blk += [hio._pad_fields(u[j], AREA, f'{k}_In'), 'Interval=1HOUR', f'Flow Hydrograph= {len(q)} '] + [''.join(q[i:i + 10]) for i in range(0, len(q), 10)] + \
               ['Stage Hydrograph TW Check=0', 'DSS Path=', 'Use DSS=False', 'Use Fixed Start Time=False', 'Fixed Start Date/Time=,', 'Is Critical Boundary=False', 'Critical Boundary Flow=']
    (DST / f'{NAME}.u01').write_bytes('\r\n'.join(u[:j] + blk + u[j:]).encode())
    info = dict(inflow_volume_Mm3={k: float(np.load(OUT / f'Q26_{k}.npy').sum() * 3600 / 1e6) for k in ('Dikhow', 'Desang')},
                rain_total_mm_E7=float(xr.open_dataset(E7 / 'rain_grid.nc')['APCP_surface'].values.sum()), rain_total_mm_H3=float(net.sum()))
    print(json.dumps(info, indent=1)); (OUT / 'build.json').write_text(json.dumps(info, indent=1))
else:
    from ras_commander import init_ras_project, RasCmdr
    ras = init_ras_project(str(DST), '7.0.1'); t = time.time()
    ok = RasCmdr.compute_plan('01', ras_object=ras, verify=True, dialog_watchdog=True)
    with h5py.File(DST / f'{NAME}.p01.hdf') as f:
        va = f['Results/Unsteady/Summary/Volume Accounting'].attrs
        print('ok', ok, round(time.time() - t), 's mass%', va['Error Percent'], 'flux in (1000 m3)', va['Total Boundary Flux of Water In'], 'precip excess mm', va['Precipitation Excess (mm)'])
