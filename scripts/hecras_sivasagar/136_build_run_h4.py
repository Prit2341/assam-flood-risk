"""H4 build/run (registered TASK.md 9 Dec 2026): F2R5 compiled geometry (1D Dikhow, Normal 2D lateral overflow, WorldCover n)
+ E7 net rain grid with the Dikhow hill basin removed + the refitted Dikhow hill hydrograph (135_h4_calibrate.py) as the 1D
upstream flow + Neamatighat stage (+offset) downstream, 2026-07-05 .. 07-23 (432 h).
  python scripts/hecras_sivasagar/136_build_run_h4.py build|run
"""
import sys, shutil, json, time
from pathlib import Path
import numpy as np, pandas as pd, xarray as xr, h5py
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); import hecras_io as hio
ROOT = HERE.parents[1]; B = ROOT / 'digital_twin/sivasagar'; OUT = B / 'results/h4'
SRC = B / 'hecras_c600_d4_grid_1d2d_f2r5'; E7 = B / 'hecras_c600_d4_grid_landcoverroughness_faces'; DST = B / 'hecras_c600_d4_grid_1d2d_h4'
NAME = 'Sivasagar_2D'; GEO = 'Geometry/2D Flow Areas/Sivasagar_Domain'; OFFSET = 84.12 - 84.42
T0, T1 = pd.Timestamp('2026-07-05 00:00'), pd.Timestamp('2026-07-23 00:00'); NH = 433
CRLF = bytes([13, 10])
def f8(v): return f'{v:8.2f}'[:8].rjust(8)
def face_n(p):
    with h5py.File(p) as f: return np.unique(np.round(f[GEO]['Faces Area Elevation Values'][:, 3], 3)), int(f['Geometry/Structures/Attributes'][:]['Use 2D for Overflow'][0]), 'Geometry/Structures/Property Tables' in f

if sys.argv[1] == 'build':
    from ras_commander.RasUnsteady import RasUnsteady
    if DST.exists(): shutil.rmtree(DST)
    shutil.copytree(SRC, DST, ignore=shutil.ignore_patterns('*.p01.hdf', '*.tmp.hdf', '*.bco01', '*.ic.o01', '*.log', '*.bak', '*.O01', '*.r01'))
    hio.set_simulation_window(DST / f'{NAME}.p01', T0, T1)
    # rain: E7 net grid minus the traced Dikhow hill basin (pixel coverage fraction)
    br = np.load(B / 'results/h3_hybrid/basin_rain.npz'); fr = np.clip(br['frac_Dikhow'], 0, 1)
    e7 = xr.open_dataset(E7 / 'rain_grid.nc').load(); net = e7['APCP_surface'].values.copy()
    removed_mm_px = float(np.nansum(net * fr)); net = net * (1 - fr)
    e7['APCP_surface'].values[:] = net.astype('float32'); e7.close(); (DST / 'rain_grid.nc').unlink(); e7.to_netcdf(DST / 'rain_grid.nc')
    RasUnsteady._update_precipitation_hdf(DST / f'{NAME}.u01.hdf', DST / 'rain_grid.nc', '.' + chr(92) + 'rain_grid.nc', 'Bilinear', 'APCP_surface')
    # flow file: replace the two 1D boundary blocks (and the initial flow) from F2R5, keep the 2D BC and met blocks
    q = np.load(OUT / 'Q26_Dikhow.npy'); q = np.r_[q[0], q]; assert len(q) == NH, len(q)
    nm = pd.read_csv(ROOT / 'docs/research/2026-11-18/cwc_primary_neamatighat_july2026_stage.csv', parse_dates=['datetime_ist'])
    nm['utc'] = nm.datetime_ist - pd.Timedelta(hours=5, minutes=30)
    s = nm.set_index('utc').value_m.resample('h').mean().interpolate()
    stage = (s.reindex(pd.date_range(T0, T1, freq='h')).interpolate().bfill().ffill() + OFFSET).to_numpy(); assert len(stage) == NH
    u = (DST / f'{NAME}.u01').read_bytes().split(CRLF)
    u = [l.decode() for l in u]
    i0 = next(i for i, l in enumerate(u) if l.startswith('Initial Flow Loc='))
    i1 = next(i for i, l in enumerate(u) if l.startswith('Boundary Location=') and 'Sivasagar_Domain' in l)
    up_line = next(l for l in u[i0:i1] if l.startswith('Boundary Location=Dikhow') and '88999.5' in l)
    dn_line = next(l for l in u[i0:i1] if l.startswith('Boundary Location=Dikhow') and '88999.5' not in l)
    qv = [f8(v) for v in q]; sv = [f8(v) for v in stage]
    tail = ['DSS Path=', 'Use DSS=False', 'Use Fixed Start Time=False', 'Fixed Start Date/Time=,', 'Is Critical Boundary=False', 'Critical Boundary Flow=']
    blk = [u[i0].rsplit(',', 1)[0] + f',{q[0]:.1f}',
           up_line, 'Interval=1HOUR', f'Flow Hydrograph= {NH} '] + [''.join(qv[i:i + 10]) for i in range(0, NH, 10)] + ['Stage Hydrograph TW Check=0'] + tail + \
          [dn_line, 'Interval=1HOUR', f'Stage Hydrograph= {NH} '] + [''.join(sv[i:i + 10]) for i in range(0, NH, 10)] + tail
    (DST / f'{NAME}.u01').write_bytes(CRLF.join(x.encode() for x in u[:i0] + blk + u[i1:]))
    n_, use2d, pt = face_n(DST / f'{NAME}.g01.hdf')
    info = dict(window=[str(T0), str(T1)], dikhow_inflow_Mm3=float(q[1:].sum() * 3600 / 1e6), dikhow_peak=float(q.max()), initial_flow=float(q[0]),
                stage_range=[float(stage.min()), float(stage.max())], rain_removed_mm_px=removed_mm_px,
                rain_total_mm_px_E7=float(np.nansum(xr.open_dataset(E7 / 'rain_grid.nc')['APCP_surface'].values)), rain_total_mm_px_H4=float(np.nansum(net)),
                face_n=list(map(float, n_)), use_2d_overflow=use2d, property_tables=pt)
    print(json.dumps(info, indent=1)); (OUT / 'build.json').write_text(json.dumps(info, indent=1))
else:
    from ras_commander import init_ras_project, RasCmdr
    pf = DST / f'{NAME}.p01'; pf.write_text(pf.read_text().replace('Run HTab= -1', 'Run HTab= 0'))
    print('plan', [l for l in pf.read_text().splitlines() if 'D1D2 MaxIter' in l or 'Max Doubling' in l or 'Simulation Date' in l or 'HTab' in l])
    print('pre-run', face_n(DST / f'{NAME}.g01.hdf'), flush=True)
    try:
        ras = init_ras_project(str(DST), '7.0.1'); t = time.time()
        ok = RasCmdr.compute_plan('01', ras_object=ras, verify=True, dialog_watchdog=True)
        print('compute 432 h ->', ok, round(time.time() - t), 's', flush=True)
    finally: pf.write_text(pf.read_text().replace('Run HTab= 0', 'Run HTab= -1'))
    with h5py.File(DST / f'{NAME}.p01.hdf') as f:
        m = f['Results/Summary/Compute Messages (text)'][()]; m = (m[0] if not isinstance(m, bytes) else m).decode(errors='ignore')
        print(m[-2500:]); print('flow error msgs', sum('Flow error' in x for x in m.splitlines()))
        va = f['Results/Unsteady/Summary/Volume Accounting'].attrs; print({k: va[k] for k in va.keys() if 'Error' in k})
        print('post-run face n', np.unique(np.round(f[GEO]['Faces Area Elevation Values'][:, 3], 3)))
