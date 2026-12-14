"""H3 hybrid teacher, step 1 (registered TASK.md 20 Nov 2026): trace the two inflow lines + upstream basins from the D8 grid,
then build/run the zero-rain 2D RAMP test (BC feasibility + model-consistent stage-vs-inflow rating).
  python scripts/hecras_sivasagar/101_h3_lines_ramp.py lines|build|run
"""
import sys, json, shutil, time
from pathlib import Path
import numpy as np, rasterio, pandas as pd
from pyproj import Transformer
from collections import deque

ROOT = Path(__file__).resolve().parents[2]; B = ROOT / 'digital_twin/sivasagar'; D = B / 'data'; OUT = B / 'results/h3_hybrid'; OUT.mkdir(exist_ok=True, parents=True)
SRC = B / 'hecras_c600_d4_grid_landcoverroughness_faces'; DST = B / 'hecras_c600_d4_grid_h3_ramp'
NAME, AREA = 'Sivasagar_2D', 'Sivasagar_Domain'
DX = {1: (-1, 1), 2: (0, 1), 4: (1, 1), 8: (1, 0), 16: (1, -1), 32: (0, -1), 64: (-1, -1), 128: (-1, 0)}  # (drow, dcol) downstream step, verified empirically against accumulation (this file's codes are rotated vs ESRI)
# name, snap point (UTM46N), distance upstream (m), half-length of the BC line (m)
TARGETS = dict(Dikhow=dict(xy=(678697, 2971981), up=3000, half=700), Desang=dict(xy=(689664, 2993044), up=2500, half=700))


def load():
    acc = rasterio.open(D / 'd8_accum_full.tif'); ptr = rasterio.open(D / 'd8_pointer_full.tif')
    print('accum', acc.shape, acc.transform.to_gdal(), 'ptr', ptr.shape, ptr.transform.to_gdal())
    return acc, ptr.read(1), acc.read(1)


def upstream_neighbours(ptr, r, c):
    out = []
    for code, (dr, dc) in DX.items():
        rr, cc = r - dr, c - dc  # neighbour that points to (r, c): it moves by (dr, dc) to reach us
        if 0 <= rr < ptr.shape[0] and 0 <= cc < ptr.shape[1] and ptr[rr, cc] == code: out.append((rr, cc))
    return out


def walk(acc_t, ptr, a, start, dist):
    """follow the main stem upstream (largest-accumulation inflowing neighbour) for `dist` metres."""
    r, c = acc_t.index(*start); w = a[r - 8:r + 9, c - 8:c + 9]; i, j = np.unravel_index(np.argmax(w), w.shape); r, c = r - 8 + i, c - 8 + j
    path = [(r, c)]; L = 0.0
    while L < dist:
        ups = upstream_neighbours(ptr, *path[-1])
        if not ups: break
        nxt = max(ups, key=lambda q: a[q]); L += 30 * (1.414 if nxt[0] != path[-1][0] and nxt[1] != path[-1][1] else 1); path.append(nxt)
    return path


def basin_mask(ptr, outlet):
    m = np.zeros(ptr.shape, bool); q = deque([outlet]); m[outlet] = True
    while q:
        for n in upstream_neighbours(ptr, *q.popleft()):
            if not m[n]: m[n] = True; q.append(n)
    return m


def lines():
    acc_t, ptr, a = load(); res = {}
    for k, t in TARGETS.items():
        p = walk(acc_t, ptr, a, t['xy'], t['up']); r, c = p[-1]; xy = np.array([acc_t.xy(rr, cc) for rr, cc in p])
        d = xy[min(len(xy) - 1, 30)] - xy[max(len(xy) - 31, 0)]; d /= np.hypot(*d)          # local flow direction ~ (downstream - upstream)
        d = -d if np.dot(d, xy[0] - xy[-1]) < 0 else d
        nrm = np.array([-d[1], d[0]]); ctr = xy[-1]; half = t['half']
        line = [tuple(ctr - nrm * half), tuple(ctr + nrm * half)]
        m = basin_mask(ptr, (r, c)); area = m.sum() * 900 / 1e6
        np.save(OUT / f'basin_{k}.npy', np.argwhere(m).astype('int32')); res[k] = dict(centre=ctr.tolist(), bc_line=line, acc_km2=float(a[r, c] * 900 / 1e6), basin_km2=area, snap_xy=xy[0].tolist())
        print(k, res[k])
    (OUT / 'lines.json').write_text(json.dumps(res, indent=1))


def ramp(n=241, peak=10000.0):   # v2 (20 Nov): 10 000 m3/s peak over 240 h so the rating spans the observed stage range and hysteresis is smaller
    h = np.arange(n); return np.where(h <= 120, peak * h / 120, peak * (240 - h) / 120).clip(0)


def f8(v): return f'{v:8.1f}'[:8].rjust(8)


def build():
    from ras_commander import init_ras_project, GeomBcLines, GeomPreprocessor
    from ras_commander.RasUnsteady import RasUnsteady
    sys.path.insert(0, str(Path(__file__).parent)); import hecras_io as hio
    if DST.exists(): shutil.rmtree(DST)
    shutil.copytree(SRC, DST, ignore=shutil.ignore_patterns('*.p01.hdf', '*.tmp.hdf', '*.b01', '*.bco01', '*.ic.o01', '*.x01', '*.log', '*.bak'))
    L = json.loads((OUT / 'lines.json').read_text())
    project = init_ras_project(str(DST), '7.0.1')
    GeomBcLines.add_bc_lines(DST / f'{NAME}.g01', [dict(name=f'{k}_In', storage_area=AREA, coordinates=[tuple(p) for p in v['bc_line']]) for k, v in L.items()], replace_existing=False)
    pre = GeomPreprocessor.run_geometry_preprocessor('01', ras_object=project, clear_geompre=True, force=True, geometry_only=True)
    if not pre.success: raise RuntimeError(f'preprocess failed: {pre.error or pre.first_error_line}')
    # zero rain so only the BC lines feed the model
    import xarray as xr
    e7 = xr.open_dataset(SRC / 'rain_grid.nc').load(); e7['APCP_surface'].values[:] = 0; e7.close(); (DST / 'rain_grid.nc').unlink(); e7.to_netcdf(DST / 'rain_grid.nc')
    RasUnsteady._update_precipitation_hdf(DST / f'{NAME}.u01.hdf', DST / 'rain_grid.nc', '.' + chr(92) + 'rain_grid.nc', 'Bilinear', 'APCP_surface')
    # u01: one flow hydrograph block per BC line, inserted before the outlet block
    up = DST / f'{NAME}.u01'; u = up.read_bytes().decode().split('\r\n'); j = next(i for i, l in enumerate(u) if l.startswith('Boundary Location='))
    q = [f8(v) for v in ramp()]; blk = []
    for k in L:
        blk += [hio._pad_fields(u[j], AREA, f'{k}_In'), 'Interval=1HOUR', f'Flow Hydrograph= {len(q)} '] + [''.join(q[i:i + 10]) for i in range(0, len(q), 10)] + \
               ['Stage Hydrograph TW Check=0', 'DSS Path=', 'Use DSS=False', 'Use Fixed Start Time=False', 'Fixed Start Date/Time=,', 'Is Critical Boundary=False', 'Critical Boundary Flow=']
    up.write_bytes('\r\n'.join(u[:j] + blk + u[j:]).encode())
    hio.set_simulation_window(DST / f'{NAME}.p01', pd.Timestamp('2026-07-05'), pd.Timestamp('2026-07-15'))
    print('built', DST, 'blocks', len(L))


def run():
    import h5py
    from ras_commander import init_ras_project, RasCmdr
    ras = init_ras_project(str(DST), '7.0.1'); t = time.time()
    ok = RasCmdr.compute_plan('01', ras_object=ras, verify=True, dialog_watchdog=True)
    with h5py.File(DST / f'{NAME}.p01.hdf') as f:
        va = f['Results/Unsteady/Summary/Volume Accounting'].attrs; print('ok', ok, round(time.time() - t), 's'); print({k: va[k] for k in va.keys()})


if __name__ == '__main__':
    {'lines': lines, 'build': build, 'run': run}[sys.argv[1]]()
