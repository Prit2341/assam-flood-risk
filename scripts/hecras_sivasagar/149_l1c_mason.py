"""L1-C: Mason et al. 2016 (RSE 173:15-28) DEM correction from the August 2026 GFM flood edges (registered TASK.md 13 Dec 2026).
  python 149_l1c_mason.py correct    # -> data/dem_mosaic_l1c.tif + results/l1c/correct.json
  python 149_l1c_mason.py survival   # after `144 terrain l1c data/dem_mosaic_l1c.tif`: what survives E7's fill + burn
  python 149_l1c_mason.py storage    # after `144 build/compile l1c`: cell volume-elevation tables vs E7 (null rule)
  python 149_l1c_mason.py verdict    # after `144 run/score l1c`: registered gates
Rules and project choices (PC) are listed in TASK.md; numbers below must match that registration.
"""
import sys, json
from pathlib import Path
import numpy as np, rasterio
from rasterio.warp import reproject, Resampling
from scipy import ndimage as ndi
from scipy.stats import t as tdist

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; BASE = ROOT / 'digital_twin/sivasagar'; DATA = BASE / 'data'
OUT = BASE / 'results/l1c'; OUT.mkdir(parents=True, exist_ok=True)
G = DATA / 'gfm_l1c'; SEQ = ['20260810T2337', '20260815T1139', '20260820T1148', '20260822T2337']
SLOPE_MAX, LIK_MIN, SIGMA_PX, WIN, MIN_N, DMAX, ALPHA, CUT = 0.6, 75, 2.54, 5, 4, 250.0, 0.05, 2.5
LC_OK = (30, 40)
E7 = BASE / 'results/c600_d4_gridlandcoverroughness_faces_r30_0705_432h.p01.hdf'
GEO = 'Geometry/2D Flow Areas/Sivasagar_Domain'
mode = sys.argv[1]
EIGHT = np.ones((3, 3), bool)

def to_grid(path, prof, resamp=Resampling.nearest, fill=255, dtype='uint8'):
    out = np.full((prof['height'], prof['width']), fill, dtype)
    with rasterio.open(path) as s:
        reproject(rasterio.band(s, 1), out, dst_transform=prof['transform'], dst_crs=prof['crs'], dst_nodata=fill, resampling=resamp)
    return out

def nearest(mask, px=30.0):
    """distance (m) and (row, col) index of the nearest True pixel of mask, for every pixel."""
    d, (ri, ci) = ndi.distance_transform_edt(~mask, sampling=px, return_indices=True)
    return d, ri, ci

if mode == 'correct':
    with rasterio.open(DATA / 'dem_mosaic.tif') as m: prof = m.profile.copy(); z0 = m.read(1).astype('float64')
    dem_ok = z0 > -1000
    lc = to_grid(DATA / 'worldcover_100m.tif', prof, fill=0)
    gy, gx = np.gradient(np.where(dem_ok, z0, np.nan), 30.0); slope = np.hypot(gx, gy)
    crop = np.isin(lc, LC_OK) & dem_ok
    sc = {}
    for k in SEQ:
        fl, lik, ex, rw = [to_grid(G / f'{k}_{n}.tif', prof) for n in ('flood', 'lik', 'excl', 'refw')]
        nod = (fl == 255) | ((ex != 0) & (ex != 255)) | np.isin(rw, (1, 2)) | ~dem_ok
        flood = (fl == 1) & ~nod; dry = (fl == 0) & ~nod
        fc = ndi.binary_closing(flood, EIGHT) & ~nod
        near_nod = ndi.binary_dilation(nod, EIGHT)
        e0 = flood & ndi.binary_dilation(dry, EIGHT) & ~near_nod
        e1 = fc & ndi.binary_dilation(~fc & ~nod, EIGHT) & ~near_nod
        wl = e0 & e1
        cand = wl & (slope < SLOPE_MAX) & crop & (lik >= LIK_MIN) & (lik != 255)
        body, nb = ndi.label(flood, EIGHT)
        # 2.5 sigma cut per connected flood body
        r, c = np.nonzero(cand); b = body[r, c]; h = z0[r, c]
        keep = np.ones(len(r), bool)
        for bi in np.unique(b):
            s_ = b == bi
            if s_.sum() >= 3:
                mu, sd = h[s_].mean(), h[s_].std(ddof=1)
                if sd > 0: keep[s_] &= abs(h[s_] - mu) <= CUT * sd
        r, c, b, h = r[keep], c[keep], b[keep], h[keep]
        cmask = np.zeros(z0.shape, bool); cmask[r, c] = True
        # window mean along the waterline (same body only)
        hw = np.full(z0.shape, np.nan); sw = np.full(z0.shape, np.nan); nw = np.zeros(z0.shape, int); half = WIN // 2
        for rr, cc, bb in zip(r, c, b):
            r0, r1, c0, c1 = max(rr - half, 0), rr + half + 1, max(cc - half, 0), cc + half + 1
            sel = cmask[r0:r1, c0:c1] & (body[r0:r1, c0:c1] == bb)
            v = z0[r0:r1, c0:c1][sel]
            if len(v) >= MIN_N:
                sd = v.std(ddof=1)
                if sd < SIGMA_PX: hw[rr, cc], sw[rr, cc], nw[rr, cc] = v.mean(), sd, len(v)
        corr = np.isfinite(hw)
        sc[k] = dict(flood=flood, dry=dry, valid=~nod, body=body, cand=corr, hw=hw, sw=sw, nw=nw,
                     stats=dict(flood_km2=round(flood.sum() * 9e-4, 1), waterline_px=int(wl.sum()), candidates_after_filters=int(len(r)),
                                corrected_candidates=int(corr.sum()), bodies=int(nb)))
        print(k, sc[k]['stats'], flush=True)
    z = z0.copy(); log = {}
    def apply(mask, newz, name):
        d = np.where(mask, newz - z, 0.0); z[mask] = newz[mask]
        log[name] = dict(px=int(mask.sum()), lowered_px=int((d < -1e-6).sum()), raised_px=int((d > 1e-6).sum()),
                         lowered_Mm3=round(float(-d[d < 0].sum()) * 900 / 1e6, 3), raised_Mm3=round(float(d[d > 0].sum()) * 900 / 1e6, 3))
    # pairs in time order (rules a, b)
    for a_, b_ in zip(SEQ[:-1], SEQ[1:]):
        A, B = sc[a_], sc[b_]; common = A['valid'] & B['valid']
        hi, lo = (A, B) if (A['flood'] & common).sum() >= (B['flood'] & common).sum() else (B, A)
        dh, rh, ch = nearest(hi['cand']); dl, rl, cl = nearest(lo['cand'])
        # drop lower candidates higher than the nearest higher candidate within 250 m
        lr, lc_ = np.nonzero(lo['cand'])
        bad = (dh[lr, lc_] <= DMAX) & (lo['hw'][lr, lc_] > hi['hw'][rh[lr, lc_], ch[lr, lc_]])
        locand = lo['cand'].copy(); locand[lr[bad], lc_[bad]] = False
        dl, rl, cl = nearest(locand)
        between = hi['flood'] & lo['dry'] & common & crop
        # a: lower to the higher waterline (same flood body of the higher scene)
        hz = hi['hw'][rh, ch]; same = hi['body'][rh, ch] == hi['body']
        ma = between & (dh <= DMAX) & same & (z > hz)
        apply(ma, hz, f'a_{a_[:8]}_{b_[:8]}')
        # b: raise to the lower waterline unless the 8 neighbours are significantly lower (Welch, one-sided)
        lz, ls, ln = lo['hw'][rl, cl], lo['sw'][rl, cl], lo['nw'][rl, cl]
        mb = between & (dl <= DMAX) & (z < lz)
        rr, cc = np.nonzero(mb); ok = np.zeros(len(rr), bool)
        zp = np.pad(z, 1, constant_values=np.nan)
        for i, (r_, c_) in enumerate(zip(rr, cc)):
            nb8 = np.delete(zp[r_:r_ + 3, c_:c_ + 3].ravel(), 4); nb8 = nb8[np.isfinite(nb8) & (nb8 > -1000)]
            if len(nb8) < 3: continue
            m1, v1, n1 = nb8.mean(), nb8.var(ddof=1), len(nb8); m2, v2, n2 = lz[r_, c_], ls[r_, c_] ** 2, ln[r_, c_]
            se = np.sqrt(v1 / n1 + v2 / n2)
            if se == 0: ok[i] = m1 >= m2; continue
            tt = (m1 - m2) / se
            df = (v1 / n1 + v2 / n2) ** 2 / ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1)) if v1 > 0 and v2 > 0 else min(n1, n2) - 1
            ok[i] = tdist.cdf(tt, df) >= ALPHA          # not significantly lower -> raise
        mb2 = np.zeros(z.shape, bool); mb2[rr[ok], cc[ok]] = True
        apply(mb2, lz, f'b_{a_[:8]}_{b_[:8]}')
        log[f'b_{a_[:8]}_{b_[:8]}']['blocked_by_welch_px'] = int((~ok).sum())
    # c: inside each scene's flood extent, not higher than that scene's nearest waterline (same body)
    for k in SEQ:
        S = sc[k]; d_, r_, c_ = nearest(S['cand']); hz = S['hw'][r_, c_]
        mc = S['flood'] & crop & (d_ <= DMAX) & (S['body'][r_, c_] == S['body']) & (z > hz)
        apply(mc, hz, f'c_{k[:8]}')
    union = np.zeros(z.shape, bool)
    for k in SEQ: union |= sc[k]['flood']
    dz = np.where(dem_ok, z - z0, 0)
    assert not (np.abs(dz) > 1e-9)[~union].any(), 'rule d violated'
    rep = dict(scenes={k: sc[k]['stats'] for k in SEQ}, rules=log,
               total=dict(lowered_px=int((dz < -1e-6).sum()), raised_px=int((dz > 1e-6).sum()),
                          lowered_km2=round(float((dz < -1e-6).sum()) * 9e-4, 2), raised_km2=round(float((dz > 1e-6).sum()) * 9e-4, 2),
                          lowered_Mm3=round(float(-dz[dz < 0].sum()) * 900 / 1e6, 3), raised_Mm3=round(float(dz[dz > 0].sum()) * 900 / 1e6, 3),
                          max_lower_m=round(float(-dz.min()), 2), max_raise_m=round(float(dz.max()), 2), union_km2=round(float(union.sum()) * 9e-4, 1)))
    prof.update(dtype='float32')
    with rasterio.open(DATA / 'dem_mosaic_l1c.tif', 'w', **prof) as o: o.write(np.where(dem_ok, z, z0).astype('float32'), 1)
    (OUT / 'correct.json').write_text(json.dumps(rep, indent=2)); print(json.dumps(rep['total'], indent=2))

elif mode == 'survival':
    with rasterio.open(DATA / 'dem_filled.tif') as f: ftr, shp = f.transform, f.shape
    with rasterio.open(DATA / 'dem_mosaic.tif') as m:
        c0, r0 = [int(round(v)) for v in ~m.transform * (ftr.c, ftr.f)]
        z0 = m.read(1)[r0:r0 + shp[0], c0:c0 + shp[1]].astype('float64')
    z1 = rasterio.open(DATA / 'dem_mosaic_l1c.tif').read(1)[r0:r0 + shp[0], c0:c0 + shp[1]].astype('float64')
    ref = rasterio.open(DATA / 'dem_burn_4m.tif').read(1).astype('float64'); new = rasterio.open(DATA / 'dem_burn_4m_l1c.tif').read(1).astype('float64')
    ok = (ref > -1000) & (new > -1000) & (z0 > -1000)
    app = np.where(ok, z1 - z0, 0); sur = np.where(ok, new - ref, 0)
    f = lambda d: dict(lowered_km2=round(float((d < -0.01).sum()) * 9e-4, 2), raised_km2=round(float((d > 0.01).sum()) * 9e-4, 2),
                       lowered_Mm3=round(float(-d[d < -0.01].sum()) * 900 / 1e6, 3), raised_Mm3=round(float(d[d > 0.01].sum()) * 900 / 1e6, 3))
    rep = dict(applied=f(app), survived=f(sur),
               applied_lowering_that_survived_fraction=round(float(((app < -0.01) & (sur < -0.01)).sum() / max((app < -0.01).sum(), 1)), 3),
               applied_raising_that_survived_fraction=round(float(((app > 0.01) & (sur > 0.01)).sum() / max((app > 0.01).sum(), 1)), 3),
               changed_outside_applied_km2=round(float(((abs(sur) > 0.01) & (abs(app) <= 0.01)).sum()) * 9e-4, 2))
    (OUT / 'survival.json').write_text(json.dumps(rep, indent=2)); print(json.dumps(rep, indent=2))

elif mode == 'storage':
    import h5py, importlib.util, pandas as pd
    from rasterio.features import rasterize
    from pyproj import Transformer
    from shapely.geometry import Polygon
    sp = importlib.util.spec_from_file_location('score', HERE / '05_score.py'); score = importlib.util.module_from_spec(sp); sp.loader.exec_module(score)
    TS = 'Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series/2D Flow Areas/Sivasagar_Domain/Water Surface'
    def vol_at(g, wse):
        info, vals = g['Cells Volume Elevation Info'][:], g['Cells Volume Elevation Values'][:]
        v = np.full(len(info), np.nan)
        for c, (s, n) in enumerate(info):
            if n < 2: continue
            e, vv = vals[s:s + n, 0], vals[s:s + n, 1]
            v[c] = np.interp(wse[c], e, vv, left=0.0, right=vv[-1] + (wse[c] - e[-1]) * (vv[-1] - vv[-2]) / max(e[-1] - e[-2], 1e-9))
        return v
    with h5py.File(BASE / 'hecras_c600_d4_e7_terrain_l1c/Sivasagar_2D.g01.hdf') as f, h5py.File(E7) as e:
        res = {}
        for scene in ['2026-07-17', '2026-07-22']:
            i = int(np.argmin(abs(score.hdf_times(e) - pd.Timestamp(score.SCENES[scene][1])))); wse = e[TS][i]
            v7, v1 = vol_at(e[GEO], wse), vol_at(f[GEO], wse)
            res[scene] = dict(v7=v7, v1=v1)
        # cells holding E7 17 Jul false alarms / 22 Jul hits (frozen scorer masks)
        g = e[GEO]; ids = g['Cells FacePoint Indexes'][:]; real = np.flatnonzero((ids >= 0).sum(axis=1) >= 3); xy0 = g['FacePoints Coordinate'][:]
        sets = {}
        for scene, kind in [('2026-07-17', 'fa'), ('2026-07-22', 'hit')]:
            t_, when = score.SCENES[scene]; tif = next(score.GFM.glob(f'*{t_}*_flood.tif'))
            with rasterio.open(tif) as s_: obs, shape, tr, crs = s_.read(1), s_.shape, s_.transform, s_.crs
            with rasterio.open(next(score.GFM.glob('*pre_2026-07-05*_flood.tif'))) as s_: pre = s_.read(1)
            z = score.raw_z(tif, 0).reshape(shape)
            x, y = Transformer.from_crs(32646, crs, always_xy=True).transform(xy0[:, 0], xy0[:, 1]); xy = np.c_[x, y]
            own = rasterize([(Polygon(xy[ids[c][ids[c] >= 0]]), int(c)) for c in real], out_shape=shape, transform=tr, fill=-1, dtype='int32')
            i = int(np.argmin(abs(score.hdf_times(e) - pd.Timestamp(when))))
            wet = e[TS][i][np.maximum(own, 0)] - z > .1; valid = (obs != 255) & (pre != 1) & np.isfinite(z) & (own >= 0)
            m = valid & wet & ((obs == 0) if kind == 'fa' else (obs == 1))
            sets[scene] = np.unique(own[m])
    rep = {}
    for scene, cells in sets.items():
        v7, v1 = res[scene]['v7'], res[scene]['v1']; ok = np.isfinite(v7) & np.isfinite(v1)
        rel = np.where(ok & (v7 > 1), (v1 - v7) / np.maximum(v7, 1), 0)
        cs = cells[ok[cells]]
        rep[scene] = dict(cells_in_set=int(len(cs)), E7_storage_Mm3=round(float(v7[cs].sum()) / 1e6, 3),
                          change_Mm3=round(float((v1 - v7)[cs].sum()) / 1e6, 4),
                          change_pct=round(100 * float((v1 - v7)[cs].sum() / max(v7[cs].sum(), 1)), 3),
                          cells_changed_over_1pct=int((abs(rel[cs]) > .01).sum()),
                          domain_cells_changed_over_1pct=int((abs(rel) > .01).sum()),
                          domain_change_Mm3=round(float((v1 - v7)[ok].sum()) / 1e6, 3))
    s17, s22 = rep['2026-07-17'], rep['2026-07-22']
    rep['resolvable'] = not (abs(s17['change_pct']) < 1 and abs(s22['change_pct']) < 1 and max(s17['domain_cells_changed_over_1pct'], s22['domain_cells_changed_over_1pct']) < 50)
    (OUT / 'storage.json').write_text(json.dumps(rep, indent=2)); print(json.dumps(rep, indent=2))

elif mode == 'verdict':
    import pandas as pd
    SW = BASE / 'results/terrain_swap_l1c'
    df = pd.read_csv(SW / 'scores.csv').set_index(['scene', 'arm']); run = json.loads((SW / 'run.json').read_text())
    gain = {s: float(df.loc[(s, 'swap'), 'CSI'] - df.loc[(s, 'E7'), 'CSI']) for s in ['2026-07-17', '2026-07-22']}
    fa17, h22 = float(df.loc[('2026-07-17', 'swap'), 'false_alarms_km2']), float(df.loc[('2026-07-22', 'swap'), 'hits_km2'])
    gates = dict(a_mean_gain_ge_001=bool(np.mean(list(gain.values())) >= .01), a_no_scene_loses_over_001=bool(min(gain.values()) >= -.01),
                 b_fa17_le_276p7=bool(fa17 <= 276.7), c_hits22_ge_95p59=bool(h22 >= 95.59),
                 d_mass_lt_0p1=bool(abs(run['mass_error_percent']) < .1), e_face_n_equal_E7=bool(run['face_n_equal_E7']))
    res = dict(gain=gain, fa17_km2=fa17, hits22_km2=h22, mass_error_percent=run['mass_error_percent'], gates=gates, PASS=all(gates.values()))
    (OUT / 'verdict_all_gates.json').write_text(json.dumps(res, indent=2)); print(json.dumps(res, indent=2))
