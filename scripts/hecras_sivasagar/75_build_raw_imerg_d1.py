"""D1: clone the IMERG control and substitute the existing raw-burn terrain.

No existing project is overwritten. The compiled terrain tables are verified
against the completed raw-terrain control by the scorer after computation.
"""
from pathlib import Path
import hashlib
import json
import os
import shutil
import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/'digital_twin/sivasagar'
SRC = BASE/'hecras_c600_d4_grid_imerg'
RAW = BASE/'hecras_c600_d4_raw'
DST = BASE/'hecras_c600_d4_grid_rawimergd1'
OUT = BASE/'results/raw_imerg_d1'
assert not DST.exists(), f'Refusing to overwrite {DST}'
assert DST.parent.resolve() == BASE.resolve()
OUT.mkdir(exist_ok=True)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

shutil.copytree(SRC, DST, ignore=shutil.ignore_patterns(
    'Terrain', '*.p01.hdf', '*.tmp.hdf', '_compute_p01.log', '*.bco01', '*.ic.o01'))
shutil.copytree(RAW/'Terrain', DST/'Terrain')
shutil.copy2(RAW/'Sivasagar_2D.g01.hdf', DST/'Sivasagar_2D.g01.hdf')
assert sha(DST/'rain_grid.nc') == sha(SRC/'rain_grid.nc')
for filename in ['Sivasagar_2D.p01', 'Sivasagar_2D.g01', 'Sivasagar_2D.u01', 'Sivasagar_2D.u01.hdf']:
    assert sha(DST/filename) == sha(SRC/filename), filename
for source in (RAW/'Terrain').iterdir():
    if source.is_file():
        assert sha(source) == sha(DST/'Terrain'/source.name), source.name
# Reuse the existing native raw-terrain tables, rather than trusting timestamp
# invalidation to rebuild an old filled-terrain geometry.
key = 'Geometry/2D Flow Areas/Sivasagar_Domain/'
with h5py.File(DST/'Sivasagar_2D.g01.hdf') as d, h5py.File(SRC/'Sivasagar_2D.g01.hdf') as c, h5py.File(BASE/'results/c600_d4_r30_0705_432h_raw.p01.hdf') as r:
    for name in ['Cells FacePoint Indexes','FacePoints Coordinate','Cells Center Coordinate','Faces Cell Indexes','Cells Surface Area',"Cells Center Manning's n"]:
        assert np.array_equal(d[key+name][:], c[key+name][:]), name
    for name in ['Cells Volume Elevation Info','Cells Volume Elevation Values','Faces Area Elevation Info','Faces Area Elevation Values']:
        assert np.array_equal(d[key+name][:], r[key+name][:]), name
report = dict(project=str(DST), control=str(SRC), raw_terrain_source=str(RAW/'Terrain'),
              build_pass=True, rain_sha256=sha(DST/'rain_grid.nc'),
              identical_plan_geometry_text_flow_text_and_flow_hdf=True,
              terrain_files_identical_to_raw_control=True,
              compiled_raw_terrain_tables_verified=True,
              note='Reuses verified existing raw native geometry/property tables with identical mesh. Scorer rechecks output tables/minima. Same 600m mesh, n0.04, IMERG rainfall and runoff0.3, 432h July5-23. No input fitting.')
(OUT/'build.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
