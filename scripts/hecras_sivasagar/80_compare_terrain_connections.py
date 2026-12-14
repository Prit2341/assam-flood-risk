"""Compare mesh connection thresholds to paths through the actual DEM.

Pure geometric minimax levels, not a hydraulic simulation. For each native
target cell from script79, find the lowest maximum raster elevation from the
river anchor to any raster center in that SAME target polygon. Both 4- and
8-neighbor raster graphs are reported; diagonal connectivity is uncertain.
"""
from pathlib import Path
import heapq
import json
import h5py
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import from_bounds
import shapely
from shapely.geometry import Polygon

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'digital_twin/sivasagar';RES=BASE/'results';DATA=BASE/'data';OUT=RES/'gauge_geometry_audit'
anchors=gpd.read_file(OUT/'cross_sections.gpkg')
mesh=pd.read_csv(OUT/'local_connection_summary.csv')
grwl=gpd.read_file(RES/'routing_audit/grwl_reference.geojson').to_crs(32646)
river=grwl[grwl.lakeFlag==0].geometry.union_all()
GEO='Geometry/2D Flow Areas/Sivasagar_Domain'
files=dict(control='c600_d4_gridimerg_r30_0705_432h.p01.hdf',C3='c600_d4_gridchannelc3fast_r30_0705_432h.p01.hdf',D1='c600_d4_gridrawimergd1_r30_0705_432h.p01.hdf')
target_polygons={}
for arm,filename in files.items():
    with h5py.File(RES/filename) as f:
        ids=f[GEO+'/Cells FacePoint Indexes'][:];vertices=f[GEO+'/FacePoints Coordinate'][:]
        for cid in mesh[mesh.arm==arm].target_cell.dropna().astype(int).unique():
            target_polygons[arm,int(cid)]=Polygon(vertices[ids[cid][ids[cid]>=0]])

def minimax(z,valid,start,diagonal):
    h,w=z.shape;cost=np.full(z.shape,np.inf);cost[start]=z[start]
    heap=[(float(z[start]),*start)]
    steps=[(-1,0),(1,0),(0,-1),(0,1)]
    if diagonal:steps += [(-1,-1),(-1,1),(1,-1),(1,1)]
    while heap:
        level,r,c=heapq.heappop(heap)
        if level!=cost[r,c]:continue
        for dr,dc in steps:
            rr,cc=r+dr,c+dc
            if rr<0 or rr>=h or cc<0 or cc>=w or not valid[rr,cc]:continue
            new=max(level,float(z[rr,cc]))
            if new<cost[rr,cc]:cost[rr,cc]=new;heapq.heappush(heap,(new,rr,cc))
    return cost

# Known barrier and corner cases verify both graph conventions before use.
test=np.full((5,5),10.);test[1:4,1:4]=0.;test[0,2]=3.
check=minimax(test,np.ones_like(test,dtype=bool),(2,2),False)
assert check[0,2]==3 and check[0,0]==10
test=np.array([[0.,9.],[9.,0.]])
assert minimax(test,np.ones_like(test,dtype=bool),(0,0),False)[1,1]==9
assert minimax(test,np.ones_like(test,dtype=bool),(0,0),True)[1,1]==0

terrain_rows,comparisons=[],[]
for _,anchor in anchors.iterrows():
    matching=mesh[(mesh.station==anchor.station)&(mesh.anchor==anchor.source)]
    print('Computing',anchor.station,anchor.source,flush=True)
    masks=None
    for terrain,filename in dict(raw='dem_raw.tif',filled='dem_filled.tif',raw_burn='dem_rawburn_4m.tif',filled_burn='dem_burn_4m.tif').items():
        with rasterio.open(DATA/filename) as src:
            window=from_bounds(anchor.center_x-2015,anchor.center_y-2015,anchor.center_x+2015,anchor.center_y+2015,src.transform).round_offsets().round_lengths()
            z=src.read(1,window=window).astype(float);trans=src.window_transform(window)
            rr,cc=np.indices(z.shape);x,y=rasterio.transform.xy(trans,rr,cc,offset='center');x,y=np.asarray(x).reshape(z.shape),np.asarray(y).reshape(z.shape)
            distance=np.hypot(x-anchor.center_x,y-anchor.center_y)
            valid=np.isfinite(z)&(z>0)&(distance<=2000)
            row,col=src.index(anchor.center_x,anchor.center_y)
            start=(row-int(window.row_off),col-int(window.col_off));assert valid[start]
            points=shapely.points(np.c_[x.ravel(),y.ravel()])
            river_distance=shapely.distance(points,river).reshape(z.shape)
            # Conservative pixel-footprint buffer via half-diagonal bound.
            half_diagonal=np.hypot(trans.a,trans.e)/2
            masks={radius:valid&(river_distance>=radius+half_diagonal) for radius in [250,500]}
            polygon_masks={}
            for _,target in matching.iterrows():
                if pd.isna(target.get('target_cell')):continue
                key=(target.arm,int(target.target_cell))
                if key not in polygon_masks:
                    polygon_masks[key]=shapely.covers(target_polygons[key],points).reshape(z.shape)&valid
            for neighbors in [4,8]:
                cost=minimax(z,valid,start,neighbors==8)
                for radius,mask in masks.items():
                    level=float(cost[mask].min()) if mask.any() else np.inf
                    terrain_rows.append(dict(station=anchor.station,anchor=anchor.source,terrain=terrain,
                        neighbors=neighbors,off_river_distance_m=radius,barrier_level_m=level,
                        start_pixel_elevation_m=float(z[start]),source_snap_distance_m=float(distance[start])))
                for _,target in matching.iterrows():
                    expected='raw_burn' if target.arm=='D1' else 'filled_burn'
                    if terrain!=expected or pd.isna(target.get('target_cell')):continue
                    mask=polygon_masks[target.arm,int(target.target_cell)]
                    raster_level=float(cost[mask].min()) if mask.any() else np.inf
                    comparisons.append(dict(arm=target.arm,station=anchor.station,anchor=anchor.source,
                        off_river_distance_m=int(target.off_river_distance_m),neighbors=neighbors,
                        target_cell=int(target.target_cell),target_raster_centers=int(mask.sum()),
                        mesh_barrier_m=float(target.barrier_level_m),raster_barrier_m=raster_level,
                        mesh_minus_raster_m=float(target.barrier_level_m)-raster_level,
                        raster_source_elevation_m=float(z[start]),
                        source_snap_distance_m=float(distance[start])))
pd.DataFrame(terrain_rows).to_csv(OUT/'raster_connection_thresholds.csv',index=False)
df=pd.DataFrame(comparisons);df.to_csv(OUT/'mesh_vs_same_target_terrain.csv',index=False)
(OUT/'terrain_connection_limitations.json').write_text(json.dumps(dict(
    method='Minimax over raster elevations; 4 and8neighbors; 2km circle centered on fixed river anchor.',
    matched_targets='Raster centers inside the exact target cell polygon chosen by the mesh path diagnostic.',
    warning='Neither path is a simulated water trajectory. Differences identify representation-dependent potential connectivity relative to this DEM, not verified levee errors. Raster source is one snapped pixel; mesh source represents an entire cell. DEM30m can miss banks and underwater bed.4/8neighbor difference measures grid-connectivity sensitivity, not measured uncertainty. No parameter fitting or run.'),indent=2))
print(df[(df.anchor=='GRWL')&(df.off_river_distance_m==250)].round(3).to_string(index=False))
