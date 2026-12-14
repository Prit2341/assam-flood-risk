"""Lowest face-barrier paths from river cells towards nearby off-river cells.

This is a geometric connectivity diagnostic, NOT a discharge calculation.
It minimizes the maximum native face/cell minimum elevation along a path.
Targets use whole-polygon distance from historical GRWL (250/500m); all cells
are restricted to 2km of the starting river point. No bank height is inferred.
Wet-face flags use saved instantaneous output, not integrated water volumes.
"""
from pathlib import Path
import heapq
import json
import h5py
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import Polygon, LineString, Point
from shapely.strtree import STRtree

ROOT=Path(__file__).resolve().parents[2]
RES=ROOT/'digital_twin/sivasagar/results'
OUT=RES/'gauge_geometry_audit'
GEO='Geometry/2D Flow Areas/Sivasagar_Domain'
TS='Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series'
anchors=gpd.read_file(OUT/'cross_sections.gpkg')
grwl=gpd.read_file(RES/'routing_audit/grwl_reference.geojson').to_crs(32646)
river=grwl[grwl.lakeFlag==0].geometry.union_all()
files=dict(control='c600_d4_gridimerg_r30_0705_432h.p01.hdf',
           C3='c600_d4_gridchannelc3fast_r30_0705_432h.p01.hdf',
           D1='c600_d4_gridrawimergd1_r30_0705_432h.p01.hdf')
summary,paths,face_rows=[],[],[]
for arm,filename in files.items():
    with h5py.File(RES/filename) as f:
        g=f[GEO];xy=g['Cells Center Coordinate'][:];idx=g['Cells FacePoint Indexes'][:]
        vertices=g['FacePoints Coordinate'][:];real=np.flatnonzero((idx>=0).sum(1)>=3)
        polygons=[Polygon(vertices[idx[c][idx[c]>=0]]) for c in real]
        tree=STRtree(polygons);valid=np.zeros(len(xy),bool);valid[real]=True
        pairs=g['Faces Cell Indexes'][:];face_min=g['Faces Minimum Elevation'][:];cell_min=g['Cells Minimum Elevation'][:]
        admissible=(pairs.min(1)>=0)&(pairs.max(1)<len(xy))
        admissible &= valid[np.clip(pairs[:,0],0,len(xy)-1)]&valid[np.clip(pairs[:,1],0,len(xy)-1)]
        times=pd.DatetimeIndex(pd.to_datetime([x.decode() for x in f[TS+'/Time Date Stamp'][:]],format='%d%b%Y %H:%M:%S'))
        states={}
        for tag,when in [('before','2026-07-18 00:00'),('surge','2026-07-20 04:00')]:
            i=times.get_loc(when)
            states[tag]=(f[TS+'/2D Flow Areas/Sivasagar_Domain/Water Surface'][i],
                         f[TS+'/2D Flow Areas/Sivasagar_Domain/Face Velocity'][i])
        for _,anchor in anchors.iterrows():
            point=Point(anchor.center_x,anchor.center_y)
            matches=tree.query(point,predicate='intersects');assert len(matches)>0
            start=int(real[int(matches[0])])
            local=valid&(np.linalg.norm(xy-[point.x,point.y],axis=1)<=2000);local[start]=True
            face_ids=np.flatnonzero(admissible&local[np.clip(pairs[:,0],0,len(xy)-1)]&local[np.clip(pairs[:,1],0,len(xy)-1)])
            adjacency={int(c):[] for c in np.flatnonzero(local)}
            for fid in face_ids:
                a,b=map(int,pairs[fid]);barrier=float(max(face_min[fid],cell_min[a],cell_min[b]))
                adjacency[a].append((b,int(fid),barrier));adjacency[b].append((a,int(fid),barrier))
            cost={start:float(cell_min[start])};parent={};heap=[(cost[start],start)]
            while heap:
                level,c=heapq.heappop(heap)
                if level!=cost[c]:continue
                for neighbor,fid,barrier in adjacency[c]:
                    candidate=max(level,barrier)
                    if candidate<cost.get(neighbor,np.inf):
                        cost[neighbor]=candidate;parent[neighbor]=(c,fid);heapq.heappush(heap,(candidate,neighbor))
            ids=np.array(list(cost),dtype=int)
            distances=shapely.distance([polygons[int(np.searchsorted(real,c))] for c in ids],river)
            start_poly=polygons[int(np.flatnonzero(real==start)[0])]
            vertex_distance=float(shapely.distance(shapely.points(np.asarray(start_poly.exterior.coords)),river).max())
            for radius in [250,500]:
                targets=ids[(distances>=radius)&(ids!=start)]
                row=dict(arm=arm,station=anchor.station,anchor=anchor.source,off_river_distance_m=radius,
                         start_cell=start,start_cell_area_m2=float(g['Cells Surface Area'][start]),
                         start_cell_vertex_max_distance_to_GRWL_m=vertex_distance,
                         start_cell_contains_land_beyond_target_distance=bool(vertex_distance>=radius),
                         search_radius_m=2000)
                if not len(targets):
                    summary.append(dict(**row,status='No reachable target in local search'));continue
                end=int(min(targets,key=lambda c:(cost[c],np.linalg.norm(xy[c]-xy[start]))))
                cells,faces=[end],[]
                while cells[-1]!=start:
                    p,fid=parent[cells[-1]];cells.append(p);faces.append(fid)
                cells=cells[::-1];faces=faces[::-1]
                row.update(status='Potential connection only',target_cell=end,barrier_level_m=cost[end],
                           barrier_above_start_minimum_m=cost[end]-float(cell_min[start]),face_count=len(faces))
                for tag,(wse,velocity) in states.items():
                    active=(np.maximum(wse[pairs[faces,0]],wse[pairs[faces,1]])>face_min[faces]+1e-5)&(np.abs(velocity[faces])>1e-6)
                    row[tag+'_start_wse_m']=float(wse[start]);row[tag+'_target_wse_m']=float(wse[end])
                    row[tag+'_active_path_faces']=int(active.sum());row[tag+'_all_path_faces_active']=bool(active.all())
                for order,fid in enumerate(faces):
                    face_rows.append(dict(arm=arm,station=anchor.station,anchor=anchor.source,
                        off_river_distance_m=radius,order=order,face=int(fid),face_min_m=float(face_min[fid]),
                        before_abs_velocity_m_s=float(abs(states['before'][1][fid])),surge_abs_velocity_m_s=float(abs(states['surge'][1][fid]))))
                coords=np.vstack([[point.x,point.y],xy[cells]])
                paths.append(dict(**row,geometry=LineString(coords)))
                summary.append(row)

df=pd.DataFrame(summary);df.to_csv(OUT/'local_connection_summary.csv',index=False)
pd.DataFrame(face_rows).to_csv(OUT/'local_connection_faces.csv',index=False)
gpd.GeoDataFrame(paths,crs=32646).to_file(OUT/'potential_connection_paths.gpkg',layer='paths',driver='GPKG')
(OUT/'connection_limitations.json').write_text(json.dumps(dict(
    method='Minimize maximum native face/cell minimum elevation along an undirected local mesh path.',
    targets='Entire target cell polygon at least250/500m from historicalGRWL; cell center within2km of start.',
    warning='Not a surveyed bank crest, actual spill trajectory, direction, parcel origin or discharge. A cell spanning channel and floodplain cannot represent their internal hydraulic separation. Native per-face minima can represent tiny low sections. Active-face flags are hourly snapshots; they do not prove downstream-directed flow along the whole path. Results can depend on search radius and target definition.'),indent=2))
print(df.round(3).to_string(index=False))
