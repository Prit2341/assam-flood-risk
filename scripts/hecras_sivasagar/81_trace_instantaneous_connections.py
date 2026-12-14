"""Trace directed active face-velocity paths at two saved instants.

Positive velocity follows the native normal from cell0 toward cell1, verified
against every internal real face's normal and the native outlet flow signs.
Paths are instantaneous model connections, not parcels or cumulative spill
volumes. A starting cell can include both river and floodplain.
"""
from pathlib import Path
from collections import deque
import json
import sys
import h5py
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import Polygon,Point,LineString
from shapely.strtree import STRtree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
RES=ROOT/'digital_twin/sivasagar/results';BASEOUT=RES/'gauge_geometry_audit'
SPEED=float(sys.argv[1]) if len(sys.argv)>1 else 1e-4
assert SPEED in [1e-4,1e-3,1e-2]
OUT=BASEOUT if SPEED==1e-4 else BASEOUT/f'speed_{SPEED:g}'
OUT.mkdir(exist_ok=True)
GEO='Geometry/2D Flow Areas/Sivasagar_Domain'
TS='Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series'
anchors=gpd.read_file(BASEOUT/'cross_sections.gpkg')
grwl=gpd.read_file(RES/'routing_audit/grwl_reference.geojson').to_crs(32646)
grwl=grwl[grwl.lakeFlag==0];river=grwl.geometry.union_all()
files=dict(control='c600_d4_gridimerg_r30_0705_432h.p01.hdf',C3='c600_d4_gridchannelc3fast_r30_0705_432h.p01.hdf',D1='c600_d4_gridrawimergd1_r30_0705_432h.p01.hdf')
rows,paths,face_rows,verification=[],[],[],{}
for arm,filename in files.items():
    with h5py.File(RES/filename) as f:
        g=f[GEO];b=f[TS+'/2D Flow Areas/Sivasagar_Domain']
        xy=g['Cells Center Coordinate'][:];idx=g['Cells FacePoint Indexes'][:];vertices=g['FacePoints Coordinate'][:]
        real=np.flatnonzero((idx>=0).sum(1)>=3);real_mask=np.zeros(len(xy),bool);real_mask[real]=True
        polygons=[Polygon(vertices[idx[c][idx[c]>=0]]) for c in real];tree=STRtree(polygons)
        pairs=g['Faces Cell Indexes'][:];normals=g['Faces NormalUnitVector and Length'][:,:2]
        good=(pairs.min(1)>=0)&(pairs.max(1)<len(xy))
        good &= real_mask[np.clip(pairs[:,0],0,len(xy)-1)]&real_mask[np.clip(pairs[:,1],0,len(xy)-1)]
        dots=np.sum((xy[pairs[good,1]]-xy[pairs[good,0]])*normals[good],axis=1)
        assert (dots>0).all(), 'Native face normals do not consistently point cell0 to cell1'
        times=pd.DatetimeIndex(pd.to_datetime([x.decode() for x in f[TS+'/Time Date Stamp'][:]],format='%d%b%Y %H:%M:%S'))
        outlet=b['Boundary Conditions/Outlet_West - Flow per Face']
        outlet_faces=outlet.attrs['Faces'].astype(int)
        outlet_checks=[]
        for when in ['2026-07-18 00:00','2026-07-20 04:00']:
            i=times.get_loc(when);velocity=b['Face Velocity'][i]
            # The named boundary's positive native flow is outward here. Verify
            # all nonzero outlet signs against real-cell -> external direction.
            q=outlet[i];direction=np.where(real_mask[pairs[outlet_faces,0]],1.,-1.)
            active=abs(q)>1e-6
            assert np.all(np.sign(velocity[outlet_faces][active]*direction[active])==np.sign(q[active]))
            outlet_checks.append(dict(utc=when,nonzero_faces=int(active.sum())))
        verification[arm]=dict(internal_real_face_normals_checked=int(good.sum()),outlet_sign_checks=outlet_checks)
        for _,anchor in anchors.iterrows():
            point=Point(anchor.center_x,anchor.center_y);hits=tree.query(point,predicate='intersects');assert len(hits)>0
            start=int(real[hits[0]]);local=real_mask&(np.linalg.norm(xy-[point.x,point.y],axis=1)<=2000);local[start]=True
            local_ids=np.flatnonzero(local)
            distances=shapely.distance([polygons[int(np.searchsorted(real,c))] for c in local_ids],river)
            candidates=np.flatnonzero(good&local[np.clip(pairs[:,0],0,len(xy)-1)]&local[np.clip(pairs[:,1],0,len(xy)-1)])
            for stage,when in [('before','2026-07-18 00:00'),('surge','2026-07-20 04:00')]:
                i=times.get_loc(when);velocity=b['Face Velocity'][i];wse=b['Water Surface'][i]
                adjacency={int(c):[] for c in local_ids}
                for fid in candidates:
                    if abs(velocity[fid])<=SPEED:continue
                    a,c=map(int,pairs[fid])
                    if velocity[fid]<0:a,c=c,a
                    adjacency[a].append((c,int(fid)))
                parent={};seen={start};queue=deque([start])
                while queue:
                    c=queue.popleft()
                    for neighbor,fid in adjacency[c]:
                        if neighbor not in seen:
                            seen.add(neighbor);parent[neighbor]=(c,fid);queue.append(neighbor)
                for radius in [250,500]:
                    target_set=set(local_ids[(distances>=radius)&(local_ids!=start)])
                    reachable=seen&target_set
                    row=dict(arm=arm,station=anchor.station,anchor=anchor.source,stage=stage,utc=when,
                             off_river_distance_m=radius,start_cell=start,directed_target_reachable=bool(reachable),
                             reachable_offriver_cells=len(reachable),start_wse_m=float(wse[start]),speed_threshold_m_s=SPEED)
                    if reachable:
                        end=min(reachable,key=lambda c:np.linalg.norm(xy[c]-xy[start]))
                        cells,faces=[end],[]
                        while cells[-1]!=start:
                            p,fid=parent[cells[-1]];cells.append(p);faces.append(fid)
                        cells=cells[::-1];faces=faces[::-1]
                        row.update(target_cell=int(end),face_count=len(faces),
                                   min_abs_normal_velocity_m_s=float(abs(velocity[faces]).min()),
                                   max_abs_normal_velocity_m_s=float(abs(velocity[faces]).max()))
                        coords=np.vstack([[point.x,point.y],xy[cells]])
                        paths.append(dict(**row,geometry=LineString(coords)))
                        for order,fid in enumerate(faces):
                            face_rows.append(dict(arm=arm,station=anchor.station,anchor=anchor.source,stage=stage,
                                off_river_distance_m=radius,order=order,face=fid,from_cell=cells[order],to_cell=cells[order+1],
                                normal_velocity_m_s=float(velocity[fid]),from_wse_m=float(wse[cells[order]]),to_wse_m=float(wse[cells[order+1]])))
                    rows.append(row)

df=pd.DataFrame(rows);df.to_csv(OUT/'instantaneous_directed_connections.csv',index=False)
pd.DataFrame(face_rows).to_csv(OUT/'instantaneous_directed_faces.csv',index=False)
gdf=gpd.GeoDataFrame(paths,crs=32646);gdf.to_file(OUT/'instantaneous_directed_paths.gpkg',layer='paths',driver='GPKG')
(OUT/'velocity_direction_verification.json').write_text(json.dumps(verification,indent=2))
(OUT/'directed_connection_limitations.json').write_text(json.dumps(dict(
    method=f'BFS through internal real-cell faces whose native signed normal speed exceeds{SPEED}m/s in the required direction;2km local search.',
    warning='Instantaneous directed model paths only, not complete event trajectories or discharge/volume attribution. Starting cells can include floodplain and local rain. HistoricalGRWL and fixed gauge mapping uncertain. Targets require ENTIREcellpolygon beyond250/500m from historicalGRWL. A reachable path does not establish surveyed-bank overtopping or real-world correctness.'),indent=2))
fig,axes=plt.subplots(2,2,figsize=(12,11))
for ax,name in zip(axes.ravel(),anchors.station.unique()):
    a=anchors[(anchors.station==name)&(anchors.source=='D8')].iloc[0];x,y=a.center_x,a.center_y
    box=shapely.box(x-2000,y-2000,x+2000,y+2000)
    for line in grwl.clip(box).geometry:
        pieces=list(line.geoms) if hasattr(line,'geoms') else [line]
        for piece in pieces:
            if piece.geom_type=='LineString':
                q=np.asarray(piece.coords);ax.plot((q[:,0]-x)/1000,(q[:,1]-y)/1000,color='gray',lw=1)
    for arm,color in [('control','green'),('C3','purple'),('D1','deepskyblue')]:
        part=gdf[(gdf.arm==arm)&(gdf.station==name)&(gdf.anchor=='D8')&(gdf.stage=='surge')&(gdf.off_river_distance_m==250)]
        for line in part.geometry:
            q=np.asarray(line.coords);ax.plot((q[:,0]-x)/1000,(q[:,1]-y)/1000,color=color,lw=2,label=arm)
    ax.scatter([0],[0],color='red',s=20);ax.set_title(name);ax.set_xlim(-2,2);ax.set_ylim(-2,2);ax.set_aspect('equal');ax.set_xlabel('East of river anchor (km)');ax.set_ylabel('North of river anchor (km)')
    if ax.get_legend_handles_labels()[0]:ax.legend(fontsize=8)
fig.suptitle('Instantaneous outward model connections at July20 04UTC\nGreen control, purple C3, cyan D1; gray historical GRWL, red D8 river anchor. Schematic cell paths, not parcel tracks.')
fig.tight_layout(rect=(0,0,1,.94));fig.savefig(OUT/'instantaneous_directed_paths.png',dpi=150)
print(df[(df.anchor=='D8')&(df.off_river_distance_m==250)].to_string(index=False))
