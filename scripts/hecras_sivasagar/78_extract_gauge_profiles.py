"""Read-only cross-section and gauge-placement diagnostics, not surveyed banks.

Sections are normal to a +/-150m chord of historical GRWL or modeled D8
centerlines. Nearest-neighbor samples retain the DEM's native 30m detail;
15m plot sampling does not create finer terrain. Side-strip maxima are
descriptive terrain crests, not identified embankments or surveyed banks.
"""
from pathlib import Path
import json
import h5py
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from shapely.geometry import Point, LineString, Polygon
from shapely.strtree import STRtree
from pyproj import Transformer
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/'digital_twin/sivasagar'
RES, DATA = BASE/'results', BASE/'data'
OUT = RES/'gauge_geometry_audit'
OUT.mkdir(exist_ok=True)
GEO = 'Geometry/2D Flow Areas/Sivasagar_Domain'
TS = 'Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series'
STATIONS = [
    ('Sivasagar','018-UBDDIB','Dikhow',26+58/60+54/3600,94+34/60+44/3600),
    ('Bihubar','017-UBDDIB','Dikhow',26.853333,94.800556),
    ('Nanglamoraghat','016-UBDDIB','Desang',26.985,94.776667),
    ('Desangpani','015-UBDDIB','Desang',27.046667,94.912222),
]
tr = Transformer.from_crs(4326,32646,always_xy=True)
grwl = gpd.read_file(RES/'routing_audit/grwl_reference.geojson').to_crs(32646)
grwl = grwl[grwl.lakeFlag == 0].copy()
routes = gpd.read_file(RES/'routing_audit/traced_trunks.gpkg')
offsets = np.arange(-1500,1501,15,dtype=float)
sections, rows, summary = [], [], []
for name,code,river,lat,lon in STATIONS:
    gauge = Point(tr.transform(lon,lat))
    ix = grwl.distance(gauge).idxmin()
    refs = {'GRWL':grwl.geometry.loc[ix], 'D8':routes[routes.river == river].geometry.iloc[0]}
    for source,line in refs.items():
        assert line.geom_type == 'LineString'
        along = line.project(gauge)
        center = line.interpolate(along)
        pa,pb = line.interpolate(max(0,along-150)),line.interpolate(min(line.length,along+150))
        tangent = np.array([pb.x-pa.x,pb.y-pa.y]);tangent /= np.linalg.norm(tangent)
        normal = np.array([-tangent[1],tangent[0]])
        coords = np.array([center.x,center.y])+offsets[:,None]*normal
        section = dict(station=name,code=code,river=river,source=source,
                       gauge_x=gauge.x,gauge_y=gauge.y,center_x=center.x,center_y=center.y,
                       gauge_to_center_m=gauge.distance(center),grwl_width_m=float(grwl.loc[ix,'width_med_']))
        sections.append(dict(**section,geometry=LineString(coords)))
        for distance,(x,y) in zip(offsets,coords):
            rows.append(dict(**section,offset_m=distance,x=x,y=y))

df = pd.DataFrame(rows)
coords = df[['x','y']].to_numpy()
for label,filename in dict(raw='dem_raw.tif',filled='dem_filled.tif',raw_burn='dem_rawburn_4m.tif',filled_burn='dem_burn_4m.tif').items():
    with rasterio.open(DATA/filename) as src:
        assert src.crs.to_epsg() == 32646
        values = np.array([v[0] for v in src.sample(coords,masked=True)],dtype=float)
        if src.nodata is not None:values[values==src.nodata] = np.nan
        values[(values<0)|(values>4000)] = np.nan
        df[label+'_m'] = values

files = dict(control='c600_d4_gridimerg_r30_0705_432h.p01.hdf',
             C3='c600_d4_gridchannelc3fast_r30_0705_432h.p01.hdf',
             D1='c600_d4_gridrawimergd1_r30_0705_432h.p01.hdf')
for arm,filename in files.items():
    with h5py.File(RES/filename) as f:
        g=f[GEO]; indexes=g['Cells FacePoint Indexes'][:];xy=g['FacePoints Coordinate'][:]
        real=np.flatnonzero((indexes>=0).sum(axis=1)>=3)
        polygons=[Polygon(xy[indexes[c][indexes[c]>=0]]) for c in real]
        tree=STRtree(polygons)
        matches=tree.query(shapely.points(coords),predicate='intersects')
        owner=np.full(len(coords),-1,dtype=int)
        # Border ties use a deterministic first polygon; report coverage.
        for point_i,polygon_i in zip(*matches):
            if owner[point_i]<0:owner[point_i]=real[polygon_i]
        df[arm+'_cell']=owner
        times=pd.DatetimeIndex(pd.to_datetime([x.decode() for x in f[TS+'/Time Date Stamp'][:]],format='%d%b%Y %H:%M:%S'))
        for tag,when in [('before','2026-07-18 00:00'),('surge','2026-07-20 04:00')]:
            values=f[TS+'/2D Flow Areas/Sivasagar_Domain/Water Surface'][times.get_loc(when)]
            df[arm+'_'+tag+'_wse_m']=np.where(owner>=0,values[np.maximum(owner,0)],np.nan)

obs=pd.read_csv(RES/'cwc_four_gauges_july2026.csv');obs['utc']=pd.to_datetime(obs.utc)
for (name,source),d in df.groupby(['station','source'],sort=False):
    code=d.code.iloc[0];o=obs[(obs.station_code==code)&(obs.datatype_code=='HHS')].sort_values('utc')
    ox=pd.DatetimeIndex(o.utc).as_unit('ns').astype('int64').to_numpy()
    entry=dict(station=name,source=source,gauge_to_center_m=float(d.gauge_to_center_m.iloc[0]),grwl_width_m=float(d.grwl_width_m.iloc[0]))
    for tag,when in [('before','2026-07-18 00:00'),('surge','2026-07-20 04:00')]:
        entry['observed_'+tag+'_stage_m']=float(np.interp(pd.Timestamp(when).value,ox,o.value))
    for terrain in ['raw','filled','raw_burn','filled_burn']:
        z=d[terrain+'_m'];center_min=float(z[d.offset_m.abs()<=60].min())
        entry[terrain+'_central120m_min_m']=center_min
        for side,mask in [('side_A',(d.offset_m>=50)&(d.offset_m<=300)),('side_B',(d.offset_m<=-50)&(d.offset_m>=-300))]:
            crest=float(z[mask].max());entry[terrain+'_'+side+'_strip_max_m']=crest
            entry[terrain+'_'+side+'_relief_above_central_min_m']=crest-center_min
    entry['maximum_fill_height_within500m_m']=float((d.filled_m-d.raw_m)[d.offset_m.abs()<=500].max())
    summary.append(entry)

df.to_csv(OUT/'cross_section_samples.csv',index=False)
pd.DataFrame(summary).to_csv(OUT/'cross_section_summary.csv',index=False)
gpd.GeoDataFrame(sections,crs=32646).to_file(OUT/'cross_sections.gpkg',layer='sections',driver='GPKG')
fig,axes=plt.subplots(4,2,figsize=(15,16))
for i,(name,_,_,_,_) in enumerate(STATIONS):
    for j,source in enumerate(['GRWL','D8']):
        ax=axes[i,j];d=df[(df.station==name)&(df.source==source)&(df.offset_m.abs()<=600)]
        for terrain,color,style in [('raw','black','-'),('filled','gray','--'),('raw_burn','royalblue','-'),('filled_burn','darkorange','--')]:
            ax.plot(d.offset_m,d[terrain+'_m'],color=color,ls=style,lw=1.3,label=terrain.replace('_',' '))
        for arm,color in [('control','green'),('C3','purple'),('D1','deepskyblue')]:
            terrain=d.raw_burn_m if arm=='D1' else d.filled_burn_m
            water=np.where(d[arm+'_surge_wse_m']>terrain+.1,d[arm+'_surge_wse_m'],np.nan)
            ax.plot(d.offset_m,water,color=color,lw=1,label=arm+' wet WSE Jul20 04UTC')
        ax.axvline(0,color='gray',lw=.7)
        ax.set_title(f'{name}: {source} section; gauge offset {d.gauge_to_center_m.iloc[0]:.0f} m')
        ax.set_ylabel('Terrain/model water level (m)');ax.set_xlabel('Across-section distance (m)');ax.grid(alpha=.2)
axes[0,0].legend(fontsize=7,ncol=2)
fig.suptitle('Gauge reach cross-sections: 30m DEM and synthetic burns, not surveyed bathymetry\nHistorical GRWL and D8 section orientations are diagnostic alternatives; CWC absolute stages omitted because datum alignment is unresolved',fontsize=12)
fig.tight_layout(rect=(0,0,1,.96));fig.savefig(OUT/'gauge_cross_sections.png',dpi=150);plt.close(fig)
fig,axes=plt.subplots(2,2,figsize=(12,11))
for ax,(name,_,river,lat,lon) in zip(axes.ravel(),STATIONS):
    x,y=tr.transform(lon,lat);bb=(x-1500,y-1500,x+1500,y+1500)
    grwl.clip(shapely.box(*bb)).plot(ax=ax,color='blue',lw=2)
    routes[routes.river==river].clip(shapely.box(*bb)).plot(ax=ax,color='darkorange',lw=1)
    for section in sections:
        if section['station']==name:
            q=np.array(section['geometry'].coords);ax.plot(q[:,0],q[:,1],ls='--',color='gray' if section['source']=='GRWL' else 'brown',label=section['source']+' cut')
    ax.scatter([x],[y],color='red',s=25,label='Gauge coordinate');ax.set_xlim(bb[0],bb[2]);ax.set_ylim(bb[1],bb[3]);ax.set_aspect('equal');ax.set_title(name);ax.legend(fontsize=7)
fig.suptitle('Blue: historical GRWL; orange: modeled D8 trunk; red: gauge coordinate\nPlacement diagnostic, not a current surveyed river map')
fig.tight_layout(rect=(0,0,1,.94));fig.savefig(OUT/'gauge_profile_locations.png',dpi=150);plt.close(fig)
metadata=dict(profile_extent_m=1500,plot_extent_m=600,plot_sampling_m=15,terrain_resolution_m=30,
              tangent_halfwindow_m=150,side_strip_m=[50,300],model_time_utc='2026-07-20 04:00',
              limitations='No surveyed banks/bed, no gauge vertical-datum alignment. Strip maxima are not verified bank crests. GRWL is historical. Bihubar coordinate is uncertain. No hydraulic parameters fitted or changed.')
(OUT/'metadata.json').write_text(json.dumps(metadata,indent=2))
print(pd.DataFrame(summary).round(3).to_string(index=False))
