"""Map visually checked facts from official local plans; no model changes.

The contingency plan is pre-event information, not gate-operation history.
July22 'embankment affected' records are NOT 'embankment breached' records.
Coordinates are preserved as published, with spatial checks rather than snaps.
"""
from pathlib import Path
import json
import h5py
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import Point
from pyproj import Transformer
import rasterio
from rasterio.windows import Window
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'digital_twin/sivasagar';RES=BASE/'results';OUT=RES/'gauge_geometry_audit'
SOURCE=ROOT/'docs/research/2026-11-17'
# Serial numbers/coordinates/status checked against rendered PDF pages11-12.
facts=[
 (1,'Garh Chiga','Brahmaputra',26.961576,94.446290,'Not Working',11),
 (2,'Mori-Dilihi','Dikhow',26.986290,94.503790,'Partially Working',11),
 (3,'Rajabari','Darika',27.010414,94.624293,'Not Working',11),
 (4,'Rangagara','Desang',27.029850,94.869083,'Not Working',11),
 (5,'Amlokhoi Deoshal','Desang',27.027037,94.855645,'Not Working',11),
 (6,'Chumoni','Desang',27.022297,94.846348,'Partially Working',11),
 (7,'Attipomia','Desang',26.998500,94.816028,'Not Working',11),
 (8,'Ghurachua','Desang',26.988947,94.791367,'Not Working',12),
 (9,'Ujjani Baksu','Desang',26.981468,94.768309,'Not Working',12),
 (10,'Sarubill','Desang',26.983954,94.763100,'Not Working',12),
 (11,'Kotoky Koch Gaon','Desang',26.985574,94.757626,'Not Working',12),
 (12,'Baksu Kheluwa Duwari','Desang',26.996908,94.740793,'Partially Working',12),
 (13,'Baksu Mout Gaon','Desang',27.004953,94.733056,'Not Working',12),
 (14,'Borpatra','Desang',27.030049,94.723249,'Partially Working',12),
 (15,'Kari Basti Ch1.545km','Dikhow',26.920575,94.750871,'Partially Working',12),
 (16,'Kari Basti Ch0.775km','Dikhow',26.922788,94.741424,'Partially Working',12),
 (17,'Mout Gaon','Dikhow',26.893937,94.755055,'Partially Working',12),
]
df=pd.DataFrame(facts,columns=['serial','name','river','lat','lon','published_condition','source_pdf_page'])
df['source_document']='Sivasagar Flood Contingency Plan2026, sectionB'
df['interpretation']='Pre-event condition only; gate aperture/invert/crest and July operation unknown'
chainage={1:4.6,2:54.38,3:4.611,4:3.668,5:5.663,6:6.850,7:9.177,8:14.695,9:18.565,10:19.380,11:20.080,12:22.490,13:23.720,14:27.650,15:1.545,16:.775,17:2.968}
df['published_local_chainage_km']=df.serial.map(chainage)
def reach(serial):
    if serial==1:return 'Brahmaputra dyke, Dikhow mukh to Mukaloni'
    if serial==2:return 'Dikhow right bank, NH bridge to Dikhow mukh'
    if serial==3:return 'Dorika right bank, AT Road to Dhai Ali'
    if 4<=serial<=8:return 'Desang left bank, Rajgarh to Pathaligarh'
    if 9<=serial<=13:return 'Desang left bank, Pathaligarh to Bahgarh'
    if serial==14:return 'Desang left bank, Bahgarh to AT Road'
    if serial in [15,16]:return 'Dikhow right bank, Ramani Ali to Balighat RCC bridge'
    return 'Dikhow left bank, Upper Nazira to Sundarpukhuri'
df['published_embankment_reach']=df.serial.map(reach)
assert len(df)==17 and df.serial.is_unique and df.lat.between(26,28).all() and df.lon.between(94,96).all()
df.to_csv(SOURCE/'official_sluices_2026.csv',index=False)
gdf=gpd.GeoDataFrame(df,geometry=gpd.points_from_xy(df.lon,df.lat),crs=4326).to_crs(32646)
domain=gpd.read_file(BASE/'data/boundary_utm46n.gpkg').geometry.iloc[0]
grwl=gpd.read_file(RES/'routing_audit/grwl_reference.geojson').to_crs(32646)
grwl=grwl[grwl.lakeFlag==0];river=grwl.geometry.union_all()
routes=gpd.read_file(RES/'routing_audit/traced_trunks.gpkg')
gdf['inside_model']=gdf.geometry.apply(domain.covers)
gdf['distance_to_model_m']=gdf.geometry.distance(domain)
gdf['distance_to_historical_GRWL_m']=gdf.geometry.distance(river)
gdf['distance_to_modeled_D8_trunks_m']=gdf.geometry.distance(routes.geometry.union_all())
gdf.to_file(OUT/'official_structure_locations.gpkg',layer='preseason_sluices',driver='GPKG')
gdf.drop(columns='geometry').to_csv(OUT/'official_sluice_spatial_audit.csv',index=False)
burn_rows=[]
with rasterio.open(BASE/'data/dem_raw.tif') as raw,rasterio.open(BASE/'data/dem_rawburn_4m.tif') as burn:
    for _,site in gdf.iterrows():
        x,y=site.geometry.x,site.geometry.y;rr,cc=raw.index(x,y)
        win=Window(cc-10,rr-10,21,21).intersection(Window(0,0,raw.width,raw.height))
        a,b=raw.read(1,window=win),burn.read(1,window=win);transform=raw.window_transform(win)
        iy,ix=np.indices(a.shape);xx,yy=rasterio.transform.xy(transform,iy,ix,offset='center')
        distance=np.hypot(np.asarray(xx).reshape(a.shape)-x,np.asarray(yy).reshape(a.shape)-y)
        cut=a-b;mask=(cut>3.5)&(distance<=300)
        burn_rows.append(dict(serial=int(site.serial),name=site['name'],published_condition=site.published_condition,
            burn_at_gps_m=float(next(raw.sample([(x,y)]))[0]-next(burn.sample([(x,y)]))[0]),
            nearest_4m_burn_within300m_m=float(distance[mask].min()) if mask.any() else None,
            max_burn_within60m_m=float(cut[distance<=60].max())))
pd.DataFrame(burn_rows).to_csv(OUT/'official_sluices_near_burn.csv',index=False)
# These are the four affected entries on page16, not verified breach locations.
affected=pd.DataFrame([
 ('Dikhow right bank Amlapaty',26.921160,94.733831),
 ('Nazira to Sundarpukhuri Dikhow embankment',26.546000,94.450000),
 ('Baulimoidam embankment',26.534000,94.452600),
 ('Achalapathar',26.954526,94.702940),
],columns=['name','lat','lon'])
affected['category']='Embankment Affected';affected['report_date']='2026-07-22';affected['source_pdf_page']=16
agdf=gpd.GeoDataFrame(affected,geometry=gpd.points_from_xy(affected.lon,affected.lat),crs=4326).to_crs(32646)
agdf['inside_model']=agdf.geometry.apply(domain.covers)
agdf['distance_to_model_m']=agdf.geometry.distance(domain)
agdf['distance_to_historical_GRWL_m']=agdf.geometry.distance(river)
agdf['distance_to_modeled_Dikhow_trunk_m']=agdf.geometry.distance(routes[routes.river=='Dikhow'].geometry.iloc[0])
agdf['use_as_breach_opening']=False
agdf.drop(columns='geometry').to_csv(SOURCE/'official_embankment_affected_2026-07-22.csv',index=False)
agdf.to_file(OUT/'official_structure_locations.gpkg',layer='reported_affected_22July',driver='GPKG')

paths=gpd.read_file(OUT/'instantaneous_directed_paths.gpkg')
fig,axes=plt.subplots(1,2,figsize=(14,7))
domain_gdf=gpd.GeoSeries([domain],crs=32646)
domain_gdf.boundary.plot(ax=axes[0],color='gray',lw=.7)
grwl.plot(ax=axes[0],color='royalblue',lw=.7)
gdf.plot(ax=axes[0],color='darkorange',markersize=20)
agdf.plot(ax=axes[0],color='red',marker='x',markersize=35)
for _,r in gdf.iterrows():
    if r.serial in [1,2,3,4,6,8,11,12,14,15,17]:
        axes[0].annotate(str(r.serial),(r.geometry.x,r.geometry.y),xytext=(3,3),textcoords='offset points',fontsize=7)
axes[0].set_title('Official sluices (orange) and affected entries (red x)\nGray model perimeter; published coordinates retained')
tr=Transformer.from_crs(4326,32646,always_xy=True);x,y=tr.transform(94.776667,26.985)
box=shapely.box(x-3500,y-3500,x+3500,y+3500)
grwl.clip(box).plot(ax=axes[1],color='royalblue',lw=1)
part=paths[(paths.arm=='C3')&(paths.station=='Nanglamoraghat')&(paths.anchor=='D8')&(paths.stage=='surge')&(paths.off_river_distance_m==250)]
if len(part):part.plot(ax=axes[1],color='purple',lw=2)
local=gdf[gdf.geometry.intersects(box)];local.plot(ax=axes[1],color='darkorange',markersize=40)
label_offsets={8:(6,9),9:(12,-18),10:(-70,-24),11:(-100,12)}
for _,r in local.iterrows():
    axes[1].annotate(str(r.serial)+' '+r['name'],(r.geometry.x,r.geometry.y),xytext=label_offsets.get(int(r.serial),(4,4)),
                     textcoords='offset points',fontsize=7,arrowprops=dict(arrowstyle='-',lw=.4,color='gray'))
axes[1].scatter([x],[y],color='red',s=25);axes[1].set_xlim(x-3500,x+3500);axes[1].set_ylim(y-3500,y+3500)
axes[1].set_title('Desang near Nanglamoraghat\nPurple: instantaneous C3 cell-center path, not a surveyed spill route')
for ax in axes:ax.set_aspect('equal');ax.tick_params(labelsize=7)
fig.suptitle('Official local structures now located for follow-up; no structures added to the hydraulic model')
fig.tight_layout(rect=(0,0,1,.94));fig.savefig(OUT/'official_structures_and_connections.png',dpi=150)
metadata=dict(source_url='https://sivasagar.assam.gov.in/sites/default/files/public_utility/Flood%20Contingency%20Plan%202026%20Final%20pdf.pdf',
    source_pages=[11,12],visually_checked=True,sluice_count=17,condition_counts=df.published_condition.value_counts().to_dict(),
    inside_model_count=int(gdf.inside_model.sum()),
    event_report='OfficialASDMA22July2026, pp15-16: Sivasagar0underEmbankmentBreached and4underEmbankmentAffected. This is the selected daily report, not a complete event chronology or proof no breaches occurred.',
    limitations='No gate geometry, aperture, invert/crest heights, flow coefficients or event operation/breach time supplied here. Two affected-entry coordinates fall far from their named Dikhow reach and need validation; never silently relocate them.')
(OUT/'official_structure_metadata.json').write_text(json.dumps(metadata,indent=2))
print(gdf.drop(columns='geometry').round(2).to_string(index=False))
print(agdf.drop(columns='geometry').round(2).to_string(index=False))
print(json.dumps(metadata,indent=2))
