"""Summarize exploratory rise changes at fixed D8 river anchors.

Does not replace registered gauge coordinates or pilot verdicts. Uses July20
04UTC to match profile snapshots; registered pilots used03:30UTC.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'digital_twin/sivasagar/results/gauge_geometry_audit'
samples=pd.read_csv(OUT/'cross_section_samples.csv')
summary=pd.read_csv(OUT/'cross_section_summary.csv')
stations=['Sivasagar','Bihubar','Nanglamoraghat','Desangpani']
rows=[]
for name in stations:
    d=samples[(samples.station==name)&(samples.source=='D8')&(samples.offset_m==0)].iloc[0]
    s=summary[(summary.station==name)&(summary.source=='D8')].iloc[0]
    observed=float(s.observed_surge_stage_m-s.observed_before_stage_m)
    rows.append(dict(station=name,arm='CWC',rise_m=observed))
    for arm in ['control','C3','D1']:
        terrain=d.raw_burn_m if arm=='D1' else d.filled_burn_m
        wet_both=bool(min(d[arm+'_before_wse_m'],d[arm+'_surge_wse_m'])>terrain+.1)
        assert wet_both, f'Dry anchor cannot be interpreted as river stage: {name}/{arm}'
        rows.append(dict(station=name,arm=arm,rise_m=float(d[arm+'_surge_wse_m']-d[arm+'_before_wse_m']),
                         wet_at_both_instants=wet_both,river_anchor_to_fixed_gauge_m=float(s.gauge_to_center_m)))
df=pd.DataFrame(rows);df.to_csv(OUT/'river_anchor_rise_check.csv',index=False)
fig,ax=plt.subplots(figsize=(11,4.8))
x=np.arange(len(stations));width=.19
for j,(arm,color,label) in enumerate([('CWC','black','Observed gauge'),('control','green','Control: river anchor'),('C3','purple','C3: river anchor'),('D1','deepskyblue','D1: river anchor')]):
    vals=[float(df[(df.station==name)&(df.arm==arm)].rise_m.iloc[0]) for name in stations]
    bars=ax.bar(x+(j-1.5)*width,vals,width,color=color,label=label)
    ax.bar_label(bars,fmt='%.2f',fontsize=8,padding=3)
ax.set_xticks(x,stations);ax.set_ylabel('Water-level increase (m)');ax.set_ylim(0,7.3)
ax.set_title('River rise remains too small after checking the modeled river location\nJuly18 00UTC to July20 04UTC; exploratory comparison, not a revised pilot verdict')
ax.legend(ncol=2,fontsize=8);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
fig.text(.5,.025,'Model D8 anchors are near fixed gauges; Bihubar is about274m away. All modeled anchor pixels are wet at both times.\nChanges remove constant vertical offsets, but exact cross-section placement remains uncertain.',ha='center',fontsize=8)
fig.tight_layout(rect=(0,.09,1,1));fig.savefig(OUT/'river_anchor_rise_check.png',dpi=150)
(OUT/'river_anchor_rise_metadata.json').write_text(json.dumps(dict(start_utc='2026-07-18 00:00',end_utc='2026-07-20 04:00',
    scope='Secondary fixed model-river anchors, not calibrated gauge relocation. Does not override earlier registered verdicts or use absolute stage offsets.'),indent=2))
print(df.round(3).to_string(index=False))
