"""F2R2 pre-screen (cheap, no HEC-RAS run): Manning normal-depth rating at the
Bihubar cross-section of the F2R 1D geometry.

Normal depth in the 1D section with HEC-RAS-style vertical walls at the section
ends and NO lateral-weir spill is an UPPER bound on the stage rise the coupled
1D-2D model can produce at that section (spill to 2D can only lower it).
If even this bound is < 8.0 m at <= 3,000 m3/s, F2R2 cannot pass and is not built.
Slope options: local XS invert slope (+-5 km), IWAI lower-section 0.122e-3,
and FABDEM valley slope between the Bihubar section and 10 km downstream.
"""
import json, re, sys
import numpy as np
from pathlib import Path

BASE = Path("D:/BISAG-N/India/Assam/digital_twin/sivasagar")
G = BASE / "hecras_c600_d4_grid_1d2d_f2r/Sivasagar_2D.g01"
OUT = BASE / "results/onedtwod_f2r2"; OUT.mkdir(exist_ok=True)
RS_BIHU = 75417.25

t = G.read_text().splitlines()
xs = {}
i = 0
while i < len(t):
    m = re.match(r"Type RM Length L Ch R = 1 ,\s*([\d.]+)", t[i])
    if m:
        rs = float(m.group(1)); j = i
        while not t[j].startswith("#Sta/Elev="): j += 1
        n = int(t[j].split("=")[1]); vals = []
        k = j + 1
        while len(vals) < 2 * n:
            row = t[k]; vals += [float(row[p:p + 8]) for p in range(0, len(row), 8) if row[p:p + 8].strip()]; k += 1
        se = np.array(vals[:2 * n]).reshape(-1, 2)
        while not t[k].startswith("Bank Sta="): k += 1
        bl, br = map(float, t[k].split("=")[1].split(","))
        xs[rs] = (se, bl, br); i = k
    i += 1
rss = np.array(sorted(xs))
inv = np.array([xs[r][0][:, 1].min() for r in rss])
rs0 = rss[np.argmin(np.abs(rss - RS_BIHU))]
sec, bl, br = xs[rs0]
sel = np.abs(rss - rs0) <= 5000
p = np.polyfit(rss[sel], inv[sel], 1)
# valley slope from floodplain (non-channel) median elevation
fp = np.array([np.median(xs[r][0][(xs[r][0][:, 0] < xs[r][1]) | (xs[r][0][:, 0] > xs[r][2]), 1]) for r in rss])
sel2 = (rss <= rs0) & (rss >= rs0 - 10000)
pv = np.polyfit(rss[sel2], fp[sel2], 1)
slopes = {"local_invert_pm5km": float(p[0]), "iwai_lower": 0.122e-3, "valley_fp_10km_dn": float(pv[0])}

def area_perim(sta, z, wl):
    # HEC-RAS: vertical walls at the section ends; wetted geometry below wl
    A = Pm = 0.0; Ach = Pch = 0.0
    out = {"L": [0, 0], "C": [0, 0], "R": [0, 0]}
    for a in range(len(sta) - 1):
        x0, x1, z0, z1 = sta[a], sta[a + 1], z[a], z[a + 1]
        d0, d1 = wl - z0, wl - z1
        if d0 <= 0 and d1 <= 0: continue
        dx = x1 - x0
        if d0 > 0 and d1 > 0:
            ar = 0.5 * (d0 + d1) * dx; pr = np.hypot(dx, z1 - z0)
        else:
            f = max(d0, d1) / (abs(d0) + abs(d1)); w = dx * f
            ar = 0.5 * max(d0, d1) * w; pr = np.hypot(w, max(d0, d1))
        xm = 0.5 * (x0 + x1); key = "L" if xm < bl else ("R" if xm > br else "C")
        out[key][0] += ar; out[key][1] += pr
    # end walls
    out["L"][1] += max(wl - z[0], 0); out["R"][1] += max(wl - z[-1], 0)
    return out

sta, z = sec[:, 0], sec[:, 1]
nmap = {"L": 0.06, "C": 0.035, "R": 0.06}
def Q(wl, S):
    o = area_perim(sta, z, wl); q = 0.0
    for k, (A, P) in o.items():
        if A > 0 and P > 0: q += A ** (5 / 3) / P ** (2 / 3) / nmap[k] * np.sqrt(S)
    return q
def wl_for(Qt, S):
    lo, hi = z.min() + 1e-3, z.min() + 60
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        (lo, hi) = (mid, hi) if Q(mid, S) < Qt else (lo, mid)
    return 0.5 * (lo + hi)
res = {"rs": float(rs0), "section_width_m": float(sta.max() - sta.min()), "bank_sta": [bl, br],
       "invert_m": float(z.min()), "bank_top_left_right_m": [float(z[sta < bl].max()), float(z[sta > br].max())],
       "slopes": slopes, "rating": {}}
for name, S in slopes.items():
    if S <= 0: res["rating"][name] = "non-positive slope, skipped"; continue
    base = wl_for(20.0, S)
    res["rating"][name] = {str(q): round(wl_for(q, S) - base, 2) for q in [500, 1000, 2000, 3000, 4000, 6000]}
    res["rating"][name]["base_wl_20cms"] = round(base, 2)
json.dump(res, open(OUT / "normal_depth_screen.json", "w"), indent=1)
print(json.dumps(res, indent=1))
