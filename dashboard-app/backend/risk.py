"""
AHP flood risk per revenue circle = hazard x vulnerability (docs/risk_layer_method.md; built by scripts/198_risk_layer.py).

Long-term risk uses the share of each circle seen flooded by Sentinel-1 in June to September 2016-2026.
Risk on a date uses the mean H6 flood likelihood of the circle on that date instead. Vulnerability is the same in both (Census 2011, published AHP weights).
"""
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException

import susceptibility as susc

DATA = Path(__file__).resolve().parents[2] / "data" / "risk"
CLASSES = ["Very low", "Low", "Moderate", "High", "Very high"]
router = APIRouter(prefix="/api/risk")


@lru_cache(maxsize=1)
def _table():
    f = DATA / "circles.csv"
    if not f.exists():
        raise HTTPException(404, "run scripts/198_risk_layer.py build")
    t = pd.read_csv(f)
    return t, t.risk.quantile([0.2, 0.4, 0.6, 0.8]).values


@lru_cache(maxsize=4)
def _cells(d):
    z = np.load(DATA / f"{d}_circle_grid.npz")
    return z["cid"], list(z["circles"])


def _cls(v, limits):
    return int(np.searchsorted(limits, v, side="left")) + 1  # same rule as the quintiles: a limit belongs to the class below it


def circles(d, date=None):
    """Rows of one district, highest risk first. With a date, hazard and risk are those of that date; the class limits stay the long-term ones."""
    t, limits = _table()
    t = t[t.district == d]
    today, seen = {}, {}
    if date:
        p = susc._h6_map(d, date)
        cid, names = _cells(d)
        ok = (cid >= 0) & ~np.isnan(p)
        n = np.bincount(cid[ok], minlength=len(names))
        today = dict(zip(names, np.bincount(cid[ok], p[ok], minlength=len(names)) / np.maximum(n, 1)))
        scene = susc.DYN / f"labels/{d}/{date}.npz"
        if scene.exists():  # what the satellite saw that day, where it saw at least a fifth of the circle
            lab = np.load(scene)["label"]
            looked = np.bincount(cid[ok & (lab != 255)], minlength=len(names))
            wet = np.bincount(cid[ok & (lab == 1)], minlength=len(names))
            seen = {c: wet[i] / looked[i] for i, c in enumerate(names) if looked[i] >= 0.2 * n[i] and looked[i]}
    out = []
    for r in t.itertuples():
        h = float(today.get(r.circle, r.hazard))
        k, usual = _cls(h * r.vulnerability, limits), _cls(r.risk, limits)
        out.append(dict(circle=r.circle, hazard_pct=round(h * 100, 1), vulnerability=round(r.vulnerability, 2), risk=round(h * r.vulnerability, 4), risk_class=k, label=CLASSES[k - 1],
                        long_term_label=CLASSES[usual - 1], observed_pct=round(float(seen[r.circle]) * 100, 1) if r.circle in seen else None, population_2011=int(r.population), people_per_km2=round(r.pop_density), illiteracy_pct=round(r.illiteracy_pct, 1)))
    return sorted(out, key=lambda x: -x["risk"])


def missed(rows):
    """Circles where the satellite saw far more water than predicted, so the predicted class is too low."""
    return [r["circle"] for r in rows if r["observed_pct"] is not None and r["observed_pct"] >= 5 and r["observed_pct"] >= 2 * r["hazard_pct"]]


@router.get("/{district}")
def district_risk(district: str, date: str | None = None):
    d = susc._d(district)
    if date:
        try:
            date = datetime.strptime(date, "%Y-%m-%d").strftime("%Y-%m-%d")
        except ValueError:
            raise HTTPException(400, "Date must be YYYY-MM-DD.")
    rows = circles(d, date)
    return dict(district=d, date=date, classes=CLASSES, circles=rows, missed=missed(rows))
