"""ASDMA daily flood reports (public PDFs, copies in the Internet Archive plus the 2026 ones already in docs/research) and the affected population per revenue circle in them.
  python scripts/197_pull_asdma_reports.py [--parse = no download]   -> data/asdma/reports/*.pdf, data/asdma/affected_by_circle.csv"""
from pathlib import Path
import re, sys, time, httpx, pandas as pd, fitz
ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "data/asdma/reports"; OUT.mkdir(parents=True, exist_ok=True)
DIST = {"Sivasagar": "Sivasagar", "Sibsagar": "Sivasagar", "Nagaon": "Nagaon", "Morigaon": "Morigaon", "Marigaon": "Morigaon", "Karimganj": "Karimganj", "Sribhumi": "Karimganj"}
fitz.TOOLS.mupdf_display_errors(False)

def listing():
    """Archived copies {day: url}; asdma.gov.in itself did not answer on 22 Dec 2026."""
    f = OUT.parent / "archive_listing.txt"; out = {}   # 2015-2020 reports are scans without text
    if not f.exists():
        r = httpx.get("https://web.archive.org/cdx/search/cdx", timeout=60, params=dict(url="asdma.gov.in/pdf/flood_report/", matchType="prefix", filter="statuscode:200", fl="timestamp,original", collapse="urlkey")); r.raise_for_status(); f.write_text(r.text)
    for ts, u in (l.split(" ", 1) for l in f.read_text().splitlines()):
        m = re.search(r"(\d{2})\.(\d{2})\.(20\d{2})", u)
        if m and m[3] >= "2021": out[f"{m[3]}-{m[2]}-{m[1]}"] = f"https://web.archive.org/web/{ts}id_/{u}"
    return out

def get(job):
    day, u = job; f = OUT / f"{day}.pdf"
    if f.exists(): return day, "kept"
    try: r = httpx.get(u, timeout=45, follow_redirects=True)
    except httpx.HTTPError as e: return day, type(e).__name__
    if r.status_code == 200 and r.content[:4] == b"%PDF": f.write_bytes(r.content); return day, "ok"
    return day, str(r.status_code)

def circles(text):
    """[(circle, people affected)] and whether they add up to the state total the report prints. Three layouts: up to 17 May 2022, the rest of 2022, 2023 onwards."""
    t = re.sub(r"\s+", " ", text)
    t = re.sub(r"\s+", " ", re.sub(r"=== PAGE \d+ ===|DRIMS Assam Disaster Reporting and Information Management System", " ", t))
    out = []
    new = r"(\d+) (?:\d+(?:\.\d+)?) ((?:\([^()|]+\| ?Population ?Affected ?: ?\d+ ?\|[^()|]*\)[, ]*)+)"
    old = r"(\d+) ((?:\( [^()|]+ \| \d+ \)[, ]*)+)\d+\.\d+ \("
    m = re.search(r"Populatio ?n And Crop", t)
    if not m: return out, None
    sec = t[m.start():]
    is_new = "Population Affected:" in sec or re.search(r"Population ?Affected ?:", sec)
    for total, body in re.findall(new if is_new else old, sec):
        c = [(re.sub(r"\s+", " ", n).strip(), int(v)) for n, v in re.findall(r"\(([^()|]+)\| ?Population ?Affected ?: ?(\d+)" if is_new else r"\(([^()|]+)\| (\d+) \)", body)]
        if sum(v for _, v in c) != int(total): return out, False
        out += c
    n = str(sum(v for _, v in out)); total = re.findall(r"\bTotal ([\d. ]{9,})", sec)[:1]
    if not is_new and not (out and total and n in total[0].replace(" ", "")):   # rows broken over pages: people are whole numbers, crop areas have decimals
        i = sec.find(" Total " + total[0]) if total else -1
        out = [(re.sub(r"\s+", " ", a).strip(), int(v)) for a, v in re.findall(r"\( ?([^()|]+?) ?\| ?(\d+) ?\)", sec[:i])] if i > 0 else []
    if not out:
        for body in re.findall(r"Population Details ((?:\( [^()|]+ \| \d+ \)[, ]*)+)", sec): out += [(n.strip(), int(v)) for n, v in re.findall(r"\(([^()|]+)\| (\d+) \)", body)]
    n = str(sum(v for _, v in out))   # the printed total row can have its numbers broken by line wraps, so compare without spaces
    return out, any(n in x.replace(" ", "") for x in re.findall(r"\bTotal ([\d. ]{9,})", sec)[:1])

if __name__ == "__main__":
    got, refused = [], 0
    for job in [] if "--parse" in sys.argv else sorted(listing().items(), reverse=True):   # one at a time with pauses: the archive refuses faster clients
        got.append(get(job))
        if got[-1][1] != "kept": print(*got[-1], flush=True); time.sleep(5)
        if got[-1][1] not in ("kept", "ok", "404"): refused += 1; time.sleep(45)
        if refused >= 6: print("stopped: the archive keeps refusing; run again later"); break
    got = pd.DataFrame(got, columns=["day", "status"])
    print(got.groupby([got.day.str[:4], "status"]).size().to_string(), flush=True)
    local = {p.stem[-10:]: p for p in (ROOT / "docs/research").rglob("asdma_daily_flood_*.pdf")}; files = {**{p.stem: p for p in OUT.glob("*.pdf")}, **local}
    rows, chk = [], []
    for day, p in sorted(files.items()):
        with fitz.open(p) as doc: c, ok = circles(" ".join(x.get_text() for x in doc))
        chk.append((day, {None: "no figures", True: "used", False: "does not add up"}[ok]))
        if ok: rows += [(day, a, v) for a, v in c]   # only reports whose circles add up to the printed state total
    C = pd.DataFrame(chk, columns=["date", "status"]); C.to_csv(ROOT / "data/asdma/reports_status.csv", index=False); pd.DataFrame(rows, columns=["date", "circle", "affected"]).to_csv(ROOT / "data/asdma/affected_by_circle.csv", index=False)
    print(C.groupby([C.date.str[:4], "status"]).size().to_string()); print("not usable since 2021:", C[(C.status != "used") & (C.date > "2021")].values.tolist())
