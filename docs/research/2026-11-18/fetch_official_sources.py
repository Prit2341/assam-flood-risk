"""Download public district documents and record their provenance."""

import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests


OUT = Path(__file__).resolve().parent
PORTAL = "https://sdrf.assam.gov.in/dfr/download"
DDMP = (
    "https://dlrs.assam.gov.in/sites/default/files/swf_utility_folder/"
    "departments/asdma_revenue_uneecopscloud_com_oid_70/menu/document/sivasagar_2024_25.pdf"
)


def save_pdf(response, filename):
    record = {
        "status": response.status_code,
        "url": response.url,
        "bytes": len(response.content),
        "content_type": response.headers.get("Content-Type"),
    }
    if response.ok and response.content.startswith(b"%PDF-"):
        (OUT / filename).write_bytes(response.content)
        record.update(file=filename, sha256=hashlib.sha256(response.content).hexdigest())
    return record


def fetch_daily(day):
    date = f"2026-07-{day:02d}"
    try:
        with requests.Session() as session:
            page = session.get(PORTAL, params={"type": "flood"}, timeout=15)
            token = re.search(r'name="_token" value="([^"]+)"', page.text)
            if not token:
                return {"date": date, "form_status": page.status_code, "error": "missing form token"}
            response = session.post(
                PORTAL, data={"_token": token[1], "type": "flood", "date": date}, timeout=24
            )
            return {"date": date, **save_pdf(response, f"asdma_daily_flood_{date}.pdf")}
    except requests.RequestException as exc:
        return {"date": date, "error": str(exc)}


def main():
    try:
        ddmp = save_pdf(requests.get(DDMP, timeout=25), "sivasagar_ddmp_2024_25.pdf")
    except requests.RequestException as exc:
        ddmp = {"error": str(exc)}
    with ThreadPoolExecutor(max_workers=3) as pool:
        reports = list(pool.map(fetch_daily, [12, 13, 17, 18, 19, 21, 23, 24]))
    manifest = json.dumps({"ddmp": ddmp, "daily": reports}, indent=2)
    (OUT / "downloads.json").write_text(manifest, encoding="utf-8")
    print(manifest)


if __name__ == "__main__":
    main()
