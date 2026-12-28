"""Download the published labels: NASA Exoplanet Archive, KOI cumulative table.

The copy in this folder was fetched on 2026-12-28 (UTC) with this exact query.
Running this again may give different labels, because the archive updates them.
"""
import sys
import urllib.parse
import urllib.request

URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
QUERY = (
    "select kepid,kepoi_name,koi_disposition,koi_quarters,koi_period,koi_depth,"
    "koi_model_snr,koi_kepmag from cumulative order by kepoi_name"
)

if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python benchmark/koi_query.py OUTPUT.csv")
    query = urllib.parse.urlencode({"query": QUERY, "format": "csv"})
    with urllib.request.urlopen(f"{URL}?{query}", timeout=120) as reply:
        body = reply.read()
    if not body.startswith(b"kepid,"):
        sys.exit("the archive did not return the table: " + body[:300].decode(errors="replace"))
    with open(sys.argv[1], "wb") as f:
        f.write(body)
