"""Download and read the benchmark light curves (NASA Kepler, MAST archive)."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

from exoplanet_swarm.lightcurve import LightCurve

HERE = Path(__file__).resolve().parent
STARS = HERE / "stars.csv"
CACHE = HERE / "lightcurves"
BASE = "https://archive.stsci.edu/missions/kepler/lightcurves"
# File time stamp of each quarter's 29.4 minute light curves.
STAMPS = {
    3: "2009350155506", 4: "2010078095331", 5: "2010174085026",
    6: "2010265121752", 7: "2010355172524", 8: "2011073133259",
}
WAITS = (15, 45)  # seconds
BUSY = (429, 502, 503, 504)
PAUSE_BETWEEN_FILES = 0.5


def read_stars(split: str | None = None) -> list[dict]:
    with open(STARS, newline="") as f:
        return [r for r in csv.DictReader(f) if split in (None, r["split"])]


def file_name(kepid: str, quarter: int) -> str:
    return f"kplr{int(kepid):09d}-{STAMPS[quarter]}_llc.fits"


def file_url(kepid: str, quarter: int) -> str:
    kic = f"{int(kepid):09d}"
    return f"{BASE}/{kic[:4]}/{kic}/{file_name(kepid, quarter)}"


class ArchiveBusy(Exception):
    """The archive keeps refusing. End this batch and leave it alone for a while."""


def patiently(url: str, get=None, wait=time.sleep) -> bytes | None:
    """Fetch. When the archive is busy or the line drops, wait and try again, twice."""
    get = get or fetch
    for pause in WAITS:
        try:
            return get(url)
        except urllib.error.HTTPError as e:
            if e.code not in BUSY:
                raise
            after = e.headers.get("Retry-After", "") if e.headers else ""
            if after.isdigit() and int(after) > pause:
                raise ArchiveBusy(f"asked us to wait {after} seconds") from e
        except OSError:  # dropped connection, timeout or part of a file
            pass
        wait(pause)
    try:
        return get(url)
    except urllib.error.HTTPError as e:
        if e.code not in BUSY:
            raise
        raise ArchiveBusy(f"still busy after {len(WAITS)} retries ({e.code})") from e
    except OSError as e:
        raise ArchiveBusy(f"still failing after {len(WAITS)} retries ({e})") from e


def fetch(url: str) -> bytes | None:
    """The file, or None if the archive does not have it."""
    try:
        with urllib.request.urlopen(url, timeout=60) as reply:
            body = reply.read()
            expected = reply.headers.get("Content-Length")
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise
    if expected and len(body) != int(expected):
        raise OSError(f"incomplete download: {url}")
    if not body.startswith(b"SIMPLE"):
        raise OSError(f"not a FITS file: {url}")
    return body


def download(stars: list[dict], cache: Path, max_files: int, max_mb: float, get=patiently,
             pause: float = PAUSE_BETWEEN_FILES, max_minutes: float = 7,
             clock=time.monotonic) -> dict:
    """Fetch files not already cached, until a limit is reached. Run again to carry on."""
    started, stopped = clock(), None
    cache.mkdir(parents=True, exist_ok=True)
    missing_path = cache / "missing.json"
    missing = set(json.loads(missing_path.read_text())) if missing_path.exists() else set()
    size = sum(p.stat().st_size for p in cache.glob("*.fits"))
    fetched = waiting = 0
    for star in stars:
        for quarter in STAMPS:
            name = file_name(star["kepid"], quarter)
            path = cache / name
            if path.exists() or name in missing:
                continue
            if fetched >= max_files:
                stopped = stopped or "file limit"
            elif size >= max_mb * 1e6:
                stopped = stopped or "size limit"
            elif clock() - started >= max_minutes * 60:
                stopped = stopped or "time limit"
            if stopped:
                waiting += 1
                continue
            try:
                body = get(file_url(star["kepid"], quarter))
            except ArchiveBusy as e:
                stopped = f"archive busy: {e}"
                waiting += 1
                continue
            fetched += 1
            if body is None:
                missing.add(name)
                missing_path.write_text(json.dumps(sorted(missing), indent=1))
                continue
            part = path.with_suffix(".part")
            part.write_bytes(body)
            part.replace(path)
            size += len(body)
            time.sleep(pause)
    return {"fetched": fetched, "still_to_fetch": waiting, "not_in_archive": len(missing),
            "cache_mb": round(size / 1e6, 1), "stopped_by": stopped}


def cache_hash(stars: list[dict], cache: Path = CACHE) -> str:
    """One fingerprint for every downloaded file behind a result."""
    digest = hashlib.sha256()
    for star in stars:
        for quarter in STAMPS:
            path = cache / file_name(star["kepid"], quarter)
            digest.update(path.name.encode())
            digest.update(path.read_bytes() if path.exists() else b"missing")
    return digest.hexdigest()


def read_star(kepid: str, cache: Path = CACHE) -> LightCurve:
    from astropy.io import fits

    parts = []
    for quarter in STAMPS:
        path = cache / file_name(kepid, quarter)
        if not path.exists():
            continue
        with fits.open(path) as f:
            if f[0].header["KEPLERID"] != int(kepid) or f[0].header["QUARTER"] != quarter:
                raise ValueError(f"{path.name} holds a different star or quarter")
            table = f[1].data
            good = (table["SAP_QUALITY"] == 0) & np.isfinite(table["PDCSAP_FLUX"])
            good &= np.isfinite(table["TIME"])
            t = np.asarray(table["TIME"][good], dtype=float)
            parts.append((t, np.asarray(table["PDCSAP_FLUX"][good], float),
                          np.full(len(t), quarter)))
    if not parts:
        raise FileNotFoundError(f"no cached light curves for {kepid}")
    return LightCurve(*(np.concatenate(x) for x in zip(*parts)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-files", type=int, default=30, help="files to fetch this time")
    parser.add_argument("--max-minutes", type=float, default=7, help="stop after this long")
    parser.add_argument("--max-mb", type=float, default=400, help="stop when the cache is this big")
    args = parser.parse_args()
    report = download(read_stars(), CACHE, args.max_files, args.max_mb,
                      max_minutes=args.max_minutes)
    print(report)
    if report["still_to_fetch"]:
        raise SystemExit("not finished: run the same command again to carry on")
