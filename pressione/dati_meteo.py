import csv
from datetime import datetime, timedelta, timezone
import io
import os
from pathlib import Path
import re

import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.util import add_cyclic_point
import matplotlib

matplotlib.use("Agg")
import matplotlib.path as mpath
import matplotlib.pyplot as plt
import numpy as np
import requests
from scipy.interpolate import griddata
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter

TIMEOUT = 25
HEADERS = {"User-Agent": "SynopticPressureMapper/2.2"}
OUT_DIR = Path(__file__).resolve().parent

OGIMET_SYNOP_URL = "https://ogimet.com" + "/cgi-bin/getsynop"
OGIMET_BUOY_URL = "https://ogimet.com" + "/cgi-bin/getbuoy"
AWC_METAR_URL = "https://aviationweather.gov" + "/api/data/metar"


def decode_wmo_slp(raw_report: str) -> float | None:
    """Estrae la pressione al livello del mare dal gruppo WMO 4PPPP."""
    for token in raw_report.split():
        if re.fullmatch(r"4\d{4}", token) and token != "4////":
            val = int(token[1:]) / 10.0
            pressure = 1000.0 + val if val < 500.0 else 900.0 + val
            if 870.0 <= pressure <= 1085.0:
                return pressure
    return None


def decode_wmo_wind(raw_report: str) -> tuple[float | None, float | None]:
    """Estrae direzione (gradi da Nord) e intensità (nodi) dal gruppo WMO Nddff."""
    tokens = raw_report.split()
    in_ms = False
    start_idx = 0

    for i, tok in enumerate(tokens):
        if re.fullmatch(r"[0-4/][0-7/][0-9/]{3}", tok) and tok[0] != "/":
            if tok[1] in "01234":
                in_ms = tok[1] in ("3", "4")
                start_idx = i + 1
                break

    for j in range(start_idx, min(start_idx + 3, len(tokens))):
        tok = tokens[j]
        if re.fullmatch(r"[0-9/]\d{4}", tok):
            dd = int(tok[1:3])
            ff = int(tok[3:5])
            if ff == 99 and j + 1 < len(tokens) and re.fullmatch(r"00\d{3}", tokens[j + 1]):
                ff = int(tokens[j + 1][2:])
            if dd == 0 and ff == 0:
                return 0.0, 0.0
            if 1 <= dd <= 36 and ff <= 180:
                wspd = ff * 1.94384 if in_ms else float(ff)
                return float(dd * 10), wspd
    return None, None


def fetch_ogimet_synop(
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
    ship: bool = False,
) -> list[dict]:
    now = datetime.now(timezone.utc)
    params = {
        "begin": (now - timedelta(hours=3)).strftime("%Y%m%d%H%M"),
        "end": now.strftime("%Y%m%d%H%M"),
        "lat": f"[{lat_min},{lat_max}]",
        "lon": f"[{lon_min},{lon_max}]",
        "geo": "yes",
        "header": "yes",
    }
    if ship:
        params["ship"] = "yes"

    label = "SHIP" if ship else "SYNOP"
    records = []
    try:
        resp = requests.get(OGIMET_SYNOP_URL, params=params, headers=HEADERS, timeout=TIMEOUT)
        resp.raise_for_status()
        text = resp.text.strip()
        if not text or text.startswith("<"):
            return records
    except Exception as exc:
        print(f"[{label}] Avviso download: {exc}")
        return records

    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line.startswith("STATION"):
            continue
        parts = line.split(",")
        if len(parts) < 9:
            continue
        try:
            lat = float(parts[1])
            lon = float(parts[2])
            raw = ",".join(parts[8:])
        except ValueError:
            continue
        slp = decode_wmo_slp(raw)
        if slp is not None:
            wdir, wspd = decode_wmo_wind(raw)
            records.append(
                {
                    "lat": lat,
                    "lon": lon,
                    "slp": slp,
                    "wdir": wdir,
                    "wspd": wspd,
                    "source": label,
                }
            )
    return records


def fetch_ogimet_buoys(
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
) -> list[dict]:
    now = datetime.now(timezone.utc)
    params = {
        "begin": (now - timedelta(hours=3)).strftime("%Y%m%d%H%M"),
        "end": now.strftime("%Y%m%d%H%M"),
        "lat": f"[{lat_min},{lat_max}]",
        "lon": f"[{lon_min},{lon_max}]",
        "header": "yes",
        "lang": "en",
    }
    records = []
    try:
        resp = requests.get(OGIMET_BUOY_URL, params=params, headers=HEADERS, timeout=TIMEOUT)
        resp.raise_for_status()
        reader = csv.DictReader(io.StringIO(resp.text))
    except Exception as exc:
        print(f"[BUOY] Avviso download: {exc}")
        return records

    for row in reader:
        try:
            lat = float(row["LATITUDE"])
            lon = float(row["LONGITUDE"])
            raw = row.get("REPORT") or ""
        except (KeyError, TypeError, ValueError):
            continue
        slp = decode_wmo_slp(raw)
        if slp is not None:
            wdir, wspd = decode_wmo_wind(raw)
            records.append(
                {
                    "lat": lat,
                    "lon": lon,
                    "slp": slp,
                    "wdir": wdir,
                    "wspd": wspd,
                    "source": "BUOY",
                }
            )
    return records


def fetch_metar_tile(lat_min: float, lon_min: float, lat_max: float, lon_max: float) -> list[dict]:
    params = {
        "bbox": f"{lat_min},{lon_min},{lat_max},{lon_max}",
        "format": "json",
        "hours": 2,
    }
    records = []
    try:
        resp = requests.get(AWC_METAR_URL, params=params, headers=HEADERS, timeout=TIMEOUT)
        resp.raise_for_status()
        data = resp.json()
    except Exception as exc:
        print(f"[METAR] Avviso riquadro ({lat_min},{lon_min},{lat_max},{lon_max}): {exc}")
        return records

    if not isinstance(data, list):
        return records

    for obs in data:
        lat = obs.get("lat")
        lon = obs.get("lon")
        slp = obs.get("slp") if obs.get("slp") is not None else obs.get("altim")
        if lat is None or lon is None or slp is None:
            continue
        try:
            p = float(slp)
        except (TypeError, ValueError):
            continue
        if not (870.0 <= p <= 1085.0):
            continue

        wdir, wspd = None, None
        raw_dir = obs.get("wdir")
        raw_spd = obs.get("wspd")
        if raw_dir not in (None, "VRB") and raw_spd is not None:
            try:
                wdir = float(raw_dir)
                wspd = float(raw_spd)
            except (TypeError, ValueError):
                wdir, wspd = None, None

        records.append(
            {
                "lat": float(lat),
                "lon": float(lon),
                "slp": p,
                "wdir": wdir,
                "wspd": wspd,
                "source": "METAR",
            }
        )
    return records


def collect_observations(cfg: dict) -> tuple[list[dict], dict[str, int]]:
    lat_min, lat_max = cfg["data_lat"]
    lon_min, lon_max = cfg["data_lon"]

    combined: list[dict] = []
    combined.extend(fetch_ogimet_synop(lat_min, lat_max, lon_min, lon_max, ship=False))
    combined.extend(fetch_ogimet_buoys(lat_min, lat_max, lon_min, lon_max))
    combined.extend(fetch_ogimet_synop(lat_min, lat_max, lon_min, lon_max, ship=True))

    step = cfg["tile_step"]
    lat = lat_min
    while lat < lat_max:
        next_lat = min(lat + step, lat_max)
        lon = lon_min
        while lon < lon_max:
            next_lon = min(lon + step, lon_max)
            combined.extend(fetch_metar_tile(lat, lon, next_lat, next_lon))
            lon = next_lon
        lat = next_lat

    dedup: dict[tuple[int, int], dict] = {}
    counts = {"SYNOP": 0, "BUOY": 0, "SHIP": 0, "METAR": 0}
    for rec in combined:
        key = (round(rec["lat"] * 10), round(rec["lon"] * 10))
        if key not in dedup:
            dedup[key] = rec
            counts[rec["source"]] += 1

    return list(dedup.values()), counts


def build_projection(kind: str):
    if kind == "north_polar":
        return ccrs.NorthPolarStereo(central_longitude=0.0)
    if kind == "lambert":
        return ccrs.LambertConformal(central_longitude=-12.0, central_latitude=50.0)
    return ccrs.PlateCarree()


def set_circular_boundary(ax) -> None:
    theta = np.linspace(0, 2 * np.pi, 180)
    verts = np.vstack([np.sin(theta), np.cos(theta)]).T
    ax.set_boundary(mpath.Path(verts * 0.5 + 0.5), transform=ax.transAxes)


def interpolate_pressure(obs: list[dict], cfg: dict):
    lons = np.array([o["lon"] for o in obs], dtype=float)
    lats = np.array([o["lat"] for o in obs], dtype=float)
    vals = np.array([o["slp"] for o in obs], dtype=float)

    lat_min, lat_max = cfg["data_lat"]
    lon_min, lon_max = cfg["data_lon"]
    step = cfg["grid_res"]

    if cfg["projection"] == "north_polar":
        grid_lon = np.arange(-180.0, 180.0, step)
    else:
        grid_lon = np.arange(lon_min, lon_max + step, step)
    grid_lat = np.arange(lat_min, lat_max + step, step)
    glon, glat = np.meshgrid(grid_lon, grid_lat)

    field = griddata((lons, lats), vals, (glon, glat), method="linear")
    nearest = griddata((lons, lats), vals, (glon, glat), method="nearest")
    field = np.where(np.isnan(field), nearest, field)

    wrap_mode = "wrap" if cfg["projection"] == "north_polar" else "nearest"
    smooth = gaussian_filter(field, sigma=cfg["smooth_sigma"], mode=("nearest", wrap_mode))

    if cfg["projection"] == "north_polar":
        smooth, grid_lon_cyc = add_cyclic_point(smooth, coord=grid_lon)
        glon, glat = np.meshgrid(grid_lon_cyc, grid_lat)

    return glon, glat, smooth


def find_pressure_centers(glon, glat, field, cfg: dict):
    win = cfg["extrema_window"]
    extent_lon_min, extent_lon_max, extent_lat_min, extent_lat_max = cfg["extent"]

    local_max = (field == maximum_filter(field, size=win)) & (






