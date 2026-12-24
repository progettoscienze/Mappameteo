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
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from PIL import Image

SITE_TEXT = "www.progettoscienze.com"
LOGO_URL = "https://wp.com"

import numpy as np
import requests
from scipy.interpolate import griddata
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter

TIMEOUT = 25
HEADERS = {"User-Agent": "SynopticPressureMapper/2.4"}
OUT_DIR = Path(__file__).resolve().parent

OGIMET_SYNOP_URL = "https://ogimet.com" + "/cgi-bin/getsynop"
OGIMET_BUOY_URL = "https://ogimet.com" + "/cgi-bin/getbuoy"
AWC_METAR_URL = "https://aviationweather.gov" + "/api/data/metar"


def decode_wmo_slp(raw_report):
    for token in raw_report.split():
        if re.fullmatch(r"4\d{4}", token) and token != "4////":
            val = int(token[1:]) / 10.0
            pressure = 1000.0 + val if val < 500.0 else 900.0 + val
            if 870.0 <= pressure <= 1085.0:
                return pressure
    return None


def decode_wmo_wind(raw_report):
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


def fetch_ogimet_synop(lat_min, lat_max, lon_min, lon_max, ship=False):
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
        print(f"[{label}] Avviso: {exc}")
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
            records.append({"lat": lat, "lon": lon, "slp": slp, "wdir": wdir, "wspd": wspd, "source": label})
    return records


def fetch_ogimet_buoys(lat_min, lat_max, lon_min, lon_max):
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
        print(f"[BUOY] Avviso: {exc}")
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
            records.append({"lat": lat, "lon": lon, "slp": slp, "wdir": wdir, "wspd": wspd, "source": "BUOY"})
    return records


def fetch_metar_tile(lat_min, lon_min, lat_max, lon_max):
    params = {"bbox": f"{lat_min},{lon_min},{lat_max},{lon_max}", "format": "json", "hours": 2}
    records = []
    try:
        resp = requests.get(AWC_METAR_URL, params=params, headers=HEADERS, timeout=TIMEOUT)
        resp.raise_for_status()
        data = resp.json()
    except Exception as exc:
        print(f"[METAR] Avviso: {exc}")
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
        records.append({"lat": float(lat), "lon": float(lon), "slp": p, "wdir": wdir, "wspd": wspd, "source": "METAR"})
    return records
def collect_observations(cfg):
    lat_min, lat_max = cfg["data_lat"]
    lon_min, lon_max = cfg["data_lon"]
    combined = []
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
    dedup = {}
    counts = {"SYNOP": 0, "BUOY": 0, "SHIP": 0, "METAR": 0}
    for rec in combined:
        key = (round(rec["lat"] * 10), round(rec["lon"] * 10))
        if key not in dedup:
            dedup[key] = rec
            counts[rec["source"]] += 1
    return list(dedup.values()), counts


def build_projection(kind):
    if kind == "north_polar":
        return ccrs.NorthPolarStereo(central_longitude=0.0)
    if kind == "lambert":
        return ccrs.LambertConformal(central_longitude=-12.0, central_latitude=50.0)
    return ccrs.PlateCarree()


def set_circular_boundary(ax):
    theta = np.linspace(0, 2 * np.pi, 180)
    verts = np.vstack([np.sin(theta), np.cos(theta)]).T
    ax.set_boundary(mpath.Path(verts * 0.5 + 0.5), transform=ax.transAxes)


def interpolate_pressure(obs, cfg):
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


def find_pressure_centers(glon, glat, field, cfg):
    win = max(int(cfg["extrema_window"]), 21)
    prom = max(float(cfg["min_prominence"]), 3.5)
    min_dist = float(cfg.get("min_center_dist_deg", 10.0))
    max_per_type = int(cfg.get("max_centers_per_type", 4))
    ex_lon_min, ex_lon_max, ex_lat_min, ex_lat_max = cfg["extent"]

    bg = gaussian_filter(field, sigma=win * 0.75)
    local_max = (field == maximum_filter(field, size=win)) & (field - bg >= prom)
    local_min = (field == minimum_filter(field, size=win)) & (bg - field >= prom)

    centers = []
        for label, mask, color, reverse in (
        ("A", local_max, "#b91c1c", True),
        ("B", local_min, "#1d4ed8", False),
    ):
        rows, cols = np.where(mask)
        candidates = []
        for r, c in zip(rows, cols):
            lon = float(glon[r, c])
            lat = float(glat[r, c])
            if lon > 180.0:
                continue
            if not (ex_lon_min <= lon <= ex_lon_max and ex_lat_min <= lat <= ex_lat_max):
                continue
            if lat > ex_lat_max - 2.0 or lat < ex_lat_min + 2.0:
                continue
            candidates.append((lon, lat, float(field[r, c])))

        # Tiene prima i massimi più alti e i minimi più profondi
        candidates.sort(key=lambda item: item[2], reverse=reverse)
        kept = []
        for lon, lat, val in candidates:
            if any(np.hypot(lon - klon, lat - klat) < min_dist for klon, klat, _ in kept):
                continue
            kept.append((lon, lat, val))
            centers.append((label, lon, lat, val, color))
            if len(kept) >= max_per_type:
                break
    return centers



def thin_wind_stations(obs, cfg):
    priority = {"SYNOP": 0, "BUOY": 1, "SHIP": 2, "METAR": 3}
    ex_lon_min, ex_lon_max, ex_lat_min, ex_lat_max = cfg["extent"]
    spacing = cfg["barb_spacing_deg"]
    candidates = [
        o for o in obs
        if o.get("wdir") is not None
        and o.get("wspd") is not None
        and o["wspd"] >= 2.0
        and ex_lon_min <= o["lon"] <= ex_lon_max
        and ex_lat_min <= o["lat"] <= ex_lat_max
    ]
    candidates.sort(key=lambda o: (priority.get(o["source"], 9), -o["wspd"]))
    occupied = set()
    lons, lats, u_vals, v_vals = [], [], [], []
    for st in candidates:
        cos_lat = max(np.cos(np.deg2rad(st["lat"])), 0.25)
        lon_step = spacing / cos_lat
        cell = (int(np.floor(st["lat"] / spacing)), int(np.floor(st["lon"] / lon_step)))
        if cell in occupied:
            continue
        occupied.add(cell)
        rad = np.deg2rad(st["wdir"])
        lons.append(st["lon"])
        lats.append(st["lat"])
        u_vals.append(-st["wspd"] * np.sin(rad))
        v_vals.append(-st["wspd"] * np.cos(rad))
    return np.array(lons), np.array(lats), np.array(u_vals), np.array(v_vals)


def load_site_logo():
    try:
        resp = requests.get(LOGO_URL, headers=HEADERS, timeout=10)
        resp.raise_for_status()
        return Image.open(io.BytesIO(resp.content)).convert("RGBA")
    except Exception as exc:
        print(f"[LOGO] Avviso download: {exc}")
        return None


def isobar_color(level):
    if level <= 1012:
        return "#1d4ed8"
    if level >= 1020:
        return "#b91c1c"
    return "#334155"


def render_map(cfg):
    obs, counts = collect_observations(cfg)
    if len(obs) < 15:
        raise RuntimeError(f"Osservazioni insufficienti: {len(obs)}")

    glon, glat, mslp = interpolate_pressure(obs, cfg)
    centers = find_pressure_centers(glon, glat, mslp, cfg)

    proj = build_projection(cfg["projection"])
    fig = plt.figure(figsize=(11, 9.5), dpi=160, facecolor="#ffffff")
    ax = fig.add_subplot(1, 1, 1, projection=proj)
    ax.set_facecolor("#ffffff")

    if cfg["projection"] == "north_polar":
        ax.set_extent([-179.99, 179.99, 0, 90], crs=ccrs.PlateCarree())
        set_circular_boundary(ax)
    else:
        ax.set_extent(cfg["extent"], crs=ccrs.PlateCarree())

    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#eceff3", zorder=0)
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#ffffff", zorder=0)
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.75, edgecolor="#64748b", zorder=1)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.45, edgecolor="#94a3b8", zorder=1)

    is_polar = cfg["projection"] == "north_polar"
    gl = ax.gridlines(
        draw_labels=(not is_polar),
        linewidth=0.35,
        color="#cbd5e1",
        linestyle="--",
        zorder=1,
    )
    if not is_polar:
        gl.top_labels = False
        gl.right_labels = False
        gl.xlabel_style = {"size": 8, "color": "#475569"}
        gl.ylabel_style = {"size": 8, "color": "#475569"}

    p_step = cfg["isobar_step"]
    major_step = cfg["major_step"]
    p_min = int(np.floor(np.nanmin(mslp) / p_step) * p_step)
    p_max = int(np.ceil(np.nanmax(mslp) / p_step) * p_step)
    all_levels = np.arange(p_min, p_max + p_step, p_step)
    major_levels = [int(lvl) for lvl in all_levels if int(lvl) % major_step == 0]
    minor_levels = [int(lvl) for lvl in all_levels if int(lvl) % major_step != 0]

    if minor_levels:
        ax.contour(
            glon,
            glat,
            mslp,
            levels=minor_levels,
            colors=[isobar_color(lvl) for lvl in minor_levels],
            linewidths=0.75,
            alpha=0.65,
            transform=ccrs.PlateCarree(),
            zorder=3,
        )

    major_cs = ax.contour(
        glon,
        glat,
        mslp,
        levels=major_levels,
        colors=[isobar_color(lvl) for lvl in major_levels],
        linewidths=1.45,
        transform=ccrs.PlateCarree(),
        zorder=4,
    )
    ax.clabel(major_cs, fmt="%d", fontsize=8.5, inline=True, inline_spacing=4)

    blon, blat, bu, bv = thin_wind_stations(obs, cfg)
    if len(blon) > 0:
        ax.barbs(
            blon,
            blat,
            bu,
            bv,
            length=cfg["barb_length"],
            linewidth=0.7,
            barbcolor="#111827",
            flagcolor="#111827",
            sizes={"emptybarb": 0.08, "spacing": 0.16, "height": 0.45},
            transform=ccrs.PlateCarree(),
            zorder=5,
        )

    for label, lon, lat, pressure, color in centers:
        ax.text(
            lon,
            lat + cfg["label_lat_offset"],
            label,
            color=color,
            fontsize=15,
            fontweight="bold",
            ha="center",
            va="center",
            bbox={"boxstyle": "circle,pad=0.16", "facecolor": "white", "alpha": 0.94, "edgecolor": color, "linewidth": 1.2},
            transform=ccrs.PlateCarree(),
            zorder=6,
        )
        ax.text(
            lon,
            lat - cfg["label_val_offset"],
            f"{pressure:.0f} hPa",
            color=color,
            fontsize=8.5,
            fontweight="bold",
            ha="center",
            va="center",
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "alpha": 0.94, "edgecolor": "none"},
            transform=ccrs.PlateCarree(),
            zorder=6,
        )

    logo = load_site_logo()
    if logo is not None:
        imagebox = OffsetImage(logo, zoom=0.11)
        ab = AnnotationBbox(
            imagebox,
            (0.97, 0.97),
            xycoords="axes fraction",
            box_alignment=(1.0, 1.0),
            frameon=True,
            bboxprops={"facecolor": "white", "edgecolor": "#cbd5e1", "alpha": 0.92, "pad": 2.5},
            zorder=7,
        )
        ax.add_artist(ab)

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    subtitle = (
        f"Aggiornamento: {now_utc} | SYNOP: {counts['SYNOP']} · "
        f"METAR: {counts['METAR']} · Boe: {counts['BUOY']} · Navi: {counts['SHIP']}"
    )
    ax.set_title(f"{cfg['title']}\n{subtitle}", fontsize=11.5, fontweight="bold", pad=12, color="#0f172a")

    fig.text(
        0.5,
        0.015,
        f"Isobare: blu ≤ 1012 hPa · grigio 1014–1018 hPa · rosso ≥ 1020 hPa  |  Vento in nodi  |  {SITE_TEXT}",
        ha="center",
        va="bottom",
        fontsize=8.5,
        color="#334155",
    )

    target = OUT_DIR / cfg["output"]
    tmp = OUT_DIR / f".{cfg['output']}.tmp.png"
    fig.savefig(tmp, bbox_inches="tight", pad_inches=0.25, facecolor="#ffffff")
    plt.close(fig)
    os.replace(tmp, target)
    print(f"Salvata {target} | {counts} | {len(blon)} barbe | {len(centers)} centri H/L")









