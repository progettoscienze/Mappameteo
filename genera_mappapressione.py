from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import griddata
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter
import schedule

from fetch_pressure import collect_observations

OUT_DIR = Path("web")
OUT_DIR.mkdir(exist_ok=True)

REGIONS = {
    "emisfero_nord": {
        "title": "Emisfero Nord — Pressione al livello del mare (SYNOP, METAR, Boe, Navi)",
        "output": "mappa_emisfero_nord.png",
        "projection": "north_polar",
        "extent": [-180, 180, 20, 90],
        "data_lat": (15, 90),
        "data_lon": (-180, 180),
        "tile_step": 60,
        "grid_res": 1.0,
        "isobar_step": 4,
        "smooth_sigma": 2.2,
        "extrema_window": 17,
        "min_prominence": 2.5,
    },
    "europa": {
        "title": "Europa — Pressione al livello del mare (SYNOP, METAR, Boe, Navi)",
        "output": "mappa_europa.png",
        "projection": "lambert",
        "extent": [-15, 42, 34, 71],
        "data_lat": (28, 76),
        "data_lon": (-25, 52),
        "tile_step": 25,
        "grid_res": 0.35,
        "isobar_step": 4,
        "smooth_sigma": 2.0,
        "extrema_window": 15,
        "min_prominence": 2.0,
    },
    "italia": {
        "title": "Italia — Pressione al livello del mare (SYNOP, METAR, Boe, Navi)",
        "output": "mappa_italia.png",
        "projection": "plate_carree",
        "extent": [5.5, 19.5, 35.5, 47.8],
        "data_lat": (32, 51),
        "data_lon": (1, 24),
        "tile_step": 12,
        "grid_res": 0.12,
        "isobar_step": 2,
        "smooth_sigma": 2.4,
        "extrema_window": 15,
        "min_prominence": 1.2,
    },
}


def build_projection(kind: str):
    if kind == "north_polar":
        return ccrs.NorthPolarStereo(central_longitude=10.0)
    if kind == "lambert":
        return ccrs.LambertConformal(central_longitude=12.0, central_latitude=52.0)
    return ccrs.PlateCarree()


def interpolate_pressure(obs: list[dict], cfg: dict):
    lons = np.array([o["lon"] for o in obs], dtype=float)
    lats = np.array([o["lat"] for o in obs], dtype=float)
    vals = np.array([o["slp"] for o in obs], dtype=float)

    lat_min, lat_max = cfg["data_lat"]
    lon_min, lon_max = cfg["data_lon"]
    step = cfg["grid_res"]

    grid_lon = np.arange(lon_min, lon_max + step, step)
    grid_lat = np.arange(lat_min, lat_max + step, step)
    glon, glat = np.meshgrid(grid_lon, grid_lat)

    field = griddata((lons, lats), vals, (glon, glat), method="linear")
    nearest = griddata((lons, lats), vals, (glon, glat), method="nearest")
    field = np.where(np.isnan(field), nearest, field)

    wrap_mode = "wrap" if cfg["projection"] == "north_polar" else "nearest"
    smooth = gaussian_filter(field, sigma=cfg["smooth_sigma"], mode=("nearest", wrap_mode))
    return glon, glat, smooth


def find_pressure_centers(glon, glat, field, cfg: dict):
    """Individua massimi (H) e minimi (L) locali filtrando piccole oscillazioni."""
    win = cfg["extrema_window"]
    extent_lon_min, extent_lon_max, extent_lat_min, extent_lat_max = cfg["extent"]

    local_max = (field == maximum_filter(field, size=win)) & (
        field - gaussian_filter(field, sigma=win * 0.6) >= cfg["min_prominence"]
    )
    local_min = (field == minimum_filter(field, size=win)) & (
        gaussian_filter(field, sigma=win * 0.6) - field >= cfg["min_prominence"]
    )

    centers = []
    for label, mask, color in (("H", local_max, "#b91c1c"), ("L", local_min, "#1d4ed8")):
        rows, cols = np.where(mask)
        for r, c in zip(rows, cols):
            lon = float(glon[r, c])
            lat = float(glat[r, c])
            if not (extent_lon_min <= lon <= extent_lon_max and extent_lat_min <= lat <= extent_lat_max):
                continue
            centers.append((label, lon, lat, float(field[r, c]), color))
    return centers


def render_region(name: str, cfg: dict) -> dict | None:
    obs, counts = collect_observations(cfg)
    if len(obs) < 15:
        print(f"[{name}] Osservazioni insufficienti ({len(obs)}), salto aggiornamento.")
        return None

    glon, glat, mslp = interpolate_pressure(obs, cfg)
    centers = find_pressure_centers(glon, glat, mslp, cfg)

    proj = build_projection(cfg["projection"])
    fig = plt.figure(figsize=(11, 9), dpi=150)
    ax = fig.add_subplot(1, 1, 1, projection=proj)
    ax.set_extent(cfg["extent"], crs=ccrs.PlateCarree())

    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#f4f1ea", zorder=0)
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#dcebf7", zorder=0)
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.7, edgecolor="#334155", zorder=2)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.5, edgecolor="#64748b", zorder=2)

    p_step = cfg["isobar_step"]
    p_min = int(np.floor(np.nanmin(mslp) / p_step) * p_step)
    p_max = int(np.ceil(np.nanmax(mslp) / p_step) * p_step)
    levels = np.arange(p_min, p_max + p_step, p_step)

    contours = ax.contour(
        glon,
        glat,
        mslp,
        levels=levels,
        colors="#1e293b",
        linewidths=1.0,
        transform=ccrs.PlateCarree(),
        zorder=3,
    )
    ax.clabel(contours, fmt="%d", fontsize=8, inline=True, inline_spacing=4)

    centers_json = []
    lat_offset = 0.18 if name == "italia" else 0.4
    val_offset = 0.32 if name == "italia" else 0.9

    for label, lon, lat, pressure, color in centers:
        ax.text(
            lon,
            lat + lat_offset,
            label,
            color=color,
            fontsize=15,
            fontweight="bold",
            ha="center",
            va="center",
            transform=ccrs.PlateCarree(),
            zorder=5,
        )
        ax.text(
            lon,
            lat - val_offset,
            f"{pressure:.0f} hPa",
            color=color,
            fontsize=8.5,
            fontweight="bold",
            ha="center",
            va="center",
            bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
            transform=ccrs.PlateCarree(),
            zorder=5,
        )
        centers_json.append(
            {
                "type": label,
                "lat": round(lat, 2),
                "lon": round(lon, 2),
                "hpa": round(pressure, 1),
            }
        )

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    subtitle = (
        f"Aggiornamento: {now_utc} | SYNOP: {counts['SYNOP']} · "
        f"METAR: {counts['METAR']} · Boe: {counts['BUOY']} · Navi: {counts['SHIP']}"
    )
    ax.set_title(f"{cfg['title']}\n{subtitle}", fontsize=11.5, pad=12)

    target = OUT_DIR / cfg["output"]
    tmp = OUT_DIR / f".{cfg['output']}.tmp.png"
    fig.savefig(tmp, bbox_inches="tight")
    plt.close(fig)
    os.replace(tmp, target)

    print(f"[{name}] Salvata {target} | {counts} | {len(centers)} centri H/L")
    return {
        "file": cfg["output"],
        "counts": counts,
        "total": len(obs),
        "centers": centers_json,
    }


def update_all() -> None:
    regions_meta = {}
    for name, cfg in REGIONS.items():
        meta = render_region(name, cfg)
        if meta:
            regions_meta[name] = meta

    status = {
        "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "timestamp": int(time.time()),
        "regions": regions_meta,
    }
    tmp_json = OUT_DIR / ".status.json.tmp"
    tmp_json.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_json, OUT_DIR / "status.json")


if __name__ == "__main__":
    update_all()
    schedule.every(30).minutes.do(update_all)
    while True:
        schedule.run_pending()
        time.sleep(15)
