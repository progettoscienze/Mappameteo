from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.util import add_cyclic_point
import matplotlib

matplotlib.use("Agg")
import matplotlib.path as mpath
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import griddata
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter

from Pressione import collect_observations

OUT_DIR = Path("web")
OUT_DIR.mkdir(exist_ok=True)

REGIONS = {
    "emisfero_nord": {
        "title": "Emisfero Nord — Pressione (hPa) e vento (kt)",
        "output": "mappa_emisfero_nord.png",
        "projection": "north_polar",
        "extent": [-180, 180, 22, 90],
        "data_lat": (15, 90),
        "data_lon": (-180, 180),
        "tile_step": 60,
        "grid_res": 1.0,
        "isobar_step": 4,
        "major_step": 8,
        "smooth_sigma": 2.4,
        "extrema_window": 19,
        "min_prominence": 3.0,
        "barb_spacing_deg": 9.0,
        "barb_length": 4.6,
    },
    "europa": {
        "title": "Europa — Pressione (hPa) e vento (kt)",
        "output": "mappa_europa.png",
        "projection": "lambert",
        "extent": [-18, 44, 33, 72],
        "data_lat": (26, 78),
        "data_lon": (-28, 55),
        "tile_step": 25,
        "grid_res": 0.35,
        "isobar_step": 4,
        "major_step": 8,
        "smooth_sigma": 2.1,
        "extrema_window": 15,
        "min_prominence": 2.5,
        "barb_spacing_deg": 3.5,
        "barb_length": 5.2,
    },
    "italia": {
        "title": "Italia — Pressione (hPa) e vento (kt)",
        "output": "mappa_italia.png",
        "projection": "plate_carree",
        "extent": [5.5, 19.5, 35.5, 47.8],
        "data_lat": (32, 51),
        "data_lon": (1, 24),
        "tile_step": 12,
        "grid_res": 0.12,
        "isobar_step": 2,
        "major_step": 4,
        "smooth_sigma": 2.6,
        "extrema_window": 17,
        "min_prominence": 1.8,
        "barb_spacing_deg": 1.4,
        "barb_length": 5.8,
    },
}


def build_projection(kind: str):
    if kind == "north_polar":
        return ccrs.NorthPolarStereo(central_longitude=0.0)
    if kind == "lambert":
        return ccrs.LambertConformal(central_longitude=12.0, central_latitude=52.0)
    return ccrs.PlateCarree()


def set_circular_boundary(ax) -> None:
    """Ritaglia la proiezione polare in un disco perfetto."""
    theta = np.linspace(0, 2 * np.pi, 180)
    center, radius = [0.5, 0.5], 0.5
    verts = np.vstack([np.sin(theta), np.cos(theta)]).T
    circle = mpath.Path(verts * radius + center)
    ax.set_boundary(circle, transform=ax.transAxes)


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
            if lon > 180.0:
                continue
            if not (extent_lon_min <= lon <= extent_lon_max and extent_lat_min <= lat <= extent_lat_max):
                continue
            if lat > extent_lat_max - 1.5 or lat < extent_lat_min + 1.5:
                continue
            centers.append((label, lon, lat, float(field[r, c]), color))
    return centers


def thin_wind_stations(obs: list[dict], cfg: dict):
    """Sfoltisce le stazioni con vento valido su una griglia regolare."""
    priority = {"SYNOP": 0, "BUOY": 1, "SHIP": 2, "METAR": 3}
    extent_lon_min, extent_lon_max, extent_lat_min, extent_lat_max = cfg["extent"]
    spacing = cfg["barb_spacing_deg"]

    candidates = [
        o
        for o in obs
        if o.get("wdir") is not None
        and o.get("wspd") is not None
        and o["wspd"] >= 2.0
        and extent_lon_min <= o["lon"] <= extent_lon_max
        and extent_lat_min <= o["lat"] <= extent_lat_max
    ]
    candidates.sort(key=lambda o: (priority.get(o["source"], 9), -o["wspd"]))

    occupied: set[tuple[int, int]] = set()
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


def render_region(name: str, cfg: dict) -> dict | None:
    obs, counts = collect_observations(cfg)
    if len(obs) < 15:
        print(f"[{name}] Osservazioni insufficienti ({len(obs)}), salto aggiornamento.")
        return None

    glon, glat, mslp = interpolate_pressure(obs, cfg)
    centers = find_pressure_centers(glon, glat, mslp, cfg)

    proj = build_projection(cfg["projection"])
    fig = plt.figure(figsize=(11, 9.5), dpi=160)
    ax = fig.add_subplot(1, 1, 1, projection=proj)

    if cfg["projection"] == "north_polar":
        ax.set_extent([-179.99, 179.99, 22, 90], crs=ccrs.PlateCarree())
        set_circular_boundary(ax)
    else:
        ax.set_extent(cfg["extent"], crs=ccrs.PlateCarree())

    fill_levels = np.arange(960, 1052, 4)
    cf = ax.contourf(
        glon,
        glat,
        mslp,
        levels=fill_levels,
        cmap="RdYlBu_r",
        alpha=0.35,
        extend="both",
        transform=ccrs.PlateCarree(),
        zorder=1,
    )

    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#f8fafc", alpha=0.55, zorder=0)
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#e0f2fe", alpha=0.45, zorder=0)
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.8, edgecolor="#1e293b", zorder=2)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.5, edgecolor="#475569", zorder=2)

    gl = ax.gridlines(
        draw_labels=(name != "emisfero_nord"),
        linewidth=0.4,
        color="#64748b",
        alpha=0.45,
        linestyle="--",
        zorder=2,
    )
    if name != "emisfero_nord":
        gl.top_labels = False
        gl.right_labels = False
        gl.xlabel_style = {"size": 8, "color": "#475569"}
        gl.ylabel_style = {"size": 8, "color": "#475569"}

    ax.scatter(
        [o["lon"] for o in obs],
        [o["lat"] for o in obs],
        s=2.5 if name != "italia" else 6,
        c="#0f172a",
        alpha=0.22,
        transform=ccrs.PlateCarree(),
        zorder=2,
    )

    p_step = cfg["isobar_step"]
    major_step = cfg["major_step"]
    p_min = int(np.floor(np.nanmin(mslp) / p_step) * p_step)
    p_max = int(np.ceil(np.nanmax(mslp) / p_step) * p_step)
    all_levels = np.arange(p_min, p_max + p_step, p_step)
    major_levels = [lvl for lvl in all_levels if lvl % major_step == 0]
    minor_levels = [lvl for lvl in all_levels if lvl % major_step != 0]

    if minor_levels:
        ax.contour(
            glon,
            glat,
            mslp,
            levels=minor_levels,
            colors="#334155",
            linewidths=0.65,
            linestyles="-",
            transform=ccrs.PlateCarree(),
            zorder=3,
        )

    major_cs = ax.contour(
        glon,
        glat,
        mslp,
        levels=major_levels,
        colors="#0f172a",
        linewidths=1.25,
        transform=ccrs.PlateCarree(),
        zorder=4,
    )
    ax.clabel(major_cs, fmt="%d", fontsize=8, inline=True, inline_spacing=4)

    # Barbe del vento (mezza tacca = 5 kt, tacca intera = 10 kt, bandierina = 50 kt)
    blon, blat, bu, bv = thin_wind_stations(obs, cfg)
    if len(blon) > 0:
        ax.barbs(
            blon,
            blat,
            bu,
            bv,
            length=cfg["barb_length"],
            linewidth=0.65,
            barbcolor="#0f172a",
            flagcolor="#0f172a",
            sizes={"emptybarb": 0.08, "spacing": 0.16, "height": 0.45},
            transform=ccrs.PlateCarree(),
            zorder=5,
        )

    centers_json = []
    lat_offset = 0.25 if name == "italia" else 0.7

