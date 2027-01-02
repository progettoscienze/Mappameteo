from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import json
import time
import urllib.error
import urllib.request

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.interpolate import Rbf

ROME_TZ = ZoneInfo("Europe/Rome")
STATIONS_CSV = Path("archivio/estremi_giornalieri.csv")
OUT_DIR = Path("output")
ARCHIVE_CSV = Path("archivio/precipitazioni_giornaliere.csv")
ARCHIVE_JSON = Path("archivio/precipitazioni_giornaliere.json")
OUT_DIR.mkdir(parents=True, exist_ok=True)
ARCHIVE_CSV.parent.mkdir(parents=True, exist_ok=True)

RAIN_CMAP = LinearSegmentedColormap.from_list(
    "rain_continuous",
    [
        (0.00, "#f8fafc"),  #   0 mm asciutto
        (0.04, "#bae6fd"),  #   5 mm pioggia debole
        (0.12, "#38bdf8"),  #  15 mm moderata
        (0.25, "#0284c7"),  #  30 mm abbondante
        (0.42, "#1d4ed8"),  #  50 mm forte
        (0.67, "#7e22ce"),  #  80 mm molto forte
        (0.85, "#c026d3"),  # 102 mm intensa
        (1.00, "#881337"),  # 120 mm estrema
    ],
)

def fetch_json_retry(url: str, max_retries: int = 6) -> object:
    req = urllib.request.Request(url, headers={"User-Agent": "Mappameteo-Rain/1.2"})
    for attempt in range(max_retries):
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503, 504) and attempt < max_retries - 1:
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                wait = int(retry_after) if retry_after and retry_after.isdigit() else 15 * (attempt + 1)
                print(f"HTTP {exc.code}, attendo {wait}s...", flush=True)
                time.sleep(wait)
                continue
            raise
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            if attempt < max_retries - 1:
                wait = 10 * (attempt + 1)
                print(f"Errore rete ({exc}), riprovo tra {wait}s...", flush=True)
                time.sleep(wait)
                continue
            raise
    raise RuntimeError("Troppi tentativi falliti.")

def load_stations() -> pd.DataFrame:
    df = pd.read_csv(STATIONS_CSV, dtype={"id_stazione": str})
    return (
        df.dropna(subset=["lat", "lon", "stazione"])
        .drop_duplicates(subset=["id_stazione"])
        [["id_stazione", "stazione", "lat", "lon"]]
        .reset_index(drop=True)
    )

def fetch_daily_rain(stations_df: pd.DataFrame, batch_size: int = 50) -> pd.DataFrame:
    now_rome = datetime.now(ROME_TZ)
    today_str = now_rome.date().isoformat()
    host_api = ".".join(["api", "open-meteo", "com"])
    rows = []

    records = stations_df.to_dict("records")
    for i in range(0, len(records), batch_size):
        chunk = records[i : i + batch_size]
        lats = ",".join(f"{r['lat']:.4f}" for r in chunk)
        lons = ",".join(f"{r['lon']:.4f}" for r in chunk)
        url = (
            f"https://{host_api}/v1/forecast"
            f"?latitude={lats}&longitude={lons}"
            "&daily=precipitation_sum"
            "&forecast_days=1"
            "&timezone=Europe%2FRome"
        )
        payload = fetch_json_retry(url)
        items = payload if isinstance(payload, list) else [payload]
        for st, item in zip(chunk, items):
            vals = (item.get("daily") or {}).get("precipitation_sum") or []
            rain_mm = float(vals[0]) if vals and vals[0] is not None else 0.0
            rows.append(
                {
                    "data": today_str,
                    "id_stazione": str(st["id_stazione"]),
                    "stazione": str(st["stazione"]),
                    "lat": float(st["lat"]),
                    "lon": float(st["lon"]),
                    "pioggia_mm": round(max(0.0, rain_mm), 1),
                }
            )
        time.sleep(2.5)

    return pd.DataFrame(rows)

def interpolate_rain(
    df: pd.DataFrame, extent: list[float], grid_step: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    gx = np.arange(extent[0] - 1.5, extent[1] + 1.5 + grid_step, grid_step)
    gy = np.arange(extent[2] - 1.5, extent[3] + 1.5 + grid_step, grid_step)
    grid_lon, grid_lat = np.meshgrid(gx, gy)

    pts = df.groupby(["lon", "lat"], as_index=False)["pioggia_mm"].mean()
    rbf = Rbf(
        pts["lon"].to_numpy(),
        pts["lat"].to_numpy(),
        pts["pioggia_mm"].to_numpy(),
        function="multiquadric",
        smooth=1.2,
    )
    field = np.clip(rbf(grid_lon, grid_lat), 0.0, 120.0)
    return grid_lon, grid_lat, field

def plot_rain_map(
    df: pd.DataFrame,
    extent: list[float],
    title: str,
    out_path: Path,
    min_label_deg: float,
    grid_step: float,
) -> None:
    fig = plt.figure(figsize=(11, 8.5), dpi=160)
    ax = plt.axes(projection=ccrs.PlateCarree())
    ax.set_extent(extent, crs=ccrs.PlateCarree())
    ax.set_facecolor("#f8fafc")

    buf = df[
        (df["lon"] >= extent[0] - 3.0)
        & (df["lon"] <= extent[1] + 3.0)
        & (df["lat"] >= extent[2] - 3.0)
        & (df["lat"] <= extent[3] + 3.0)
    ].dropna(subset=["lon", "lat", "pioggia_mm"])

    sub = df[
        (df["lon"] >= extent[0])
        & (df["lon"] <= extent[1])
        & (df["lat"] >= extent[2])
        & (df["lat"] <= extent[3])
    ].dropna(subset=["lon", "lat", "pioggia_mm"]).copy()

    if len(buf) >= 6:
        glon, glat, field = interpolate_rain(buf, extent, grid_step)
        ax.imshow(
            field,
            extent=[glon.min(), glon.max(), glat.min(), glat.max()],
            origin="lower",
            cmap=RAIN_CMAP,
            vmin=0.0,
            vmax=120.0,
            interpolation="bicubic",
            alpha=0.80,
            zorder=1,
            transform=ccrs.PlateCarree(),
        )

    ax.add_feature(cfeature.COASTLINE, linewidth=0.75, edgecolor="#1e293b", zorder=2)
    ax.add_feature(cfeature.BORDERS, linewidth=0.5, edgecolor="#475569", zorder=2)

    if not sub.empty:
        sc = ax.scatter(
            sub["lon"],
            sub["lat"],
            c=sub["pioggia_mm"],
            cmap=RAIN_CMAP,
            vmin=0.0,
            vmax=120.0,
            s=36,
            edgecolors="#0f172a",
            linewidths=0.35,
            zorder=4,
            transform=ccrs.PlateCarree(),
        )

        wet = sub[sub["pioggia_mm"] >= 1.0].sort_values("pioggia_mm", ascending=False)
        placed: list[tuple[float, float]] = []
        for _, r in wet.iterrows():
            lat, lon = float(r["lat"]), float(r["lon"])
            if lon > extent[1] - 7.0 and lat < extent[2] + 2.5:
                continue
            if all(np.hypot(lat - plat, lon - plon) >= min_label_deg for plat, plon in placed):
                placed.append((lat, lon))
                ax.text(
                    lon,
                    lat,
                    f"{r['pioggia_mm']:.1f}",
                    fontsize=6.3,
                    fontweight="bold",
                    ha="center",
                    va="center",
                    color="#0f172a",
                    bbox=dict(boxstyle="round,pad=0.13", fc="white", ec="#64748b", lw=0.35, alpha=0.86),
                    zorder=5,
                    transform=ccrs.PlateCarree(),
                )

        cbar = plt.colorbar(sc, ax=ax, shrink=0.68, pad=0.025)
        cbar.set_ticks([0, 10, 20, 40, 60, 80, 100, 120])
        cbar.set_label("Precipitazioni giornaliere (mm)")

    stamp = datetime.now(ROME_TZ).strftime("%d/%m/%Y %H:%M %Z")
    ax.set_title(f"{title} ({len(sub)} stazioni) — {stamp}", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

def update_archive(df: pd.DataFrame) -> None:
    if df.empty:
        return
    if ARCHIVE_CSV.exists() and ARCHIVE_CSV.stat().st_size > 0:
        old = pd.read_csv(ARCHIVE_CSV, dtype={"id_stazione": str})
        combined = pd.concat([old, df], ignore_index=True)
        grouped = (
            combined.groupby(["data", "id_stazione"], as_index=False)
            .agg({"stazione": "last", "lat": "last", "lon": "last", "pioggia_mm": "max"})
            .sort_values(["data", "stazione"])
        )
    else:
        grouped = df.sort_values(["data", "stazione"])

    grouped.to_csv(ARCHIVE_CSV, index=False)
    grouped.to_json(ARCHIVE_JSON, orient="records", force_ascii=False)

def main() -> None:
    stations = load_stations()
    obs = fetch_daily_rain(stations)
    print(f"Stazioni precipitazioni aggiornate: {len(obs)}", flush=True)

    plot_rain_map(
        obs,
        [6.0, 19.0, 36.2, 47.4],
        "Precipitazioni Italia (mm)",
        OUT_DIR / "italia_pioggia.png",
        min_label_deg=0.65,
        grid_step=0.12,
    )
    plot_rain_map(
        obs,
        [-11.0, 42.0, 35.0, 64.0],
        "Precipitazioni Europa (mm)",
        OUT_DIR / "europa_pioggia.png",
        min_label_deg=2.2,
        grid_step=0.35,
    )
    update_archive(obs)

if __name__ == "__main__":
    main()


