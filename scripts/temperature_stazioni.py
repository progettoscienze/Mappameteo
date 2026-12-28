from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import json
import urllib.request

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import meteostat as ms
import numpy as np
import pandas as pd

ROME_TZ = ZoneInfo("Europe/Rome")
OUT_DIR = Path("output")
ARCHIVE_CSV = Path("archivio/estremi_giornalieri.csv")
ARCHIVE_JSON = Path("archivio/estremi_giornalieri.json")
OUT_DIR.mkdir(parents=True, exist_ok=True)
ARCHIVE_CSV.parent.mkdir(parents=True, exist_ok=True)


def select_station_grid(
    extent: list[float], step_deg: float, max_stations: int
) -> pd.DataFrame:
    """Seleziona una rete fitta e ben distribuita dal catalogo reale ms.stations()."""
    all_st = ms.stations().reset_index()
    if "id" not in all_st.columns:
        all_st = all_st.rename(columns={all_st.columns[0]: "id"})

    all_st["id"] = all_st["id"].astype(str)
    all_st = all_st.dropna(subset=["latitude", "longitude", "name"]).copy()

    sub = all_st[
        (all_st["longitude"] >= extent[0])
        & (all_st["longitude"] <= extent[1])
        & (all_st["latitude"] >= extent[2])
        & (all_st["latitude"] <= extent[3])
    ].copy()

    # Preferisce stazioni con codice WMO/ICAO (più affidabili e attive)
    has_code = sub["id"].str.match(r"^\d{5}$")
    sub = pd.concat([sub[has_code], sub[~has_code]], ignore_index=True)

    # Una stazione per cella di griglia per coprire tutto il territorio in modo uniforme
    sub["cell_lat"] = np.floor(sub["latitude"] / step_deg).astype(int)
    sub["cell_lon"] = np.floor(sub["longitude"] / step_deg).astype(int)
    grid = sub.drop_duplicates(subset=["cell_lat", "cell_lon"]).head(max_stations)
    return grid[["id", "name", "latitude", "longitude"]].reset_index(drop=True)


def fetch_temperatures_for_stations(stations_df: pd.DataFrame, batch_size: int = 80) -> pd.DataFrame:
    if stations_df.empty:
        return pd.DataFrame()

    now_rome = datetime.now(ROME_TZ)
    today_str = now_rome.date().isoformat()
    ora_str = now_rome.strftime("%H:%M")
    rows = []

    records = stations_df.to_dict("records")
    for i in range(0, len(records), batch_size):
        chunk = records[i : i + batch_size]
        lats = ",".join(f"{r['latitude']:.4f}" for r in chunk)
        lons = ",".join(f"{r['longitude']:.4f}" for r in chunk)
        host_api = ".".join(["api", "open-meteo", "com"])
        url = (
            f"https://{host_api}/v1/forecast"
            f"?latitude={lats}&longitude={lons}"
            "&current=temperature_2m"
            "&daily=temperature_2m_min,temperature_2m_max"
            "&forecast_days=1"
            "&timezone=Europe%2FRome"
        )

        req = urllib.request.Request(url, headers={"User-Agent": "Mappameteo-GitHubActions/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))

        items = payload if isinstance(payload, list) else [payload]
        for st, item in zip(chunk, items):
            curr = (item.get("current") or {}).get("temperature_2m")
            daily = item.get("daily") or {}
            tmins = daily.get("temperature_2m_min") or []
            tmaxs = daily.get("temperature_2m_max") or []
            if curr is None:
                continue

            tmin = float(tmins[0]) if tmins and tmins[0] is not None else float(curr)
            tmax = float(tmaxs[0]) if tmaxs and tmaxs[0] is not None else float(curr)
            rows.append(
                {
                    "data": today_str,
                    "id_stazione": str(st["id"]),
                    "stazione": str(st["name"]),
                    "lat": float(st["latitude"]),
                    "lon": float(st["longitude"]),
                    "temp_attuale_c": round(float(curr), 1),
                    "ora_locale": ora_str,
                    "tmin_c": round(tmin, 1),
                    "tmax_c": round(tmax, 1),
                }
            )

    return pd.DataFrame(rows)


def plot_dense_map(
    df: pd.DataFrame, extent: list[float], title: str, out_path: Path, min_label_deg: float
) -> None:
    fig = plt.figure(figsize=(11, 8.5), dpi=160)
    ax = plt.axes(projection=ccrs.PlateCarree())
    ax.set_extent(extent, crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND, facecolor="#f1efe9")
    ax.add_feature(cfeature.OCEAN, facecolor="#d7e7f7")
    ax.add_feature(cfeature.COASTLINE, linewidth=0.65, edgecolor="#475569")
    ax.add_feature(cfeature.BORDERS, linewidth=0.45, edgecolor="#64748b")

    sub = df[
        (df["lon"] >= extent[0])
        & (df["lon"] <= extent[1])
        & (df["lat"] >= extent[2])
        & (df["lat"] <= extent[3])
    ].copy()

    if not sub.empty:
        temp_cmap = LinearSegmentedColormap.from_list(
            "meteo_all_seasons",
            [
                (0.00, "#2e0854"),  # -40 °C viola scuro
                (0.22, "#1d4ed8"),  # -20 °C blu intenso
                (0.44, "#38bdf8"),  #   0 °C azzurro ghiaccio
                (0.56, "#fef08a"),  # +10 °C giallo chiaro
                (0.67, "#fb923c"),  # +20 °C arancione
                (0.78, "#dc2626"),  # +30 °C rosso
                (0.89, "#991b1b"),  # +40 °C rosso cupo
                (1.00, "#4c0519"),  # +50 °C bordeaux estremo
            ],
        )

        sc = ax.scatter(
            sub["lon"],
            sub["lat"],
            c=sub["temp_attuale_c"],
            cmap=temp_cmap,
            vmin=-40,
            vmax=50,
            s=42,
            edgecolors="#1e293b",
            linewidths=0.35,
            zorder=4,
            transform=ccrs.PlateCarree(),
        )
        placed: list[tuple[float, float]] = []
        for _, r in sub.iterrows():
            lat, lon = float(r["lat"]), float(r["lon"])
            if all(np.hypot(lat - plat, lon - plon) >= min_label_deg for plat, plon in placed):
                placed.append((lat, lon))
                ax.text(
                    lon,
                    lat,
                    f"{r['temp_attuale_c']:.1f}°",
                    fontsize=6.5,
                    fontweight="bold",
                    ha="center",
                    va="center",
                    color="#0f172a",
                    bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#94a3b8", lw=0.35, alpha=0.82),
                    zorder=5,
                    transform=ccrs.PlateCarree(),
                )
                
        cbar = plt.colorbar(sc, ax=ax, shrink=0.68, pad=0.025, label="Temperatura (°C)")
        cbar.set_ticks(range(-40, 51, 10))

    stamp = datetime.now(ROME_TZ).strftime("%d/%m/%Y %H:%M %Z")
    ax.set_title(f"{title} ({len(sub)} stazioni) — {stamp}", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def update_archive(df: pd.DataFrame) -> None:
    cols = ["data", "id_stazione", "stazione", "lat", "lon", "tmin_c", "tmax_c"]
    if df.empty:
        return

    current = df[cols].copy()
    if ARCHIVE_CSV.exists() and ARCHIVE_CSV.stat().st_size > 0:
        old = pd.read_csv(ARCHIVE_CSV, dtype={"id_stazione": str})
        combined = pd.concat([old, current], ignore_index=True)
        grouped = (
            combined.groupby(["data", "id_stazione"], as_index=False)
            .agg(
                {
                    "stazione": "last",
                    "lat": "last",
                    "lon": "last",
                    "tmin_c": "min",
                    "tmax_c": "max",
                }
            )
            .sort_values(["data", "stazione"])
        )
    else:
        grouped = current.sort_values(["data", "stazione"])

    grouped.to_csv(ARCHIVE_CSV, index=False)
    grouped.to_json(ARCHIVE_JSON, orient="records", force_ascii=False)


def main() -> None:
    it_extent = [6.0, 19.0, 36.2, 47.4]
    eu_extent = [-11.0, 32.0, 35.0, 62.5]

    it_stations = select_station_grid(it_extent, step_deg=0.45, max_stations=220)
    eu_stations = select_station_grid(eu_extent, step_deg=1.4, max_stations=260)
    all_stations = (
        pd.concat([it_stations, eu_stations], ignore_index=True)
        .drop_duplicates(subset=["id"])
        .reset_index(drop=True)
    )
    print(f"Stazioni selezionate dal catalogo: {len(all_stations)}")

    obs = fetch_temperatures_for_stations(all_stations)
    print(f"Stazioni con temperatura aggiornata: {len(obs)}")

    plot_dense_map(obs, it_extent, "Rete Stazioni Italia", OUT_DIR / "italia_temp.png", min_label_deg=0.65)
    plot_dense_map(obs, eu_extent, "Rete Stazioni Europa", OUT_DIR / "europa_temp.png", min_label_deg=2.2)
    update_archive(obs)


if __name__ == "__main__":
    main()




