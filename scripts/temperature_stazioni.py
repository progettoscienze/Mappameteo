from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import meteostat as ms
import pandas as pd

ROME_TZ = ZoneInfo("Europe/Rome")
OUT_DIR = Path("output")
ARCHIVE_FILE = Path("archivio/estremi_giornalieri.csv")
OUT_DIR.mkdir(parents=True, exist_ok=True)
ARCHIVE_FILE.parent.mkdir(parents=True, exist_ok=True)

# Selezione rappresentativa di stazioni WMO (puoi aggiungerne o sostituirne quante vuoi)
STATIONS_IT = {
    "16044": ("Torino", 45.20, 7.65),
    "16080": ("Milano", 45.45, 9.28),
    "16105": ("Venezia", 45.50, 12.35),
    "16140": ("Bologna", 44.53, 11.30),
    "16120": ("Genova", 44.42, 8.85),
    "16170": ("Firenze", 43.80, 11.20),
    "16242": ("Roma", 41.80, 12.23),
    "16289": ("Napoli", 40.88, 14.29),
    "16270": ("Bari", 41.13, 16.78),
    "16405": ("Palermo", 38.18, 13.10),
    "16460": ("Catania", 37.47, 15.05),
    "16560": ("Cagliari", 39.25, 9.05),
}

STATIONS_EU = {
    **STATIONS_IT,
    "03772": ("Londra", 51.48, -0.45),
    "07156": ("Parigi", 48.82, 2.34),
    "08221": ("Madrid", 40.47, -3.56),
    "08535": ("Lisbona", 38.77, -9.13),
    "10382": ("Berlino", 52.56, 13.31),
    "10866": ("Monaco", 48.35, 11.78),
    "06660": ("Zurigo", 47.48, 8.53),
    "11035": ("Vienna", 48.25, 16.36),
    "12375": ("Varsavia", 52.16, 20.97),
    "02464": ("Stoccolma", 59.65, 17.95),
    "16716": ("Atene", 37.90, 23.73),
    "15420": ("Bucarest", 44.50, 26.13),
}


def fetch_latest_and_daily(stations_map: dict[str, tuple[str, float, float]]) -> pd.DataFrame:
    now_utc = datetime.now(timezone.utc)
    today_rome = now_utc.astimezone(ROME_TZ).date()
    start_rome = datetime(today_rome.year, today_rome.month, today_rome.day, tzinfo=ROME_TZ)
    start_utc = start_rome.astimezone(timezone.utc).replace(tzinfo=None) - timedelta(hours=3)
    end_utc = now_utc.replace(tzinfo=None)

    rows = []
    for sid, (name, lat, lon) in stations_map.items():
        ts = ms.hourly(ms.Station(id=sid), start_utc, end_utc, model=False)
        df = ts.fetch()
        if df is None or df.empty or "temp" not in df.columns:
            continue

        df = df.dropna(subset=["temp"]).copy()
        if df.empty:
            continue

        idx = df.index.tz_localize("UTC") if df.index.tz is None else df.index.tz_convert("UTC")
        df.index = idx.tz_convert(ROME_TZ)
        today_df = df[df.index.date == today_rome]

        current_temp = float(df["temp"].iloc[-1])
        obs_time = df.index[-1].strftime("%H:%M")
        tmin = float(today_df["temp"].min()) if not today_df.empty else current_temp
        tmax = float(today_df["temp"].max()) if not today_df.empty else current_temp

        rows.append(
            {
                "data": today_rome.isoformat(),
                "id_stazione": sid,
                "stazione": name,
                "lat": lat,
                "lon": lon,
                "temp_attuale_c": round(current_temp, 1),
                "ora_locale": obs_time,
                "tmin_c": round(tmin, 1),
                "tmax_c": round(tmax, 1),
            }
        )
    return pd.DataFrame(rows)


def plot_map(df: pd.DataFrame, extent: list[float], title: str, out_path: Path) -> None:
    fig = plt.figure(figsize=(10, 8), dpi=150)
    ax = plt.axes(projection=ccrs.PlateCarree())
    ax.set_extent(extent, crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND, facecolor="#f2efe9")
    ax.add_feature(cfeature.OCEAN, facecolor="#d8e8f8")
    ax.add_feature(cfeature.COASTLINE, linewidth=0.7, edgecolor="#4a5568")
    ax.add_feature(cfeature.BORDERS, linewidth=0.5, edgecolor="#718096")

    if not df.empty:
        sc = ax.scatter(
            df["lon"],
            df["lat"],
            c=df["temp_attuale_c"],
            cmap="coolwarm",
            vmin=-10,
            vmax=35,
            s=110,
            edgecolors="black",
            linewidths=0.6,
            zorder=4,
            transform=ccrs.PlateCarree(),
        )
        for _, r in df.iterrows():
            ax.text(
                r["lon"],
                r["lat"] + 0.35,
                f"{r['stazione']} {r['temp_attuale_c']:.1f}°C",
                fontsize=7.5,
                ha="center",
                fontweight="bold",
                zorder=5,
                transform=ccrs.PlateCarree(),
            )
        plt.colorbar(sc, ax=ax, shrink=0.68, pad=0.03, label="Temperatura (°C)")

    stamp = datetime.now(ROME_TZ).strftime("%d/%m/%Y %H:%M %Z")
    ax.set_title(f"{title} — Aggiornato: {stamp}", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def update_archive(df: pd.DataFrame) -> None:
    if df.empty:
        return
    cols = ["data", "id_stazione", "stazione", "tmin_c", "tmax_c"]
    new_rows = df[cols].copy()

    if ARCHIVE_FILE.exists():
        old = pd.read_csv(ARCHIVE_FILE, dtype={"id_stazione": str})
        combined = pd.concat([old, new_rows], ignore_index=True)
        grouped = (
            combined.groupby(["data", "id_stazione"], as_index=False)
            .agg({"stazione": "last", "tmin_c": "min", "tmax_c": "max"})
            .sort_values(["data", "id_stazione"])
        )
    else:
        grouped = new_rows.sort_values(["data", "id_stazione"])

    grouped.to_csv(ARCHIVE_FILE, index=False)


def main() -> None:
    df_eu = fetch_latest_and_daily(STATIONS_EU)
    df_it = df_eu[df_eu["id_stazione"].isin(STATIONS_IT.keys())].copy()

    plot_map(df_it, [6.0, 19.0, 36.2, 47.4], "Temperature Stazioni Italia", OUT_DIR / "italia_temp.png")
    plot_map(df_eu, [-11.0, 32.0, 35.0, 62.0], "Temperature Stazioni Europa", OUT_DIR / "europa_temp.png")
    update_archive(df_eu)


if __name__ == "__main__":
    main()
