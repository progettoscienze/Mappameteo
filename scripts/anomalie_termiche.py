from datetime import datetime, timedelta, timezone
from io import StringIO
from pathlib import Path
import json
import re
import sqlite3
import numpy as np
import pandas as pd
import requests
from scipy.ndimage import gaussian_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_DIR = ROOT / "archivio" / "anomalie"
OUTPUT_DIR = ROOT / "output" / "anomalie"
DB_PATH = ARCHIVE_DIR / "observations.sqlite"
METAR_CACHE_URL = "/".join([
    "https://aviationweather.gov",
    "data",
    "cache",
    "metars.cache.csv.gz",
])
OGIMET_SYNOP_URL = "/".join([
    "https://ogimet.com",
    "cgi-bin",
    "getsynop",
])
OPEN_METEO_ARCHIVE_URL = "/".join([
    "https://" + ".".join(["archive-api", "open-meteo", "com"]),
    "v1",
    "archive",
])

USER_AGENT = "Mappameteo-anomalie/2.0 (progettoscienze)"
MAX_NEW_NORMALS_PER_RUN = 80

REGIONS = {
    "europa": {"title": "Europa", "extent": [-12.0, 36.0, 34.0, 66.0], "res": 0.25},
    "italia": {"title": "Italia", "extent": [6.0, 19.2, 35.4, 47.4], "res": 0.08},
}
PERIODS = {
    "daily": ("Giornaliera", 1),
    "weekly": ("Settimanale (7 gg)", 7),
    "monthly": ("Mensile (30 gg)", 30),
    "annual": ("Annuale (365 gg)", 365),
}
SYNOP_TEMP_RE = re.compile(r"\b1([01])(\d{3})\b")

def init_db(conn: sqlite3.Connection) -> None:
    conn.execute(
        "CREATE TABLE IF NOT EXISTS daily_obs ("
        "obs_date TEXT, utc_hour INTEGER, station_id TEXT, source TEXT, "
        "lat REAL, lon REAL, t_mean REAL, "
        "PRIMARY KEY (obs_date, utc_hour, station_id, source))"
    )
    conn.execute(
        "CREATE TABLE IF NOT EXISTS normals_cache ("
        "station_id TEXT, mmdd TEXT, utc_hour INTEGER, t_norm REAL, "
        "PRIMARY KEY (station_id, mmdd, utc_hour))"
    )
    conn.commit()

def decode_synop_temp(raw_msg: str) -> float | None:
    sec1 = str(raw_msg).split(" 333 ")[0]
    m = SYNOP_TEMP_RE.search(sec1)
    if not m:
        return None
    val = (-1.0 if m.group(1) == "1" else 1.0) * (int(m.group(2)) / 10.0)
    return val if -45.0 <= val <= 50.0 else None

def fetch_metar_europe(sync_hour: int) -> pd.DataFrame:
    empty = pd.DataFrame(columns=["station_id", "lat", "lon", "t_mean", "source"])
    try:
        df = pd.read_csv(
            METAR_CACHE_URL, compression="gzip", skiprows=5,
            usecols=["station_id", "observation_time", "latitude", "longitude", "temp_c"],
            storage_options={"User-Agent": USER_AGENT},
        )
    except Exception:
        return empty
    df = df.dropna(subset=["station_id", "observation_time", "latitude", "longitude", "temp_c"])
    obs_dt = pd.to_datetime(df["observation_time"], utc=True, errors="coerce")
    hdiff = ((obs_dt.dt.hour - sync_hour + 12) % 24) - 12
    mask = df["latitude"].between(33.0, 68.0) & df["longitude"].between(-14.0, 38.0) & hdiff.abs().le(1)
    out = df.loc[mask].groupby("station_id", as_index=False).agg(lat=("latitude", "mean"), lon=("longitude", "mean"), t_mean=("temp_c", "mean"))
    out["source"] = "METAR"
    return out

def fetch_synop_europe(target_day: datetime, sync_hour: int) -> pd.DataFrame:
    empty = pd.DataFrame(columns=["station_id", "lat", "lon", "t_mean", "source"])
    params = {"begin": target_day.strftime("%Y%m%d0000"), "end": target_day.strftime("%Y%m%d2359"), "lat": "[33,68]", "lon": "[-14,38]", "geo": "yes", "header": "yes", "lang": "en"}
    try:
        r = requests.get(OGIMET_SYNOP_URL, params=params, headers={"User-Agent": USER_AGENT}, timeout=60)
        r.raise_for_status()
        df = pd.read_csv(StringIO(r.text))
    except Exception:
        return empty
    if not {"WMO_ID", "HOUR", "MINUTE", "LONGITUDE", "LATITUDE", "REPORT"}.issubset(df.columns):
        return empty
    df = df[(pd.to_numeric(df["MINUTE"], errors="coerce") == 0) & (pd.to_numeric(df["HOUR"], errors="coerce") == sync_hour)].copy()
    df["t_mean"] = df["REPORT"].map(decode_synop_temp)
    df["lat"] = pd.to_numeric(df["LATITUDE"], errors="coerce")
    df["lon"] = pd.to_numeric(df["LONGITUDE"], errors="coerce")
    df = df.dropna(subset=["WMO_ID", "lat", "lon", "t_mean"])
    if df.empty:
        return empty
    df["station_id"] = "WMO" + df["WMO_ID"].astype(str).str.strip()
    out = df.groupby("station_id", as_index=False).agg(lat=("lat", "mean"), lon=("lon", "mean"), t_mean=("t_mean", "mean"))
    out["source"] = "SYNOP"
    return out
def ensure_normals(conn: sqlite3.Connection, stations_df: pd.DataFrame) -> None:
    if stations_df.empty:
        return
    cached = {
        r[0]
        for r in conn.execute(
            "SELECT station_id FROM normals_cache GROUP BY station_id HAVING COUNT(DISTINCT utc_hour) >= 4"
        ).fetchall()
    }
    cand = stations_df[["station_id", "lat", "lon"]].drop_duplicates("station_id")
    cand = cand[~cand["station_id"].isin(cached)]
    is_it = cand["lat"].between(35.4, 47.4) & cand["lon"].between(6.0, 19.2)
    half = MAX_NEW_NORMALS_PER_RUN // 2
    cand = pd.concat([
        cand[is_it].sample(frac=1.0, random_state=42).head(half),
        cand[~is_it].sample(frac=1.0, random_state=42).head(half),
    ])
    mmdd_labels = pd.date_range("2020-01-01", "2020-12-31", freq="D").strftime("%m-%d")

    for row in cand.itertuples(index=False):
        try:
            r = requests.get(
                OPEN_METEO_ARCHIVE_URL,
                params={
                    "latitude": round(float(row.lat), 4),
                    "longitude": round(float(row.lon), 4),
                    "start_date": "1991-01-01",
                    "end_date": "2020-12-31",
                    "hourly": "temperature_2m",
                    "timezone": "UTC",
                },
                headers={"User-Agent": USER_AGENT},
                timeout=45,
            )
            r.raise_for_status()
            hr = r.json().get("hourly", {})
            times, temps = hr.get("time", []), hr.get("temperature_2m", [])
        except Exception:
            continue
        if not times or len(times) != len(temps):
            continue
        hist_all = pd.DataFrame({"date": pd.to_datetime(times), "t": temps}).dropna(subset=["t"])
        batch = []
        for h in (0, 6, 12, 18):
            hist = hist_all[hist_all["date"].dt.hour == h]
            if hist.empty:
                continue
            doy = hist.groupby(hist["date"].dt.dayofyear)["t"].mean().reindex(range(1, 367)).interpolate(limit_direction="both")
            smooth = pd.concat([doy.iloc[-7:], doy, doy.iloc[:7]], ignore_index=True).rolling(15, center=True).mean().iloc[7:-7].reset_index(drop=True)
            batch.extend((row.station_id, m, h, float(v)) for m, v in zip(mmdd_labels, smooth.values))
        if batch:
            conn.executemany(
                "INSERT OR REPLACE INTO normals_cache (station_id, mmdd, utc_hour, t_norm) VALUES (?, ?, ?, ?)",
                batch,
            )
            conn.commit()

def compute_anomalies(conn: sqlite3.Connection, ref_date: datetime, days: int) -> pd.DataFrame:
    s = (ref_date - timedelta(days=days - 1)).strftime("%Y-%m-%d")
    e = ref_date.strftime("%Y-%m-%d")
    q = (
        "SELECT o.obs_date, o.station_id, AVG(o.lat) AS lat, AVG(o.lon) AS lon, "
        "AVG(o.t_mean - n.t_norm) AS anom, COUNT(DISTINCT o.utc_hour) AS n_runs "
        "FROM daily_obs o JOIN normals_cache n "
        "ON n.station_id = o.station_id AND n.mmdd = substr(o.obs_date, 6, 5) AND n.utc_hour = o.utc_hour "
        "WHERE o.obs_date BETWEEN ? AND ? "
        "GROUP BY o.obs_date, o.station_id"
    )
    obs = pd.read_sql_query(q, conn, params=(s, e))
    if obs.empty:
        return pd.DataFrame()
    obs = obs[obs["anom"].between(-9.0, 9.0)]
    if obs.empty:
        return pd.DataFrame()
    obs = obs[(obs["anom"] - obs["anom"].median()).abs() <= 7.5]
    if obs.empty:
        return pd.DataFrame()
    return obs.groupby("station_id", as_index=False).agg(lat=("lat", "mean"), lon=("lon", "mean"), anom=("anom", "mean"))

def main() -> None:
    now = datetime.now(timezone.utc)
    obs_date = now.strftime("%Y-%m-%d")
    sync_hour = (now.hour // 6) * 6
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        init_db(conn)
        combined = pd.concat([fetch_metar_europe(sync_hour), fetch_synop_europe(now, sync_hour)], ignore_index=True)
        if not combined.empty:
            conn.executemany(
                "INSERT OR REPLACE INTO daily_obs (obs_date, utc_hour, station_id, source, lat, lon, t_mean) VALUES (?, ?, ?, ?, ?, ?, ?)",
                [(obs_date, sync_hour, r.station_id, r.source, float(r.lat), float(r.lon), float(r.t_mean)) for r in combined.itertuples(index=False)],
            )
            conn.commit()
        ensure_normals(conn, combined)
        runs_done = [
            f"{r[0]:02d}"
            for r in conn.execute("SELECT DISTINCT utc_hour FROM daily_obs WHERE obs_date = ? ORDER BY utc_hour", (obs_date,)).fetchall()
        ]
        ref_tag = f"{obs_date} · media uscite {'/'.join(runs_done) or f'{sync_hour:02d}'} UTC"
        day_dir = ARCHIVE_DIR / obs_date
        day_dir.mkdir(parents=True, exist_ok=True)
        for pk, (pl, days) in PERIODS.items():
            anom_df = compute_anomalies(conn, now, days)
            if pk == "daily" and not anom_df.empty:
                anom_df.to_csv(day_dir / "daily_anom.csv", index=False)
            for rk in REGIONS:
                fn = f"{rk}_{pk}.png"
                render_map(anom_df, rk, pl, ref_tag, [day_dir / fn, OUTPUT_DIR / fn])
    dates = sorted([p.name for p in ARCHIVE_DIR.iterdir() if p.is_dir() and re.match(r"\d{4}-\d{2}-\d{2}", p.name)], reverse=True)
    manifest = json.dumps({"updated_utc": now.isoformat(), "dates": dates}, indent=2)
    (ARCHIVE_DIR / "manifest.json").write_text(manifest, encoding="utf-8")
    (OUTPUT_DIR / "manifest.json").write_text(manifest, encoding="utf-8")

if __name__ == "__main__":
    main()


def render_map(df: pd.DataFrame, region_key: str, period_label: str, ref_str: str, out_files: list[Path]) -> None:
    cfg = REGIONS[region_key]
    lon_min, lon_max, lat_min, lat_max = cfg["extent"]
    sub = pd.DataFrame(columns=["lat", "lon", "anom"]) if df.empty else df[df["lon"].between(lon_min - 2, lon_max + 2) & df["lat"].between(lat_min - 2, lat_max + 2)]
    fig = plt.figure(figsize=(8.5, 6.2), dpi=140)
    ax = plt.axes(projection=ccrs.PlateCarree())
    ax.set_extent(cfg["extent"], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.OCEAN, facecolor="#eef3f8", zorder=0)
    ax.add_feature(cfeature.LAND, facecolor="#f7f7f7", zorder=1)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.7, edgecolor="#334155", zorder=4)
    ax.add_feature(cfeature.BORDERS, linewidth=0.5, edgecolor="#64748b", zorder=4)
    if len(sub) >= 6:
        gx = np.arange(lon_min, lon_max + cfg["res"], cfg["res"])
        gy = np.arange(lat_min, lat_max + cfg["res"], cfg["res"])
        grid_x, grid_y = np.meshgrid(gx, gy)
        smooth_r = 1.2 if region_key == "europa" else 0.35
        sigma = 3.2 if region_key == "europa" else 2.6
        dx = grid_x[..., None] - sub["lon"].values[None, None, :]
        dy = grid_y[..., None] - sub["lat"].values[None, None, :]
        w = 1.0 / (dx * dx + dy * dy + smooth_r) ** 1.2
        grid_z = gaussian_filter(np.sum(w * sub["anom"].values[None, None, :], axis=2) / np.sum(w, axis=2), sigma=sigma)
        levels = np.arange(-12.0, 13.0, 1.0)
        cf = ax.contourf(grid_x, grid_y, grid_z, levels=levels, cmap=plt.get_cmap("bwr"), extend="both", alpha=0.88, transform=ccrs.PlateCarree(), zorder=2)
        iso = np.arange(-12.0, 14.0, 2.0)
        cs = ax.contour(
            grid_x, grid_y, grid_z,
            levels=iso,
            colors=["#0f172a" if v == 0 else "#1e293b" for v in iso],
            linewidths=[1.25 if v == 0 else 1.0 for v in iso],
            transform=ccrs.PlateCarree(),
            zorder=3,
        )
        ax.set_title(f"{cfg['title']} — Anomalia {period_label} ({ref_str})", fontsize=12, fontweight="bold")
        ax.clabel(cs, inline=True, fontsize=7.5, fmt="%g")
        plt.colorbar(cf, ax=ax, orientation="horizontal", pad=0.04, shrink=0.82, ticks=iso).set_label("Anomalia termica (°C rispetto a 1991–2020)")
        ax.text(
        0.99, 0.015, "© https://progettoscienze.com",
        transform=ax.transAxes, ha="right", va="bottom",
        fontsize=8, color="#334155",
        bbox=dict(facecolor="white", alpha=0.72, edgecolor="none", pad=1.8),
        url="https://progettoscienze.com",
        zorder=6,
    )
    for path in out_files:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, bbox_inches="tight")
    plt.close(fig)

def main() -> None:
    now = datetime.now(timezone.utc)
    obs_date = now.strftime("%Y-%m-%d")
    sync_hour = (now.hour // 6) * 6
    ref_tag = f"{obs_date} {sync_hour:02d} UTC"
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        init_db(conn)
        combined = pd.concat([fetch_metar_europe(sync_hour), fetch_synop_europe(now, sync_hour)], ignore_index=True)
        if not combined.empty:
            conn.executemany(
                "INSERT OR REPLACE INTO daily_obs (obs_date, utc_hour, station_id, source, lat, lon, t_mean) VALUES (?, ?, ?, ?, ?, ?, ?)",
                [(obs_date, sync_hour, r.station_id, r.source, float(r.lat), float(r.lon), float(r.t_mean)) for r in combined.itertuples(index=False)],
            )
            conn.commit()
        ensure_normals(conn, combined, sync_hour)
        print(f"Stazioni osservate ({ref_tag}): {len(combined)}")
        day_dir = ARCHIVE_DIR / obs_date
        for pk, (pl, days) in PERIODS.items():
            anom_df = compute_anomalies(conn, now, days, sync_hour)
            print(f"Periodo {pk}: {len(anom_df)} stazioni confrontate")
            for rk in REGIONS:
                fn = f"{rk}_{pk}.png"
                render_map(anom_df, rk, pl, ref_tag, [day_dir / fn, OUTPUT_DIR / fn])
    dates = sorted([p.name for p in ARCHIVE_DIR.iterdir() if p.is_dir() and re.match(r"\d{4}-\d{2}-\d{2}", p.name)], reverse=True)
    manifest = json.dumps({"updated_utc": now.isoformat(), "dates": dates}, indent=2)
    (ARCHIVE_DIR / "manifest.json").write_text(manifest, encoding="utf-8")
    (OUTPUT_DIR / "manifest.json").write_text(manifest, encoding="utf-8")

if __name__ == "__main__":
    main()

