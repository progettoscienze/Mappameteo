from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import meteostat as ms
import numpy as np
import pandas as pd

ROME_TZ = ZoneInfo("Europe/Rome")
OUT_DIR = Path("output")
ARCHIVE_CSV = Path("archivio/estremi_giornalieri.csv")
ARCHIVE_JSON = Path("archivio/estremi_giornalieri.json")
OUT_DIR.mkdir(parents=True, exist_ok=True)
ARCHIVE_CSV.parent.mkdir(parents=True, exist_ok=True)

ITALY_CENTERS = [
    (45.6, 8.2), (45.6, 11.4), (45.8, 13.3),
    (44.4, 9.2), (44.4, 11.4), (43.5, 11.2), (43.4, 13.3),
    (42.0, 12.4), (41.8, 14.3), (40.8, 14.5), (41.0, 16.8),
    (39.6, 16.2), (38.2, 15.6), (37.6, 13.8), (40.2, 9.1),
]

EUROPE_CENTERS = ITALY_CENTERS + [
    (52.5, -1.5), (48.8, 2.3), (44.8, 0.5), (43.6, 5.2),
    (40.4, -3.7), (38.7, -9.1), (37.4, -5.9),
    (50.8, 4.4), (52.3, 5.2), (47.2, 8.2), (48.2, 16.3),
    (52.5, 13.4), (48.2, 11.5), (50.1, 14.4), (52.2, 21.0),
    (55.7, 12.6), (59.3, 18.0), (60.2, 24.9),
    (47.5, 19.0), (44.4, 26.1), (42.7, 23.3), (38.0, 23.7),
]

def discover_stations(centers: list[tuple[float, float]], radius_m: int, limit_per_point: int) -> pd.DataFrame:
    frames = []
    for lat, lon in centers:
        try:
            near = ms.nearby(ms.Point(lat, lon), radius=radius_m, limit=limit_per_point)
        except Exception as exc:
            print(f"Errore nearby ({lat}, {lon}): {exc}")
            continue
        if near is None or near.empty:
            continue
        chunk = near.reset_index()
        if "id" not in chunk.columns:
            chunk = chunk.rename(columns={chunk.columns[0]: "id"})
        frames.append(chunk)

    if not frames:
        return pd.DataFrame(columns=["id", "name", "latitude", "longitude"])

    all_st = pd.concat(frames, ignore_index=True)
    all_st["id"] = all_st["id"].astype(str)
    all_st = all_st.drop_duplicates(subset=["id"]).dropna(subset=["latitude", "longitude"])
    return all_st.reset_index(drop=True)

def fetch_dense_observations(stations_df: pd.DataFrame, batch_size: int = 35) -> pd.DataFrame:
    if stations_df.empty:
        print("Nessuna stazione trovata.")
        return pd.DataFrame()

    now_utc = datetime.now(timezone.utc)
    today_rome = now_utc.astimezone(ROME_TZ).date()
    start_utc = (now_utc - timedelta(hours=24)).replace(tzinfo=None)
    end_utc = now_utc.replace(tzinfo=None)

    meta = stations_df.set_index("id")[["name", "latitude", "longitude"]].to_dict("index")
    ids = list(meta.keys())
    rows = []

    for i in range(0, len(ids), batch_size):
        batch_ids = ids[i : i + batch_size]
        batch_stations = [ms.Station(id=sid) for sid in batch_ids]
        df = None
        for use_model in (False, True):
            try:
                cand = ms.hourly(batch_stations, start_utc, end_utc, model=use_model).fetch()
            except Exception as exc:
                print(f"Errore batch {i} (model={use_model}): {exc}")
                cand = None
            if cand is not None and not cand.empty and "temp" in cand.columns:
                df = cand
                break

        if df is None or df.empty:
            continue

        df = df.dropna(subset=["temp"]).reset_index()
        if df.empty:
            continue

        cols_lower = {c.lower(): c for c in df.columns}
        station_col = cols_lower.get("station", df.columns[0])
        time_col = cols_lower.get("time", df.columns[1] if len(df.columns) > 1 else df.columns[0])

        df["local_time"] = pd.to_datetime(df[time_col], utc=True).dt.tz_convert(ROME_TZ)

        for sid, grp in df.groupby(station_col):
            sid_str = str(sid)
            if sid_str not in meta:
                continue
            grp = grp.sort_values("local_time")
            today_grp = grp[grp["local_time"].dt.date == today_rome]
            ref_grp = today_grp if not today_grp.empty else grp

            temp_now = float(grp["temp"].iloc[-1])
            tmin = float(ref_grp["temp"].min())
            tmax = float(ref_grp["temp"].max())
            info = meta[sid_str]

            rows.append(
                {
                    "data": today_rome.isoformat(),
                    "id_stazione": sid_str,
                    "stazione": str(info["name"]),
                    "lat": float(info["latitude"]),
                    "lon": float(info["longitude"]),
                    "temp_attuale_c": round(temp_now, 1),
                    "ora_locale": grp["local_time"].iloc[-1].strftime("%H:%M"),
                    "tmin_c": round(tmin, 1),
                    "tmax_c": round(tmax, 1),
                }
            )

    print(f"Stazioni con temperatura valida: {len(rows)}")
    return pd.DataFrame(rows)

def plot_dense_map(df: pd.DataFrame, extent: list[float], title: str, out_path: Path, min_label_deg: float) -> None:
    fig = plt.figure(figsize=(11, 8.5), dpi=160)
    ax = plt.axes(projection=ccrs.PlateCarree())
    ax.set_extent(extent, crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND, facecolor="#f1efe9")
    ax.add_feature(cfeature.OCEAN, facecolor="#d7e7f7")
    ax.add_feature(cfeature.COASTLINE, linewidth=0.65, edgecolor="#475569")
    ax.add_feature(cfeature.BORDERS, linewidth=0.45, edgecolor="#64748b")

    if not df.empty and {"lon", "lat", "temp_attuale_c"}.issubset(df.columns):
        sub = df[
            (df["lon"] >= extent[0])
            & (df["lon"] <= extent[1])
            & (df["lat"] >= extent[2])
            & (df["lat"] <= extent[3])
        ].copy()
    else:
        sub = pd.DataFrame()

    if not sub.empty:
        sc = ax.scatter(
            sub["lon"],
            sub["lat"],
            c=sub["temp_attuale_c"],
            cmap="RdYlBu_r",
            vmin=-10,
            vmax=35,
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
                    f"{r['temp_attuale_c']:.0f}°",
                    fontsize=6.2,
                    fontweight="bold",
                    ha="center",
                    va="center",
                    color="#0f172a",
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.72),
                    zorder=5,
                    transform=ccrs.PlateCarree(),
                )

        plt.colorbar(sc, ax=ax, shrink=0.68, pad=0.025, label="Temperatura (°C)")

    stamp = datetime.now(ROME_TZ).strftime("%d/%m/%Y %H:%M %Z")
    ax.set_title(f"{title} ({len(sub)} stazioni) — {stamp}", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

def update_archive(df: pd.DataFrame) -> None:
    cols = ["data", "id_stazione", "stazione", "lat", "lon", "tmin_c", "tmax_c"]
    if df.empty:
        if not ARCHIVE_CSV.exists():
            pd.DataFrame(columns=cols).to_csv(ARCHIVE_CSV, index=False)
        if not ARCHIVE_JSON.exists():
            ARCHIVE_JSON.write_text("[]", encoding="utf-8")
        return

    current = df[cols].copy()
    if ARCHIVE_CSV.exists():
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
    it_meta = discover_stations(ITALY_CENTERS, radius_m=150_000, limit_per_point=25)
    eu_meta = discover_stations(EUROPE_CENTERS, radius_m=220_000, limit_per_point=25)
    all_meta = (
        pd.concat([it_meta, eu_meta], ignore_index=True)
        .drop_duplicates(subset=["id"])
        .reset_index(drop=True)
    )
    print(f"Stazioni candidate scoperte: {len(all_meta)}")

    obs = fetch_dense_observations(all_meta)

    plot_dense_map(
        obs,
        [6.0, 19.0, 36.2, 47.4],
        "Rete Stazioni Italia",
        OUT_DIR / "italia_temp.png",
        min_label_deg=0.65,
    )
    plot_dense_map(
        obs,
        [-11.0, 32.0, 35.0, 62.5],
        "Rete Stazioni Europa",
        OUT_DIR / "europa_temp.png",
        min_label_deg=2.2,
    )
    update_archive(obs)

if __name__ == "__main__":
    main()



