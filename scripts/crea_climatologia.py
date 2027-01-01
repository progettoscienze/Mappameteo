import json
import time
import urllib.request
from pathlib import Path

import pandas as pd

ARCHIVE_CSV = Path("archivio/estremi_giornalieri.csv")
CLIM_CSV = Path("archivio/climatologia_1991_2020.csv")

def main() -> None:
    obs = pd.read_csv(ARCHIVE_CSV, dtype={"id_stazione": str})
    stations = (
        obs.dropna(subset=["lat", "lon"])
        .drop_duplicates(subset=["id_stazione"])
        [["id_stazione", "lat", "lon"]]
        .reset_index(drop=True)
    )

    host = ".".join(["archive-api", "open-meteo", "com"])
    out_frames = []
    batch_size = 20

    for i in range(0, len(stations), batch_size):
        chunk = stations.iloc[i : i + batch_size]
        lats = ",".join(f"{v:.4f}" for v in chunk["lat"])
        lons = ",".join(f"{v:.4f}" for v in chunk["lon"])
        url = (
            f"https://{host}/v1/archive"
            f"?latitude={lats}&longitude={lons}"
            "&start_date=1991-01-01&end_date=2020-12-31"
            "&daily=temperature_2m_mean"
            "&timezone=Europe%2FRome"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "Mappameteo-Clim/1.0"})
        with urllib.request.urlopen(req, timeout=90) as resp:
            payload = json.loads(resp.read().decode("utf-8"))

        items = payload if isinstance(payload, list) else [payload]
        for (_, st), item in zip(chunk.iterrows(), items):
            daily = item.get("daily") or {}
            dates = daily.get("time") or []
            means = daily.get("temperature_2m_mean") or []
            if not dates or not means:
                continue

            df = pd.DataFrame({"date": pd.to_datetime(dates), "tmean": means}).dropna()
            df["doy"] = df["date"].dt.dayofyear
            clim = df.groupby("doy", as_index=False)["tmean"].mean()
            clim["id_stazione"] = st["id_stazione"]
            clim["tmean_clim"] = clim["tmean"].round(2)
            out_frames.append(clim[["id_stazione", "doy", "tmean_clim"]])

        time.sleep(1.0)

    if out_frames:
        full = pd.concat(out_frames, ignore_index=True)
        full.to_csv(CLIM_CSV, index=False)
        print(f"Climatologia salvata: {len(full)} righe")

if __name__ == "__main__":
    main()
