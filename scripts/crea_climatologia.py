import json
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

ARCHIVE_CSV = Path("archivio/estremi_giornalieri.csv")
CLIM_CSV = Path("archivio/climatologia_1991_2020.csv")

def fetch_json_with_retry(url: str, max_retries: int = 6) -> object:
    req = urllib.request.Request(url, headers={"User-Agent": "Mappameteo-Clim/1.0"})
    for attempt in range(max_retries):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503, 504) and attempt < max_retries - 1:
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                wait = int(retry_after) if retry_after and retry_after.isdigit() else 15 * (attempt + 1)
                print(f"HTTP {exc.code}, attendo {wait}s prima di riprovare...")
                time.sleep(wait)
                continue
            raise
    raise RuntimeError("Troppi tentativi falliti verso l'API storica.")

def main() -> None:
    CLIM_CSV.parent.mkdir(parents=True, exist_ok=True)
    obs = pd.read_csv(ARCHIVE_CSV, dtype={"id_stazione": str})
    stations = (
        obs.dropna(subset=["lat", "lon"])
        .drop_duplicates(subset=["id_stazione"])
        [["id_stazione", "lat", "lon"]]
        .reset_index(drop=True)
    )

    done_ids: set[str] = set()
    out_frames: list[pd.DataFrame] = []
    if CLIM_CSV.exists() and CLIM_CSV.stat().st_size > 0:
        existing = pd.read_csv(CLIM_CSV, dtype={"id_stazione": str})
        done_ids = set(existing["id_stazione"].unique())
        out_frames.append(existing)

    todo = stations[~stations["id_stazione"].isin(done_ids)].reset_index(drop=True)
    print(f"Stazioni da scaricare: {len(todo)} (già presenti: {len(done_ids)})")

    host = ".".join(["archive-api", "open-meteo", "com"])
    batch_size = 40

    for i in range(0, len(todo), batch_size):
        chunk = todo.iloc[i : i + batch_size]
        lats = ",".join(f"{v:.4f}" for v in chunk["lat"])
        lons = ",".join(f"{v:.4f}" for v in chunk["lon"])
        url = (
            f"https://{host}/v1/archive"
            f"?latitude={lats}&longitude={lons}"
            "&start_date=1991-01-01&end_date=2020-12-31"
            "&daily=temperature_2m_mean"
            "&timezone=Europe%2FRome"
        )
        payload = fetch_json_with_retry(url)
        items = payload if isinstance(payload, list) else [payload]

        batch_frames = []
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
            batch_frames.append(clim[["id_stazione", "doy", "tmean_clim"]])

        if batch_frames:
            out_frames.extend(batch_frames)
            pd.concat(out_frames, ignore_index=True).to_csv(CLIM_CSV, index=False)
            print(f"Progresso: {min(i + batch_size, len(todo))}/{len(todo)} stazioni")

        time.sleep(4.0)

    print("Climatologia 1991-2020 completata.")

if __name__ == "__main__":
    main()

