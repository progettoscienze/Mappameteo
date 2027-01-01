import json
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

ARCHIVE_CSV = Path("archivio/estremi_giornalieri.csv")
CLIM_CSV = Path("archivio/climatologia_1991_2020.csv")
MAX_SECONDS = 240

def fetch_json(url: str) -> object:
    req = urllib.request.Request(url, headers={"User-Agent": "Mappameteo-Clim/2.1"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503, 504) and attempt < 4:
                wait = 20 * (attempt + 1)
                print(f"HTTP {exc.code}, attendo {wait}s...", flush=True)
                time.sleep(wait)
                continue
            raise
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            if attempt < 4:
                wait = 10 * (attempt + 1)
                print(f"Timeout rete ({exc}), riprovo tra {wait}s...", flush=True)
                time.sleep(wait)
                continue
            raise
    raise RuntimeError("Limite tentativi raggiunto.")


def main() -> None:
    started = time.monotonic()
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
    print(f"Da scaricare: {len(todo)} (gia salvate: {len(done_ids)})", flush=True)

    host = ".".join(["archive-api", "open-meteo", "com"])
    batch_size = 10

    for i in range(0, len(todo), batch_size):
        if time.monotonic() - started > MAX_SECONDS:
            print("Limite tempo raggiunto: salvo il progresso sul repo.", flush=True)
            break

        chunk = todo.iloc[i : i + batch_size]
        lats = ",".join(f"{v:.4f}" for v in chunk["lat"])
        lons = ",".join(f"{v:.4f}" for v in chunk["lon"])
        url = (
            f"https://{host}/v1/archive"
            f"?latitude={lats}&longitude={lons}"
            "&start_date=2011-01-01&end_date=2020-12-31"
            "&daily=temperature_2m_mean"
            "&timezone=Europe%2FRome"
        )
        try:
            payload = fetch_json(url)
        except Exception as exc:
            print(f"Pausa anticipata per errore API ({exc}): salvo il progresso.", flush=True)
            break

        items = payload if isinstance(payload, list) else [payload]
        batch_frames = []
        for (_, st), item in zip(chunk.iterrows(), items):
            daily = item.get("daily") or {}
            dates = daily.get("time") or []
            means = daily.get("temperature_2m_mean") or []
            if not dates or not means:
                continue

            df = pd.DataFrame({"date": pd.to_datetime(dates), "tmean": means}).dropna()
            df["doy"] = df["date"].dt.day_of_year
            clim = df.groupby("doy", as_index=False)["tmean"].mean()
            clim["tmean_clim"] = clim["tmean"].rolling(11, min_periods=1, center=True).mean().round(2)
            clim["id_stazione"] = st["id_stazione"]
            batch_frames.append(clim[["id_stazione", "doy", "tmean_clim"]])

        if batch_frames:
            out_frames.extend(batch_frames)
            pd.concat(out_frames, ignore_index=True).to_csv(CLIM_CSV, index=False)
            print(f"Salvate {len(done_ids) + min(i + batch_size, len(todo))}/{len(stations)} stazioni", flush=True)

        time.sleep(3.0)

if __name__ == "__main__":
    main()


