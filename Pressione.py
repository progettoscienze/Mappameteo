import csv
from datetime import datetime, timedelta, timezone
import io
import re
import requests

TIMEOUT = 25
HEADERS = {"User-Agent": "SynopticPressureMapper/1.1"}


def decode_wmo_slp(raw_report: str) -> float | None:
    """Estrae la pressione al livello del mare dal gruppo WMO 4PPPP (SYNOP, SHIP, BUOY)."""
    for token in raw_report.split():
        if re.fullmatch(r"4\d{4}", token) and token != "4////":
            val = int(token[1:]) / 10.0
            # Convenzione WMO: < 500 -> >= 1000.0 hPa (es. 0132 -> 1013.2)
            pressure = 1000.0 + val if val < 500.0 else 900.0 + val
            if 870.0 <= pressure <= 1085.0:
                return pressure
    return None


def fetch_ogimet_synop(
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
    ship: bool = False,
) -> list[dict]:
    """Scarica SYNOP terrestri oppure rapporti navali (ship=yes) da Ogimet."""
    now = datetime.now(timezone.utc)
    params = {
        "begin": (now - timedelta(hours=3)).strftime("%Y%m%d%H%M"),
        "end": now.strftime("%Y%m%d%H%M"),
        "lat": f"[{lat_min},{lat_max}]",
        "lon": f"[{lon_min},{lon_max}]",
        "geo": "yes",
        "format": "json",
    }
    if ship:
        params["ship"] = "yes"

    label = "SHIP" if ship else "SYNOP"
    records = []
    try:
        resp = requests.get(
            "https://ogimet.com",
            params=params,
            headers=HEADERS,
            timeout=TIMEOUT,
        )
        resp.raise_for_status()
        payload = resp.json()
    except Exception as exc:
        print(f"[{label}] Avviso download: {exc}")
        return records

    items = payload if isinstance(payload, list) else payload.get("synops", payload.get("data", []))
    for item in items:
        if not isinstance(item, dict):
            continue
        lat = item.get("latitude") if item.get("latitude") is not None else item.get("lat")
        lon = item.get("longitude") if item.get("longitude") is not None else item.get("lon")
        raw = item.get("report") or item.get("synop") or item.get("raw") or ""
        if lat is None or lon is None or not raw:
            continue
        slp = decode_wmo_slp(str(raw))
        if slp is not None:
            records.append(
                {
                    "lat": float(lat),
                    "lon": float(lon),
                    "slp": slp,
                    "source": label,
                }
            )
    return records


def fetch_ogimet_buoys(
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
) -> list[dict]:
    """Scarica i messaggi delle boe in formato CSV da getbuoy di Ogimet."""
    now = datetime.now(timezone.utc)
    params = {
        "begin": (now - timedelta(hours=3)).strftime("%Y%m%d%H%M"),
        "end": now.strftime("%Y%m%d%H%M"),
        "lat": f"[{lat_min},{lat_max}]",
        "lon": f"[{lon_min},{lon_max}]",
        "header": "yes",
        "lang": "en",
    }
    records = []
    try:
        resp = requests.get(
            "https://ogimet.com",
            params=params,
            headers=HEADERS,
            timeout=TIMEOUT,
        )
        resp.raise_for_status()
        reader = csv.DictReader(io.StringIO(resp.text))
    except Exception as exc:
        print(f"[BUOY] Avviso download: {exc}")
        return records

    for row in reader:
        try:
            lat = float(row["LATITUDE"])
            lon = float(row["LONGITUDE"])
            raw = row.get("REPORT") or ""
        except (KeyError, TypeError, ValueError):
            continue
        slp = decode_wmo_slp(raw)
        if slp is not None:
            records.append(
                {
                    "lat": lat,
                    "lon": lon,
                    "slp": slp,
                    "source": "BUOY",
                }
            )
    return records


def fetch_metar_tile(lat_min: float, lon_min: float, lat_max: float, lon_max: float) -> list[dict]:
    """Scarica METAR recenti per riquadro da AviationWeather.gov."""
    params = {
        "bbox": f"{lat_min},{lon_min},{lat_max},{lon_max}",
        "format": "json",
        "hours": 2,
    }
    records = []
    try:
        resp = requests.get(
            "https://aviationweather.gov/api/data/metar",
            params=params,
            headers=HEADERS,
            timeout=TIMEOUT,
        )
        resp.raise_for_status()
        data = resp.json()
    except Exception as exc:
        print(f"[METAR] Avviso riquadro ({lat_min},{lon_min},{lat_max},{lon_max}): {exc}")
        return records

    if not isinstance(data, list):
        return records

    for obs in data:
        lat = obs.get("lat")
        lon = obs.get("lon")
        slp = obs.get("slp") if obs.get("slp") is not None else obs.get("altim")
        if lat is None or lon is None or slp is None:
            continue
        try:
            p = float(slp)
            if 870.0 <= p <= 1085.0:
                records.append(
                    {
                        "lat": float(lat),
                        "lon": float(lon),
                        "slp": p,
                        "source": "METAR",
                    }
                )
        except (TypeError, ValueError):
            continue
    return records


def collect_observations(region_cfg: dict) -> tuple[list[dict], dict[str, int]]:
    """Unisce SYNOP, BUOY, SHIP e METAR deduplicando celle da 0.1°."""
    lat_min, lat_max = region_cfg["data_lat"]
    lon_min, lon_max = region_cfg["data_lon"]

    # Ordine di priorità: SYNOP -> BUOY -> SHIP -> METAR
    combined: list[dict] = []
    combined.extend(fetch_ogimet_synop(lat_min, lat_max, lon_min, lon_max, ship=False))
    combined.extend(fetch_ogimet_buoys(lat_min, lat_max, lon_min, lon_max))
    combined.extend(fetch_ogimet_synop(lat_min, lat_max, lon_min, lon_max, ship=True))

    step = region_cfg["tile_step"]
    lat = lat_min
    while lat < lat_max:
        next_lat = min(lat + step, lat_max)
        lon = lon_min
        while lon < lon_max:
            next_lon = min(lon + step, lon_max)
            combined.extend(fetch_metar_tile(lat, lon, next_lat, next_lon))
            lon = next_lon
        lat = next_lat

    dedup: dict[tuple[int, int], dict] = {}
    counts = {"SYNOP": 0, "BUOY": 0, "SHIP": 0, "METAR": 0}
    for rec in combined:
        key = (round(rec["lat"] * 10), round(rec["lon"] * 10))
        if key not in dedup:
            dedup[key] = rec
            counts[rec["source"]] += 1

    return list(dedup.values()), counts
