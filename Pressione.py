from datetime import datetime, timedelta, timezone
import re
import requests

TIMEOUT = 25
HEADERS = {"User-Agent": "SynopticPressureMapper/1.0"}


def decode_synop_slp(raw_report: str) -> float | None:
    """Estrae la pressione ridotta al livello del mare dal gruppo WMO 4PPPP."""
    tokens = raw_report.split()
    for token in tokens:
        if re.fullmatch(r"4\d{4}", token) and token != "4////":
            val = int(token[1:]) / 10.0
            # Convenzione WMO: valori < 500 indicano >= 1000.0 hPa (es. 0132 -> 1013.2)
            pressure = 1000.0 + val if val < 500.0 else 900.0 + val
            if 870.0 <= pressure <= 1085.0:
                return pressure
    return None


def fetch_synop(lat_min: float, lat_max: float, lon_min: float, lon_max: float) -> list[dict]:
    """Scarica gli ultimi SYNOP con coordinate geografiche da Ogimet."""
    now = datetime.now(timezone.utc)
    begin = (now - timedelta(hours=3)).strftime("%Y%m%d%H%M")
    end = now.strftime("%Y%m%d%H%M")

    url = "https://ogimet.com"
    params = {
        "begin": begin,
        "end": end,
        "lat": f"[{lat_min},{lat_max}]",
        "lon": f"[{lon_min},{lon_max}]",
        "geo": "yes",
        "format": "json",
    }

    records = []
    try:
        resp = requests.get(url, params=params, headers=HEADERS, timeout=TIMEOUT)
        resp.raise_for_status()
        payload = resp.json()
    except Exception as exc:
        print(f"[SYNOP] Avviso download: {exc}")
        return records

    items = payload if isinstance(payload, list) else payload.get("synops", payload.get("data", []))
    for item in items:
        if not isinstance(item, dict):
            continue
        lat = item.get("latitude") or item.get("lat")
        lon = item.get("longitude") or item.get("lon")
        raw = item.get("report") or item.get("synop") or item.get("raw") or ""
        if lat is None or lon is None or not raw:
            continue
        slp = decode_synop_slp(str(raw))
        if slp is not None:
            records.append(
                {
                    "lat": float(lat),
                    "lon": float(lon),
                    "slp": slp,
                    "source": "SYNOP",
                }
            )
    return records


def fetch_metar_tile(lat_min: float, lon_min: float, lat_max: float, lon_max: float) -> list[dict]:
    """Scarica METAR recenti per un riquadro geografico da AviationWeather.gov."""
    url = "https://aviationweather.gov/api/data/metar"
    params = {
        "bbox": f"{lat_min},{lon_min},{lat_max},{lon_max}",
        "format": "json",
        "hours": 2,
    }
    records = []
    try:
        resp = requests.get(url, params=params, headers=HEADERS, timeout=TIMEOUT)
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
        slp = obs.get("slp")
        if slp is None:
            # Fallback sul QNH (altim in hPa nell'API JSON v4) se slp manca
            slp = obs.get("altim")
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


def collect_observations(region_cfg: dict) -> list[dict]:
    """Combina SYNOP e METAR deduplicando le stazioni quasi coincidenti."""
    lat_min, lat_max = region_cfg["data_lat"]
    lon_min, lon_max = region_cfg["data_lon"]

    combined = fetch_synop(lat_min, lat_max, lon_min, lon_max)

    # Suddivisione in tasselli per rispettare il limite di voci per chiamata API
    lat_step = region_cfg["tile_step"]
    lon_step = region_cfg["tile_step"]
    lat = lat_min
    while lat < lat_max:
        next_lat = min(lat + lat_step, lat_max)
        lon = lon_min
        while lon < lon_max:
            next_lon = min(lon + lon_step, lon_max)
            combined.extend(fetch_metar_tile(lat, lon, next_lat, next_lon))
            lon = next_lon
        lat = next_lat

    # Deduplica su celle da 0.1° dando priorità ai SYNOP (già inseriti per primi)
    dedup: dict[tuple[int, int], dict] = {}
    for rec in combined:
        key = (round(rec["lat"] * 10), round(rec["lon"] * 10))
        if key not in dedup:
            dedup[key] = rec
    return list(dedup.values())
