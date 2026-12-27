"""
Carta sinottica automatica multi-livello su dati REALI GFS (AWS S3 0.25°, NOAA NOMADS 0.50°, Open-Meteo):
  - Nessun dato sintetico: se tutte le sorgenti reali falliscono termina con exit code != 0.
  - Dominio visibile: Mare del Labrador, Groenlandia, Nord Atlantico, Europa fino agli Urali
    (-72°W .. 68°E, 30°N .. 78°N), con griglia scaricata molto più ampia (-105°W .. 105°E,
    12°N .. 88°N) così le isobare MSLP (ogni 4 hPa) coprono tutta la mappa senza buchi.
  - Isoterme a 850 hPa a passo 10 °C (-30, -20, -10, 0, +10, +20, +30 °C) con scala degradante.
  - Barbe del vento al suolo (10 m) in nodi, bianche con contorno scuro sottile e più spesse.
  - Motore frontale multi-livello calibrato sul modello sinottico Met Office:
      1. Scarica da GFS 0.25° anche 925 hPa (T, RH, U, V), 700 hPa (T, RH, U, V) e
         spessore 1000-500 hPa (HGT 500 mb e HGT 1000 mb).
      2. Costruisce un campo termodinamico composito della bassa troposfera:
           tau = 0.25 * theta_e(925) + 0.50 * theta_e(850) + 0.25 * theta_e(700)
         che elimina le falsi allarmi superficiali/orografici e cattura i fronti continui
         sull'intero Atlantico, Europa e Russia.
      3. Estrae la linea frontale come zero-crossing di loc = grad(|grad(tau)|) . s sul lato
         caldo della fascia baroclina (equazione esatta di Hewson 1998, che produce CURVE
         APERTE CONTINUE come in Met Office invece di anelli chiusi), filtrata con:
           - gradiente termico composito |grad(tau)| sopra soglia sinottica
           - gradiente di spessore 1000-500 hPa |grad(DZ)|
           - TFP > 0 (lato caldo del fronte)
           - frontogenesi cinematica di Petterssen F >= -soglia (elimina frontolisi spuria)
      4. Classifica ogni tratto in:
           - occluso (magenta): presso minimi depressionari (< 1005 hPa) lungo la cresta calda
             in quota (laplaciano negativo di tau / TROWAL tra 850 e 700 hPa)
           - freddo (blu): avvezione termica fredda composita 925-700 hPa (vn > soglia)
           - caldo (rosso): avvezione termica calda composita 925-700 hPa (vn < -soglia)
           - stazionario (blu/rosso): avvezione debole (|vn| <= soglia)
      5. Unisce tratti collineari vicini (stitching), leviga con B-spline cubica e orienta
         triangoli e semicerchi nella direzione fisica di avanzamento.
"""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from scipy.interpolate import RegularGridInterpolator, splprep, splev
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter

try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    HAS_CARTOPY = True
except ImportError:
    HAS_CARTOPY = False

try:
    import metpy.calc as mpcalc
    from metpy.units import units
    from metpy.plots import ColdFront, WarmFront, OccludedFront, StationaryFront
    HAS_METPY = True
except ImportError:
    HAS_METPY = False


DOMINIO_LON = (-72.0, 68.0)
DOMINIO_LAT = (30.0, 78.0)

FETCH_LON = (-105.0, 105.0)
FETCH_LAT = (12.0, 88.0)

SCADENZE = [
    (0, "Analisi (T + 00 h)"),
    (24, "Previsione +24 h"),
    (48, "Previsione +48 h"),
]
MS_TO_KNOTS = 1.9438444924

ISOTERME_LIVELLI = [-30, -20, -10, 0, 10, 20, 30]
ISOTERME_COLORI = {
    -30: "#311b92",
    -20: "#1565c0",
    -10: "#29b6f6",
    0: "#1b263b",
    10: "#f59e0b",
    20: "#ea580c",
    30: "#991b1b",
}

TARGET_GRIB = {
    ("PRMSL", "mean sea level"),
    ("UGRD", "10 m above ground"),
    ("VGRD", "10 m above ground"),
    ("TMP", "925 mb"),
    ("RH", "925 mb"),
    ("UGRD", "925 mb"),
    ("VGRD", "925 mb"),
    ("TMP", "850 mb"),
    ("RH", "850 mb"),
    ("UGRD", "850 mb"),
    ("VGRD", "850 mb"),
    ("TMP", "700 mb"),
    ("RH", "700 mb"),
    ("UGRD", "700 mb"),
    ("VGRD", "700 mb"),
    ("HGT", "500 mb"),
    ("HGT", "1000 mb"),
}


def _parsa_indice_grib(testo_idx):
    righe = [r.strip() for r in testo_idx.splitlines() if r.strip()]
    voci = []
    for r in righe:
        parti = r.split(":")
        if len(parti) >= 5:
            voci.append((int(parti[1]), parti[3], parti[4]))

    ranges = []
    for i, (offset, var, lev) in enumerate(voci):
        if (var, lev) in TARGET_GRIB:
            fine = voci[i + 1][0] - 1 if i + 1 < len(voci) else ""
            ranges.append((offset, fine))
    return ranges


def _normalizza_ds(ds):
    lon_name = "longitude" if "longitude" in ds.coords else "lon"
    lat_name = "latitude" if "latitude" in ds.coords else "lat"
    lon_vals = ((ds[lon_name].values + 180.0) % 360.0) - 180.0
    ds = ds.assign_coords({lon_name: lon_vals}).sortby(lon_name).sortby(lat_name)
    return ds.sel(
        {
            lon_name: slice(FETCH_LON[0], FETCH_LON[1]),
            lat_name: slice(FETCH_LAT[0], FETCH_LAT[1]),
        }
    )


def _estrai_griglia_da_grib(percorso_grib):
    import cfgrib

    kw_base = {"backend_kwargs": {"indexpath": ""}}
    ds_925 = _normalizza_ds(
        cfgrib.open_dataset(percorso_grib, filter_by_keys={"typeOfLevel": "isobaricInhPa", "level": 925}, **kw_base)
    )
    ds_850 = _normalizza_ds(
        cfgrib.open_dataset(percorso_grib, filter_by_keys={"typeOfLevel": "isobaricInhPa", "level": 850}, **kw_base)
    )
    ds_700 = _normalizza_ds(
        cfgrib.open_dataset(percorso_grib, filter_by_keys={"typeOfLevel": "isobaricInhPa", "level": 700}, **kw_base)
    )
    ds_500 = _normalizza_ds(
        cfgrib.open_dataset(percorso_grib, filter_by_keys={"typeOfLevel": "isobaricInhPa", "level": 500}, **kw_base)
    )
    ds_1000 = _normalizza_ds(
        cfgrib.open_dataset(percorso_grib, filter_by_keys={"typeOfLevel": "isobaricInhPa", "level": 1000}, **kw_base)
    )
    ds_mslp = _normalizza_ds(
        cfgrib.open_dataset(percorso_grib, filter_by_keys={"typeOfLevel": "meanSea"}, **kw_base)
    )
    ds_10m = _normalizza_ds(
        cfgrib.open_dataset(percorso_grib, filter_by_keys={"typeOfLevel": "heightAboveGround", "level": 10}, **kw_base)
    )

    lon = ds_850["longitude"].values.astype(float)
    lat = ds_850["latitude"].values.astype(float)

    nome_p = "prmsl" if "prmsl" in ds_mslp.data_vars else list(ds_mslp.data_vars)[0]
    campo = {
        "T_925": ds_925["t"].values.astype(float) - 273.15,
        "RH_925": ds_925["r"].values.astype(float),
        "u_925": ds_925["u"].values.astype(float),
        "v_925": ds_925["v"].values.astype(float),
        "T_850": ds_850["t"].values.astype(float) - 273.15,
        "RH_850": ds_850["r"].values.astype(float),
        "u_850": ds_850["u"].values.astype(float),
        "v_850": ds_850["v"].values.astype(float),
        "T_700": ds_700["t"].values.astype(float) - 273.15,
        "RH_700": ds_700["r"].values.astype(float),
        "u_700": ds_700["u"].values.astype(float),
        "v_700": ds_700["v"].values.astype(float),
        "spessore_1000_500": ds_500["gh"].values.astype(float) - ds_1000["gh"].values.astype(float),
        "mslp": ds_mslp[nome_p].values.astype(float) / 100.0,
        "u_10": ds_10m["u10"].values.astype(float),
        "v_10": ds_10m["v10"].values.astype(float),
    }

    for ds in (ds_925, ds_850, ds_700, ds_500, ds_1000, ds_mslp, ds_10m):
        ds.close()
    return lon, lat, campo


def scarica_gfs_aws_s3(cartella_cache="cache_gfs"):
    """Scarica i 17 campi multi-livello GFS 0.25° dal bucket pubblico AWS S3 di NOAA."""
    cache = Path(cartella_cache)
    cache.mkdir(parents=True, exist_ok=True)

    adesso = datetime.now(timezone.utc) - timedelta(hours=3, minutes=30)
    ora_ciclo = (adesso.hour // 6) * 6
    base = adesso.replace(hour=ora_ciclo, minute=0, second=0, microsecond=0)
    candidati = [base - timedelta(hours=6 * k) for k in range(6)]

    for run_dt in candidati:
        ymd = run_dt.strftime("%Y%m%d")
        hh = run_dt.strftime("%H")
        try:
            dati = {}
            lon_ref = None
            lat_ref = None
            for ore, _ in SCADENZE:
                fhr = f"{ore:03d}"
                base_obj = f"https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{ymd}/{hh}/atmos/gfs.t{hh}z.pgrb2.0p25.f{fhr}"
                req_idx = Request(f"{base_obj}.idx", headers={"User-Agent": "Mozilla/5.0 Mappameteo"})
                with urlopen(req_idx, timeout=25) as resp:
                    testo_idx = resp.read().decode("utf-8", errors="ignore")
                ranges = _parsa_indice_grib(testo_idx)
                if len(ranges) < 17:
                    raise RuntimeError(f"Indice incompleto ({len(ranges)}/17 campi)")

                buffer = bytearray()
                for start, end in ranges:
                    hdr_range = f"bytes={start}-{end}" if end != "" else f"bytes={start}-"
                    req_part = Request(base_obj, headers={"User-Agent": "Mozilla/5.0 Mappameteo", "Range": hdr_range})
                    with urlopen(req_part, timeout=30) as resp:
                        buffer.extend(resp.read())

                file_grib = cache / f"aws_gfs_ml_{ymd}_{hh}_f{fhr}.grib2"
                file_grib.write_bytes(bytes(buffer))
                lon_full, lat_full, campo = _estrai_griglia_da_grib(file_grib)
                dati[ore] = {k: v[::2, ::2] for k, v in campo.items()}
                lon_ref = lon_full[::2]
                lat_ref = lat_full[::2]
            print(f"[OK] Scaricato GFS 0.25° multi-livello (925/850/700 hPa + 1000-500) — corsa {ymd} {hh} UTC")
            return lon_ref, lat_ref, dati, run_dt, "GFS 0.25° multi-livello (NOAA/AWS)"
        except Exception as exc:
            print(f"[INFO] AWS S3 corsa {ymd} {hh}Z non disponibile: {exc}", flush=True)
    raise RuntimeError("Nessuna corsa GFS recente disponibile su AWS S3.")


def scarica_gfs_nomads(cartella_cache="cache_gfs"):
    """Scarica i campi multi-livello GFS 0.50° dal filtro GRIB2 di NOAA NOMADS."""
    cache = Path(cartella_cache)
    cache.mkdir(parents=True, exist_ok=True)

    adesso = datetime.now(timezone.utc) - timedelta(hours=4)
    ora_ciclo = (adesso.hour // 6) * 6
    base = adesso.replace(hour=ora_ciclo, minute=0, second=0, microsecond=0)
    candidati = [base - timedelta(hours=6 * k) for k in range(6)]
    base_url = "https://nomads.ncep.noaa.gov/cgi-bin/filter_gfs_0p50.pl"

    for run_dt in candidati:
        ymd = run_dt.strftime("%Y%m%d")
        hh = run_dt.strftime("%H")
        try:
            dati = {}
            lon_ref = None
            lat_ref = None
            for ore, _ in SCADENZE:
                fhr = f"{ore:03d}"
                parametri = {
                    "dir": f"/gfs.{ymd}/{hh}/atmos",
                    "file": f"gfs.t{hh}z.pgrb2.0p50.f{fhr}",
                    "var_TMP": "on",
                    "var_RH": "on",
                    "var_UGRD": "on",
                    "var_VGRD": "on",
                    "var_PRMSL": "on",
                    "var_HGT": "on",
                    "lev_1000_mb": "on",
                    "lev_925_mb": "on",
                    "lev_850_mb": "on",
                    "lev_700_mb": "on",
                    "lev_500_mb": "on",
                    "lev_mean_sea_level": "on",
                    "lev_10_m_above_ground": "on",
                    "subregion": "",
                    "leftlon": str(FETCH_LON[0]),
                    "rightlon": str(FETCH_LON[1]),
                    "toplat": str(FETCH_LAT[1]),
                    "bottomlat": str(FETCH_LAT[0]),
                }
                url = f"{base_url}?{urlencode(parametri)}"
                req = Request(url, headers={"User-Agent": "Mozilla/5.0 Mappameteo"})
                file_grib = cache / f"nomads_gfs_ml_{ymd}_{hh}_f{fhr}.grib2"
                with urlopen(req, timeout=45) as resp:
                    contenuto = resp.read()
                if len(contenuto) < 80_000:
                    raise RuntimeError("Risposta GRIB2 incompleta")
                file_grib.write_bytes(contenuto)
                lon_ref, lat_ref, campo = _estrai_griglia_da_grib(file_grib)
                dati[ore] = campo
            print(f"[OK] Scaricato GFS 0.50° multi-livello da NOMADS — corsa {ymd} {hh} UTC")
            return lon_ref, lat_ref, dati, run_dt, "GFS 0.50° multi-livello (NOMADS)"
        except Exception as exc:
            print(f"[INFO] NOMADS corsa {ymd} {hh}Z non disponibile: {exc}", flush=True)
    raise RuntimeError("Nessuna corsa GFS recente disponibile su NOMADS.")


def scarica_open_meteo_griglia(passo_lon=4.0, passo_lat=3.2):
    """Riserva reale JSON Open-Meteo GFS multi-livello (925, 850, 700 hPa + spessore 1000-500)."""
    lon_c = np.arange(FETCH_LON[0], FETCH_LON[1] + 0.01, passo_lon)
    lat_c = np.arange(FETCH_LAT[0], FETCH_LAT[1] + 0.01, passo_lat)
    LON_C, LAT_C = np.meshgrid(lon_c, lat_c)
    punti_lat = LAT_C.ravel()
    punti_lon = LON_C.ravel()

    variabili = ",".join([
        "pressure_msl",
        "temperature_925hPa",
        "relative_humidity_925hPa",
        "wind_speed_925hPa",
        "wind_direction_925hPa",
        "temperature_850hPa",
        "relative_humidity_850hPa",
        "wind_speed_850hPa",
        "wind_direction_850hPa",
        "temperature_700hPa",
        "relative_humidity_700hPa",
        "wind_speed_700hPa",
        "wind_direction_700hPa",
        "geopotential_height_500hPa",
        "geopotential_height_1000hPa",
        "wind_speed_10m",
        "wind_direction_10m",
    ])

    chiavi = (
        "mslp",
        "T_925", "RH_925", "u_925", "v_925",
        "T_850", "RH_850", "u_850", "v_850",
        "T_700", "RH_700", "u_700", "v_700",
        "spessore_1000_500", "u_10", "v_10",
    )
    n_tot = len(punti_lat)
    dati_c = {ore: {k: np.empty(n_tot, dtype=float) for k in chiavi} for ore, _ in SCADENZE}
    run_dt = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)

    batch_size = 160
    for start in range(0, n_tot, batch_size):
        end = min(start + batch_size, n_tot)
        params = {
            "latitude": ",".join(f"{v:.2f}" for v in punti_lat[start:end]),
            "longitude": ",".join(f"{v:.2f}" for v in punti_lon[start:end]),
            "hourly": variabili,
            "wind_speed_unit": "ms",
            "forecast_days": "3",
            "timezone": "UTC",
        }
        url = f"https://api.open-meteo.com/v1/gfs?{urlencode(params)}"
        req = Request(url, headers={"User-Agent": "Mozilla/5.0 Mappameteo"})
        with urlopen(req, timeout=45) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        lista = payload if isinstance(payload, list) else [payload]

        for offset, item in enumerate(lista):
            idx = start + offset
            hourly = item["hourly"]
            if start == 0 and offset == 0:
                run_dt = datetime.fromisoformat(hourly["time"][0]).replace(tzinfo=timezone.utc)
            for ore, _ in SCADENZE:
                t_idx = min(ore, len(hourly["time"]) - 1)
                dati_c[ore]["mslp"][idx] = float(hourly["pressure_msl"][t_idx] or 1013.25)
                for lev in ("925", "850", "700"):
                    w = float(hourly[f"wind_speed_{lev}hPa"][t_idx] or 0.0)
                    d = np.deg2rad(float(hourly[f"wind_direction_{lev}hPa"][t_idx] or 0.0))
                    dati_c[ore][f"T_{lev}"][idx] = float(hourly[f"temperature_{lev}hPa"][t_idx] or 0.0)
                    dati_c[ore][f"RH_{lev}"][idx] = float(hourly[f"relative_humidity_{lev}hPa"][t_idx] or 50.0)
                    dati_c[ore][f"u_{lev}"][idx] = -w * np.sin(d)
                    dati_c[ore][f"v_{lev}"][idx] = -w * np.cos(d)
                z500 = float(hourly["geopotential_height_500hPa"][t_idx] or 5520.0)
                z1000 = float(hourly["geopotential_height_1000hPa"][t_idx] or 110.0)
                dati_c[ore]["spessore_1000_500"][idx] = z500 - z1000
                w10 = float(hourly["wind_speed_10m"][t_idx] or 0.0)
                d10 = np.deg2rad(float(hourly["wind_direction_10m"][t_idx] or 0.0))
                dati_c[ore]["u_10"][idx] = -w10 * np.sin(d10)
                dati_c[ore]["v_10"][idx] = -w10 * np.cos(d10)

    lon_fine = np.arange(FETCH_LON[0], FETCH_LON[1] + 0.01, 0.5)
    lat_fine = np.arange(FETCH_LAT[0], FETCH_LAT[1] + 0.01, 0.5)
    LON_F, LAT_F = np.meshgrid(lon_fine, lat_fine)
    punti_fine = np.column_stack([LAT_F.ravel(), LON_F.ravel()])

    dati = {}
    shape_c = (len(lat_c), len(lon_c))
    for ore, _ in SCADENZE:
        dati[ore] = {}
        for k, arr in dati_c[ore].items():
            interp = RegularGridInterpolator(
                (lat_c, lon_c),
                arr.reshape(shape_c),
                method="cubic",
                bounds_error=False,
                fill_value=None,
            )
            dati[ore][k] = interp(punti_fine).reshape(LON_F.shape)

    print(f"[OK] Scaricato GFS multi-livello da Open-Meteo — base {run_dt.strftime('%Y-%m-%d %H:%M UTC')}")
    return lon_fine, lat_fine, dati, run_dt, "GFS multi-livello (Open-Meteo)"


def scarica_dati_reali():
    errori = []
    for nome, fn in [
        ("AWS S3 GFS 0.25° multi-livello", scarica_gfs_aws_s3),
        ("NOAA NOMADS GFS 0.50° multi-livello", scarica_gfs_nomads),
        ("Open-Meteo GFS multi-livello", scarica_open_meteo_griglia),
    ]:
        try:
            return fn()
        except Exception as exc:
            errori.append(f"{nome}: {exc}")
            print(f"[WARN] Fallita sorgente {nome}: {exc}", flush=True)
    raise RuntimeError("Impossibile scaricare dati reali da tutte le sorgenti -> " + " | ".join(errori))


def calcola_theta_e_livello(T_c, RH_pct, pressione_hpa):
    if HAS_METPY:
        p = pressione_hpa * units.hPa
        T = T_c * units.degC
        Td = mpcalc.dewpoint_from_relative_humidity(T, np.clip(RH_pct, 1.0, 100.0) * units.percent)
        return mpcalc.equivalent_potential_temperature(p, T, Td).magnitude

    es = 6.112 * np.exp(17.67 * T_c / (T_c + 243.5))
    e = np.clip(RH_pct, 1.0, 100.0) / 100.0 * es
    r = 0.622 * e / (pressione_hpa - e)
    T_k = T_c + 273.15
    theta = T_k * (1000.0 / pressione_hpa) ** 0.2854
    return theta * np.exp((2.5e6 * r) / (1004.0 * T_k))


def _leviga_polilinea(seg, n_out=None):
    if len(seg) < 6:
        return seg
    dist = np.hypot(np.diff(seg[:, 0]), np.diff(seg[:, 1]))
    keep = np.concatenate([[True], dist > 1e-4])
    pts = seg[keep]
    if len(pts) < 6:
        return pts
    try:
        tck, _ = splprep([pts[:, 0], pts[:, 1]], s=1.4, k=3)
        if n_out is None:
            n_out = max(30, min(180, len(pts) * 2))
        u_new = np.linspace(0.0, 1.0, n_out)
        xs, ys = splev(u_new, tck)
        return np.column_stack([xs, ys])
    except Exception:
        return pts


def _orienta_simboli_metpy(seg, nx_m, ny_m, u_med, v_med, tipo):
    """
    MetPy disegna triangoli e semicerchi sul lato destro rispetto al verso da seg[0] a seg[-1],
    con normale destra (rx, ry) = (ty, -tx):
      - Fronte freddo: triangoli verso l'aria più calda (+grad(tau) = (nx_m, ny_m)).
      - Fronte caldo: semicerchi verso l'aria più fredda (-grad(tau) = (-nx_m, -ny_m)).
      - Fronte occluso / stazionario: lungo la direzione del vento composito (u_med, v_med).
    """
    if len(seg) < 2:
        return seg
    tx = float(seg[-1, 0] - seg[0, 0])
    ty = float(seg[-1, 1] - seg[0, 1])
    rx, ry = ty, -tx
    if tipo == "freddo":
        target_x, target_y = nx_m, ny_m
    elif tipo == "caldo":
        target_x, target_y = -nx_m, -ny_m
    else:
        target_x, target_y = u_med, v_med
    if (rx * target_x + ry * target_y) < 0.0:
        return seg[::-1].copy()
    return seg


def _unisci_segmenti_vicini(fronti, soglia_dist_deg=2.8):
    """Unisce tratti dello stesso tipo i cui estremi distano meno di soglia_dist_deg."""
    uniti = []
    for tipo, seg in fronti:
        agganciato = False
        for idx, (t_prev, s_prev) in enumerate(uniti):
            if t_prev != tipo:
                continue
            d_end_start = float(np.hypot(s_prev[-1, 0] - seg[0, 0], s_prev[-1, 1] - seg[0, 1]))
            d_end_end = float(np.hypot(s_prev[-1, 0] - seg[-1, 0], s_prev[-1, 1] - seg[-1, 1]))
            if d_end_start < soglia_dist_deg:
                uniti[idx] = (t_prev, np.vstack([s_prev, seg]))
                agganciato = True
                break
            if d_end_end < soglia_dist_deg:
                uniti[idx] = (t_prev, np.vstack([s_prev, seg[::-1]]))
                agganciato = True
                break
        if not agganciato:
            uniti.append((tipo, seg))
    return uniti


def _filtro_maggioranza(etichette, finestra=11):
    n = len(etichette)
    half = finestra // 2
    out = list(etichette)
    for i in range(n):
        blocco = etichette[max(0, i - half):min(n, i + half + 1)]
        out[i] = max(set(blocco), key=blocco.count)
    return out


def rileva_linee_frontali(lon, lat, campo, mslp_smooth=None, sigma=3.8, soglia_v=1.15):
    """
    Rilevamento frontale multi-livello (925, 850, 700 hPa + spessore 1000-500 hPa)
    secondo il metodo di localizzazione frontale di Hewson (1998):
      1. Campo scalare composito theta_e(925/850/700) filtrato a scala sinottica.
      2. Zero-crossing della derivata seconda direzionale:
           m = grad(|grad(tau)|) . (grad(tau) / |grad(tau)|) = 0
         con condizione d(m)/dn < 0 (massimo locale di |grad(tau)| spostato sul bordo caldo,
         cioè linee APERTE e CONTINUE lungo i rami frontali reali, mai bolle chiuse).
      3. Conferma tramite spessore 1000-500 hPa, frontogenesi di Petterssen e vorticità.
    """
    LON, LAT = np.meshgrid(lon, lat)

    if "T_925" in campo and "T_700" in campo:
        te_925 = calcola_theta_e_livello(campo["T_925"], campo["RH_925"], 925.0)
        te_850 = calcola_theta_e_livello(campo["T_850"], campo["RH_850"], 850.0)
        te_700 = calcola_theta_e_livello(campo["T_700"], campo["RH_700"], 700.0)
        theta_comp = 0.25 * te_925 + 0.50 * te_850 + 0.25 * te_700
        u_comp = 0.25 * campo["u_925"] + 0.50 * campo["u_850"] + 0.25 * campo["u_700"]
        v_comp = 0.25 * campo["v_925"] + 0.50 * campo["v_850"] + 0.25 * campo["v_700"]
    else:
        theta_comp = calcola_theta_e_livello(campo["T_850"], campo["RH_850"], 850.0)
        u_comp = campo["u_850"]
        v_comp = campo["v_850"]

    tau = gaussian_filter(theta_comp, sigma=sigma)
    u_s = gaussian_filter(u_comp, sigma=2.5)
    v_s = gaussian_filter(v_comp, sigma=2.5)

    cos_lat = np.clip(np.cos(np.deg2rad(LAT)), 0.14, 1.0)
    dlon_m = np.deg2rad(np.gradient(lon)) * 6_371_000.0 * cos_lat
    dlat_m = np.deg2rad(np.gradient(lat))[:, None] * 6_371_000.0

    dtau_dy, dtau_dx = np.gradient(tau)
    dtau_dx = dtau_dx / dlon_m
    dtau_dy = dtau_dy / dlat_m
    mag_grad = np.hypot(dtau_dx, dtau_dy)

    # Versore +n dal freddo verso il caldo
    nx = dtau_dx / (mag_grad + 1e-12)
    ny = dtau_dy / (mag_grad + 1e-12)

    dmag_dy, dmag_dx = np.gradient(mag_grad)
    dmag_dx = dmag_dx / dlon_m
    dmag_dy = dmag_dy / dlat_m

    # TFP di Hewson: massimo sul bordo caldo dove |grad(tau)| scende verso il settore caldo
    tfp = -(dmag_dx * nx + dmag_dy * ny)

    # Derivata di TFP lungo +n: vale 0 esattamente lungo l'asse del bordo caldo (curve aperte)
    dtfp_dy, dtfp_dx = np.gradient(gaussian_filter(tfp, sigma=1.3))
    asse_frontale = (dtfp_dx / dlon_m) * nx + (dtfp_dy / dlat_m) * ny

    # Gradiente dello spessore 1000-500 hPa (m/m) per confermare la natura baroclina sinottica
    if "spessore_1000_500" in campo:
        dz_s = gaussian_filter(campo["spessore_1000_500"], sigma=3.2)
        dz_dy, dz_dx = np.gradient(dz_s)
        grad_dz = np.hypot(dz_dx / dlon_m, dz_dy / dlat_m)
    else:
        grad_dz = np.full_like(mag_grad, 1.0e-4)

    # Laplaciano di tau (negativo sulla lingua calda TROWAL -> fronte occluso)
    d2x = np.gradient(dtau_dx, axis=1) / dlon_m
    d2y = np.gradient(dtau_dy, axis=0) / dlat_m
    lap_tau = gaussian_filter(d2x + d2y, sigma=1.8)

    # Frontogenesi 2D cinematica di Petterssen: F = -(nx^2 du/dx + ny^2 dv/dy + nx*ny*(du/dy + dv/dx)) * |grad(tau)|
    du_dy, du_dx = np.gradient(u_s)
    dv_dy, dv_dx = np.gradient(v_s)
    du_dx /= dlon_m
    du_dy /= dlat_m
    dv_dx /= dlon_m
    dv_dy /= dlat_m
    frontogenesi = -((nx ** 2) * du_dx + (ny ** 2) * dv_dy + nx * ny * (du_dy + dv_dx)) * mag_grad

    minimi_xy = []
    if mslp_smooth is not None:
        min_mask = (mslp_smooth == minimum_filter(mslp_smooth, size=23)) & (mslp_smooth < 1006.0)
        for iy, ix in zip(*np.where(min_mask)):
            minimi_xy.append((float(lon[ix]), float(lat[iy])))

    in_finestra = (
        (LON >= DOMINIO_LON[0] - 2.0)
        & (LON <= DOMINIO_LON[1] + 2.0)
        & (LAT >= DOMINIO_LAT[0] - 2.0)
        & (LAT <= DOMINIO_LAT[1] + 2.0)
    )
    groenlandia_interna = (LON > -52.0) & (LON < -25.0) & (LAT > 65.5) & (LAT < 77.5)
    p_ok = np.ones_like(mag_grad, dtype=bool) if mslp_smooth is None else (mslp_smooth < 1041.0)

    soglia_grad = max(9.5e-6, float(np.nanpercentile(mag_grad[in_finestra], 70)))
    soglia_dz = float(np.nanpercentile(grad_dz[in_finestra], 45))
    maschera = (
        in_finestra
        & (~groenlandia_interna)
        & p_ok
        & (mag_grad > soglia_grad)
        & (grad_dz > soglia_dz)
        & (tfp > 0.0)
        & (frontogenesi > -3.0e-10)
    )

    if not np.any(maschera):
        return []

    campo_zero = np.where(maschera, asse_frontale, np.nan)
    fig_tmp, ax_tmp = plt.subplots()
    cs = ax_tmp.contour(lon, lat, campo_zero, levels=[0.0])
    segmenti_raw = cs.allsegs[0] if cs.allsegs else []
    plt.close(fig_tmp)

    fronti_grezzi = []
    for seg in segmenti_raw:
        if len(seg) < 10:
            continue
        lunghezza_deg = float(np.sum(np.hypot(np.diff(seg[:, 0]), np.diff(seg[:, 1]))))
        if lunghezza_deg < 4.5:
            continue

        etichette_raw = []
        for px, py in seg:
            ix = int(np.clip(np.searchsorted(lon, px), 0, len(lon) - 1))
            iy = int(np.clip(np.searchsorted(lat, py), 0, len(lat) - 1))
            p_val = float(mslp_smooth[iy, ix]) if mslp_smooth is not None else 1013.0
            vicino_min = any(((px - mx) ** 2 + (py - my) ** 2) <= 13.5 ** 2 for mx, my in minimi_xy)

            if vicino_min and p_val < 1004.0 and lap_tau[iy, ix] < -8.5e-12:
                etichette_raw.append("occluso")
            else:
                vn = float(u_s[iy, ix] * nx[iy, ix] + v_s[iy, ix] * ny[iy, ix])
                if vn > soglia_v:
                    etichette_raw.append("freddo")
                elif vn < -soglia_v:
                    etichette_raw.append("caldo")
                else:
                    etichette_raw.append("stazionario")

        etichette = _filtro_maggioranza(etichette_raw, finestra=11)

        inizio = 0
        for i in range(1, len(seg) + 1):
            if i == len(seg) or etichette[i] != etichette[inizio]:
                tratto = seg[inizio:min(i + 1, len(seg))]
                inizio = i
                if len(tratto) < 7:
                    continue
                l_tratto = float(np.sum(np.hypot(np.diff(tratto[:, 0]), np.diff(tratto[:, 1]))))
                if l_tratto < 3.8:
                    continue
                tipo_tratto = etichette[max(0, i - 1)]
                fronti_grezzi.append((tipo_tratto, tratto))

    fronti_uniti = _unisci_segmenti_vicini(fronti_grezzi, soglia_dist_deg=2.8)
    fronti = []
    for tipo_tratto, tratto in fronti_uniti:
        tratto_smooth = _leviga_polilinea(tratto)
        ix_arr = np.clip(np.searchsorted(lon, tratto_smooth[:, 0]), 0, len(lon) - 1)
        iy_arr = np.clip(np.searchsorted(lat, tratto_smooth[:, 1]), 0, len(lat) - 1)
        nx_m = float(np.nanmean(nx[iy_arr, ix_arr]))
        ny_m = float(np.nanmean(ny[iy_arr, ix_arr]))
        u_med = float(np.nanmean(u_s[iy_arr, ix_arr]))
        v_med = float(np.nanmean(v_s[iy_arr, ix_arr]))
        tratto_orientato = _orienta_simboli_metpy(tratto_smooth, nx_m, ny_m, u_med, v_med, tipo_tratto)
        fronti.append((tipo_tratto, tratto_orientato))

    print(f"[INFO] Segmenti frontali multi-livello tracciati: {len(fronti)}", flush=True)
    return fronti


def _disegna_centri_barici(ax, lon, lat, mslp_smooth, kw_proj):
    finestra = 23
    min_mask = (mslp_smooth == minimum_filter(mslp_smooth, size=finestra)) & (mslp_smooth < 1014.0)
    max_mask = (mslp_smooth == maximum_filter(mslp_smooth, size=finestra)) & (mslp_smooth > 1018.0)

    for iy, ix in zip(*np.where(min_mask)):
        x, y = float(lon[ix]), float(lat[iy])
        if DOMINIO_LON[0] + 1.5 <= x <= DOMINIO_LON[1] - 1.5 and DOMINIO_LAT[0] + 1.5 <= y <= DOMINIO_LAT[1] - 1.5:
            val = int(round(mslp_smooth[iy, ix]))
            ax.text(
                x,
                y,
                f"B\n{val}",
                color="#b91c1c",
                fontsize=9.2,
                fontweight="bold",
                ha="center",
                va="center",
                zorder=8,
                bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "alpha": 0.82, "edgecolor": "none"},
                **kw_proj,
            )

    for iy, ix in zip(*np.where(max_mask)):
        x, y = float(lon[ix]), float(lat[iy])
        if DOMINIO_LON[0] + 1.5 <= x <= DOMINIO_LON[1] - 1.5 and DOMINIO_LAT[0] + 1.5 <= y <= DOMINIO_LAT[1] - 1.5:
            val = int(round(mslp_smooth[iy, ix]))
            ax.text(
                x,
                y,
                f"A\n{val}",
                color="#1d4ed8",
                fontsize=9.2,
                fontweight="bold",
                ha="center",
                va="center",
                zorder=8,
                bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "alpha": 0.82, "edgecolor": "none"},
                **kw_proj,
            )


def _elementi_legenda():
    return [
        Line2D([0], [0], color="#0044cc", lw=2.3, label="Fronte freddo"),
        Line2D([0], [0], color="#dc2626", lw=2.3, label="Fronte caldo"),
        Line2D([0], [0], color="#e11d9f", lw=2.3, label="Fronte occluso"),
        Line2D([0], [0], color="#475569", lw=1.9, ls="-.", label="Fronte stazionario"),
        Line2D([0], [0], color="#1f2937", lw=1.0, label="Isobare MSLP (4 hPa)"),
        Line2D([0], [0], color="#1565c0", lw=1.8, ls="--", label="Isoterme 850 hPa (-30..-10 °C)"),
        Line2D([0], [0], color="#1b263b", lw=2.1, ls="--", label="Isoterma 0 °C (850 hPa)"),
        Line2D([0], [0], color="#ea580c", lw=1.8, ls="--", label="Isoterme 850 hPa (+10..+30 °C)"),
    ]


def disegna_pannello(ax, lon, lat, campo, titolo, mostra_legenda=True):
    trasformazione = ccrs.PlateCarree() if HAS_CARTOPY else None
    kw_proj = {"transform": trasformazione} if HAS_CARTOPY else {}

    if HAS_CARTOPY:
        ax.set_extent([DOMINIO_LON[0], DOMINIO_LON[1], DOMINIO_LAT[0], DOMINIO_LAT[1]], crs=trasformazione)
        ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#b8c4a4", edgecolor="none", zorder=0)
        ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#6ea8cf", edgecolor="none", zorder=0)
        ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.65, edgecolor="#2f3e46", zorder=2)
        ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.35, edgecolor="#495057", zorder=2)
        gl = ax.gridlines(draw_labels=True, linewidth=0.35, color="#334155", alpha=0.35, linestyle=":")
        gl.top_labels = False
        gl.right_labels = False
    else:
        ax.set_xlim(DOMINIO_LON)
        ax.set_ylim(DOMINIO_LAT)
        ax.set_facecolor("#6ea8cf")
        ax.grid(True, linewidth=0.35, color="#334155", alpha=0.35, linestyle=":")
        ax.set_xlabel("Longitudine (°)")
        ax.set_ylabel("Latitudine (°)")

    t_smooth = gaussian_filter(campo["T_850"], sigma=1.1)
    for lv in ISOTERME_LIVELLI:
        col = ISOTERME_COLORI[lv]
        lw = 2.1 if lv == 0 else 1.65
        cs_t = ax.contour(
            lon,
            lat,
            t_smooth,
            levels=[lv],
            colors=[col],
            linewidths=[lw],
            linestyles="--",
            alpha=0.95,
            zorder=3,
            **kw_proj,
        )
        etichetta_iso = f"+{lv}°C" if lv > 0 else f"{lv}°C"
        ax.clabel(cs_t, fmt={lv: etichetta_iso}, fontsize=7.0, inline=True, inline_spacing=4)

    mslp_smooth = gaussian_filter(campo["mslp"], sigma=1.4)
    p_min = int(np.floor(np.nanmin(mslp_smooth) / 4.0) * 4) - 4
    p_max = int(np.ceil(np.nanmax(mslp_smooth) / 4.0) * 4) + 4
    livelli_p = np.arange(p_min, p_max + 1, 4)
    cs_p = ax.contour(
        lon,
        lat,
        mslp_smooth,
        levels=livelli_p,
        colors="#1f2937",
        linewidths=0.92,
        linestyles="-",
        zorder=4,
        **kw_proj,
    )
    ax.clabel(cs_p, levels=livelli_p, fmt="%d", fontsize=6.6, inline=True, inline_spacing=3)
    _disegna_centri_barici(ax, lon, lat, mslp_smooth, kw_proj)

    passo_lon = max(1, len(lon) // 34)
    passo_lat = max(1, len(lat) // 22)
    LON, LAT = np.meshgrid(lon, lat)
    lon_b = LON[::passo_lat, ::passo_lon]
    lat_b = LAT[::passo_lat, ::passo_lon]
    dentro = (
        (lon_b >= DOMINIO_LON[0] - 2.0)
        & (lon_b <= DOMINIO_LON[1] + 2.0)
        & (lat_b >= DOMINIO_LAT[0] - 2.0)
        & (lat_b <= DOMINIO_LAT[1] + 2.0)
    )
    u_kt = np.where(dentro, campo["u_10"][::passo_lat, ::passo_lon] * MS_TO_KNOTS, np.nan)
    v_kt = np.where(dentro, campo["v_10"][::passo_lat, ::passo_lon] * MS_TO_KNOTS, np.nan)
    barbs = ax.barbs(
        lon_b,
        lat_b,
        u_kt,
        v_kt,
        length=6.0,
        linewidth=1.15,
        barbcolor="#ffffff",
        flagcolor="#ffffff",
        sizes={"emptybarb": 0.14, "spacing": 0.18, "height": 0.48},
        zorder=5,
        **kw_proj,
    )
    barbs.set_path_effects([pe.Stroke(linewidth=1.9, foreground="#1e293b", alpha=0.55), pe.Normal()])

    fronti = rileva_linee_frontali(lon, lat, campo, mslp_smooth=mslp_smooth)
    for tipo, seg in fronti:
        if tipo == "freddo":
            effetti = [ColdFront(size=7.0, spacing=1.75)] if HAS_METPY else None
            ax.plot(seg[:, 0], seg[:, 1], color="#0044cc", linewidth=2.2, path_effects=effetti, zorder=6, **kw_proj)
        elif tipo == "caldo":
            effetti = [WarmFront(size=7.0, spacing=1.75)] if HAS_METPY else None
            ax.plot(seg[:, 0], seg[:, 1], color="#dc2626", linewidth=2.2, path_effects=effetti, zorder=6, **kw_proj)
        elif tipo == "occluso":
            effetti = [OccludedFront(size=7.0, spacing=1.75)] if HAS_METPY else None
            ax.plot(seg[:, 0], seg[:, 1], color="#e11d9f", linewidth=2.2, path_effects=effetti, zorder=6, **kw_proj)
        else:
            effetti = [StationaryFront(size=6.2, spacing=1.75)] if HAS_METPY else None
            ax.plot(seg[:, 0], seg[:, 1], color="#475569", linewidth=1.9, path_effects=effetti, zorder=6, **kw_proj)

    if mostra_legenda:
        ax.legend(handles=_elementi_legenda(), loc="lower left", fontsize=6.9, framealpha=0.92, ncol=2)

    ax.set_title(titolo, fontsize=10.2, fontweight="bold", pad=12)


def genera_tre_mappe(cartella_output="mappe_fronti"):
    out = Path(cartella_output)
    out.mkdir(parents=True, exist_ok=True)

    lon, lat, dati, run_dt, sorgente = scarica_dati_reali()

    proiezione = (
        ccrs.LambertConformal(
            central_longitude=-2.0,
            central_latitude=55.0,
            standard_parallels=(40.0, 68.0),
        )
        if HAS_CARTOPY
        else None
    )
    run_str = run_dt.strftime("%d/%m/%Y %H:%M UTC")

    for ore, etichetta in SCADENZE:
        val_str = (run_dt + timedelta(hours=ore)).strftime("%d/%m/%Y %H:%M UTC")
        titolo = f"{sorgente} | Emissione: {run_str} | Valida: {val_str} ({etichetta})"
        fig, ax = plt.subplots(figsize=(12.4, 7.3), dpi=160, subplot_kw={"projection": proiezione} if HAS_CARTOPY else {})
        disegna_pannello(ax, lon, lat, dati[ore], titolo, mostra_legenda=True)
        fig.tight_layout()
        fig.savefig(out / f"fronti_t{ore:02d}h.png", dpi=160)
        plt.close(fig)

    fig, assi = plt.subplots(1, 3, figsize=(22.8, 6.8), dpi=150, subplot_kw={"projection": proiezione} if HAS_CARTOPY else {})
    for ax, (ore, etichetta) in zip(assi, SCADENZE):
        val_str = (run_dt + timedelta(hours=ore)).strftime("%d/%m %H UTC")
        disegna_pannello(ax, lon, lat, dati[ore], f"{etichetta} — Valida {val_str}", mostra_legenda=False)
    fig.legend(handles=_elementi_legenda(), loc="lower center", ncol=4, fontsize=8.0, framealpha=0.92)
    fig.suptitle(
        f"Fronti multi-livello, MSLP (hPa), barbe vento 10 m (kt) e isoterme 850 hPa — {sorgente} (Emissione {run_str})",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0.06, 1, 0.94])
    fig.savefig(out / "fronti_analisi_24h_48h.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    try:
        genera_tre_mappe()
    except Exception as exc:
        print(f"[ERRORE FATALE] {exc}", file=sys.stderr)
        sys.exit(1)






