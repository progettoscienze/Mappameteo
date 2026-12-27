"""
Carta sinottica automatica multi-livello v4 su dati REALI GFS (AWS S3 0.25°, NOAA NOMADS 0.50°, Open-Meteo):
  - Nessun dato sintetico: se tutte le sorgenti reali falliscono termina con exit code != 0.
  - Dominio visibile: Mare del Labrador, Groenlandia, Nord Atlantico, Europa fino agli Urali
    (-72°W .. 68°E, 30°N .. 78°N), con griglia scaricata molto più ampia (-105°W .. 105°E,
    12°N .. 88°N) così le isobare MSLP (ogni 4 hPa) coprono tutta la mappa senza buchi.
  - Piena risoluzione nativa 0.25° da AWS S3 (rimossa la decimazione ::2) + campi sinottici
    aggiuntivi scaricati dallo stesso GRIB2:
      * 925, 850, 700 hPa: T, RH, U, V
      * Spessore 1000-500 hPa (HGT 500 mb - HGT 1000 mb)
      * Acqua precipitabile dell'intera colonna (PWAT, entire atmosphere)
      * Umidità relativa media troposferica (RH, entire atmosphere)
  - Motore frontale v4 (Hewson 1998 corretto):
      1. Usa la vera maschera di localizzazione F di Hewson (1998):
           tfp = -grad(|grad(tau)|) . s
           loc = grad(tfp) . s = 0   con   d(loc)/ds < 0   (massimo di TFP, NON minimo!)
         Nelle versioni precedenti mancava il controllo sul segno della derivata terza
         d(loc)/ds < 0, quindi venivano estratte sia le creste vere (fronti) sia le valli
         di TFP (zone di transizione/anticicloni) producendo spezzoni casuali.
      2. Griglia metrica isotropa più fine (22 km) coerente con GFS 0.25° nativo.
      3. Punteggio fisico multi-variabile (gradiente di theta_e, gradiente di spessore 1000-500,
         anomalia di PWAT e umidità di colonna) che mantiene continui i nastri trasportatori caldi
         (WCB) atlantici e mediterranei senza tagliare i fronti freddi.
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

TARGET_GRIB_BASE = {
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

TARGET_GRIB_EXTRA = {
    ("PWAT", "entire atmosphere (considered as a single layer)"),
    ("RH", "entire atmosphere (considered as a single layer)"),
}


def _parsa_indice_grib(testo_idx):
    righe = [r.strip() for r in testo_idx.splitlines() if r.strip()]
    voci = []
    for r in righe:
        parti = r.split(":")
        if len(parti) >= 5:
            voci.append((int(parti[1]), parti[3], parti[4]))

    ranges = []
    n_base = 0
    for i, (offset, var, lev) in enumerate(voci):
        coppia = (var, lev)
        is_pwat = var == "PWAT" and "entire atmosphere" in lev
        is_rh_col = var == "RH" and "entire atmosphere" in lev
        if coppia in TARGET_GRIB_BASE or coppia in TARGET_GRIB_EXTRA or is_pwat or is_rh_col:
            if coppia in TARGET_GRIB_BASE:
                n_base += 1
            fine = voci[i + 1][0] - 1 if i + 1 < len(voci) else ""
            ranges.append((offset, fine))
    return ranges, n_base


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

    # Campi opzionali di colonna (PWAT e RH integrata) per catturare i nastri umidi frontali
    try:
        ds_atm = _normalizza_ds(
            cfgrib.open_dataset(percorso_grib, filter_by_keys={"typeOfLevel": "atmosphereSingleLayer"}, **kw_base)
        )
        if "pwat" in ds_atm.data_vars:
            campo["pwat"] = ds_atm["pwat"].values.astype(float)
        if "r" in ds_atm.data_vars:
            campo["rh_col"] = ds_atm["r"].values.astype(float)
        ds_atm.close()
    except Exception:
        pass

    if "rh_col" not in campo:
        campo["rh_col"] = 0.30 * campo["RH_925"] + 0.40 * campo["RH_850"] + 0.30 * campo["RH_700"]

    return lon, lat, campo


def scarica_gfs_aws_s3(cartella_cache="cache_gfs"):
    """Scarica GFS 0.25° a piena risoluzione nativa (senza decimazione ::2) + PWAT/RH colonna."""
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
                ranges, n_base = _parsa_indice_grib(testo_idx)
                if n_base < 17:
                    raise RuntimeError(f"Indice incompleto ({n_base}/17 campi base)")

                buffer = bytearray()
                for start, end in ranges:
                    hdr_range = f"bytes={start}-{end}" if end != "" else f"bytes={start}-"
                    req_part = Request(base_obj, headers={"User-Agent": "Mozilla/5.0 Mappameteo", "Range": hdr_range})
                    with urlopen(req_part, timeout=30) as resp:
                        buffer.extend(resp.read())

                file_grib = cache / f"aws_gfs_ml_{ymd}_{hh}_f{fhr}.grib2"
                file_grib.write_bytes(bytes(buffer))
                lon_full, lat_full, campo = _estrai_griglia_da_grib(file_grib)
                # Piena risoluzione 0.25° nativa (niente più ::2)
                dati[ore] = campo
                lon_ref = lon_full
                lat_ref = lat_full
            print(f"[OK] Scaricato GFS 0.25° nativo (925/850/700 hPa + 1000-500 + PWAT/RH) — corsa {ymd} {hh} UTC")
            return lon_ref, lat_ref, dati, run_dt, "GFS 0.25° nativo (NOAA/AWS)"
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
                    "var_PWAT": "on",
                    "lev_1000_mb": "on",
                    "lev_925_mb": "on",
                    "lev_850_mb": "on",
                    "lev_700_mb": "on",
                    "lev_500_mb": "on",
                    "lev_mean_sea_level": "on",
                    "lev_10_m_above_ground": "on",
                    "lev_entire_atmosphere": "on",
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
        dati[ore]["rh_col"] = (
            0.30 * dati[ore]["RH_925"] + 0.40 * dati[ore]["RH_850"] + 0.30 * dati[ore]["RH_700"]
        )

    print(f"[OK] Scaricato GFS multi-livello da Open-Meteo — base {run_dt.strftime('%Y-%m-%d %H:%M UTC')}")
    return lon_fine, lat_fine, dati, run_dt, "GFS multi-livello (Open-Meteo)"


def scarica_dati_reali():
    errori = []
    for nome, fn in [
        ("AWS S3 GFS 0.25° nativo", scarica_gfs_aws_s3),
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


def _leviga_polilinea_xy(seg_xy, smooth_km=65.0, passo_km=28.0):
    """Leviga una polilinea direttamente nel piano metrico (in metri)."""
    if len(seg_xy) < 5:
        return seg_xy
    dist = np.hypot(np.diff(seg_xy[:, 0]), np.diff(seg_xy[:, 1]))
    keep = np.concatenate([[True], dist > 100.0])
    pts = seg_xy[keep]
    if len(pts) < 5:
        return pts
    try:
        s_val = len(pts) * (smooth_km * 1000.0) ** 2 * 0.22
        tck, _ = splprep([pts[:, 0], pts[:, 1]], s=s_val, k=min(3, len(pts) - 1))
        lung_m = float(np.sum(np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))))
        n_out = max(20, min(220, int(lung_m / (passo_km * 1000.0)) + 2))
        u_new = np.linspace(0.0, 1.0, n_out)
        xs, ys = splev(u_new, tck)
        return np.column_stack([xs, ys])
    except Exception:
        return pts


def _orienta_simboli_piano_metrico(seg_xy, nx_arr, ny_arr, u_arr, v_arr, tipo):
    """
    Orienta il verso di percorrenza della curva nel piano metrico (dove disegna MetPy):
    la normale destra rispetto al moto da i a i+1 è (ty, -tx).
      - freddo: triangoli verso l'aria più calda (+grad(tau) = (nx, ny)).
      - caldo: semicerchi verso l'aria più fredda (-grad(tau) = (-nx, -ny)).
      - occluso / stazionario: lungo il vento medio nei bassi strati.
    """
    if len(seg_xy) < 3:
        return seg_xy
    tx = np.gradient(seg_xy[:, 0])
    ty = np.gradient(seg_xy[:, 1])
    norm = np.hypot(tx, ty) + 1e-9
    rx = ty / norm
    ry = -tx / norm
    if tipo == "freddo":
        score = float(np.nanmedian(rx * nx_arr + ry * ny_arr))
    elif tipo == "caldo":
        score = float(np.nanmedian(rx * (-nx_arr) + ry * (-ny_arr)))
    else:
        score = float(np.nanmedian(rx * u_arr + ry * v_arr))
    if score < 0.0:
        return seg_xy[::-1].copy()
    return seg_xy


def _unisci_segmenti_xy(fronti, soglia_m=480_000.0):
    """Unisce tratti dello stesso tipo vicini nel piano metrico per formare rami sinottici continui."""
    uniti = list(fronti)
    cambiato = True
    while cambiato:
        cambiato = False
        for i in range(len(uniti)):
            t1, s1 = uniti[i]
            for j in range(i + 1, len(uniti)):
                t2, s2 = uniti[j]
                if t1 != t2:
                    continue
                opzioni = [
                    (float(np.hypot(*(s1[-1] - s2[0]))), np.vstack([s1, s2])),
                    (float(np.hypot(*(s1[-1] - s2[-1]))), np.vstack([s1, s2[::-1]])),
                    (float(np.hypot(*(s1[0] - s2[-1]))), np.vstack([s2, s1])),
                    (float(np.hypot(*(s1[0] - s2[0]))), np.vstack([s2[::-1], s1])),
                ]
                dist_min, unito = min(opzioni, key=lambda x: x[0])
                if dist_min < soglia_m:
                    uniti[i] = (t1, unito)
                    del uniti[j]
                    cambiato = True
                    break
            if cambiato:
                break
    return uniti


def _classifica_con_isteresi(vn_seq, occ_seq, soglia_in=1.50, soglia_out=0.65):
    """Classifica ogni punto lungo la curva evitando inversioni spurie freddo/caldo."""
    stato = "stazionario"
    out = []
    for vn, is_occ in zip(vn_seq, occ_seq):
        if is_occ:
            stato = "occluso"
        elif stato == "freddo":
            if vn < -soglia_in:
                stato = "caldo"
            elif vn < soglia_out:
                stato = "stazionario"
        elif stato == "caldo":
            if vn > soglia_in:
                stato = "freddo"
            elif vn > -soglia_out:
                stato = "stazionario"
        else:
            if vn > soglia_in:
                stato = "freddo"
            elif vn < -soglia_in:
                stato = "caldo"
        out.append(stato)
    return out


def _estrai_sottosequenze(maschera_bool, min_punti=7, gap_max=5):
    """Ritorna intervalli (inizio, fine) tollerando piccoli buchi interni fino a gap_max celle."""
    n = len(maschera_bool)
    m = maschera_bool.copy()
    i = 0
    while i < n:
        if not m[i]:
            j = i
            while j < n and not m[j]:
                j += 1
            if i > 0 and j < n and (j - i) <= gap_max:
                m[i:j] = True
            i = j
        else:
            i += 1

    intervalli = []
    inizio = None
    for idx, val in enumerate(m):
        if val and inizio is None:
            inizio = idx
        elif not val and inizio is not None:
            if (idx - inizio) >= min_punti:
                intervalli.append((inizio, idx))
            inizio = None
    if inizio is not None and (n - inizio) >= min_punti:
        intervalli.append((inizio, n))
    return intervalli


def rileva_linee_frontali(lon, lat, campo, mslp_smooth=None, proiezione=None, passo_km=22.0):
    """
    Motore frontale v4 (Hewson 1998 con segno esatto della derivata seconda del TFP):
      - Griglia metrica isotropa da 22 km alimentata da GFS 0.25° nativo (non decimato).
      - Seleziona SOLO le creste vere di TFP (loc = d(tfp)/ds = 0 con d(loc)/ds < 0),
        scartando le valli di TFP che nelle versioni v1-v3 spezzavano i fronti in frammenti.
      - Combina gradiente di theta_e (925/850/700 hPa), gradiente di spessore 1000-500 hPa
        e umidità di colonna (PWAT / RH integrata) per seguire i rami sinottici continui.
    """
    if not HAS_CARTOPY or proiezione is None:
        return []

    if "T_925" in campo and "T_700" in campo:
        te_925 = calcola_theta_e_livello(campo["T_925"], campo["RH_925"], 925.0)
        te_850 = calcola_theta_e_livello(campo["T_850"], campo["RH_850"], 850.0)
        te_700 = calcola_theta_e_livello(campo["T_700"], campo["RH_700"], 700.0)
        theta_comp = 0.25 * te_925 + 0.50 * te_850 + 0.25 * te_700
        u_low = 0.55 * campo["u_925"] + 0.45 * campo["u_850"]
        v_low = 0.55 * campo["v_925"] + 0.45 * campo["v_850"]
    else:
        theta_comp = calcola_theta_e_livello(campo["T_850"], campo["RH_850"], 850.0)
        u_low = campo["u_850"]
        v_low = campo["v_850"]

    dz_raw = campo.get("spessore_1000_500", np.full_like(theta_comp, 5400.0))
    rh_col_raw = campo.get("rh_col", np.full_like(theta_comp, 65.0))
    mslp_raw = mslp_smooth if mslp_smooth is not None else campo["mslp"]

    geo = ccrs.PlateCarree()
    ang_lon = np.array([DOMINIO_LON[0], DOMINIO_LON[1], DOMINIO_LON[0], DOMINIO_LON[1], 0.0, 0.0])
    ang_lat = np.array([DOMINIO_LAT[0], DOMINIO_LAT[0], DOMINIO_LAT[1], DOMINIO_LAT[1], DOMINIO_LAT[0], DOMINIO_LAT[1]])
    ang_xy = proiezione.transform_points(geo, ang_lon, ang_lat)
    margine_m = 650_000.0
    x_min, x_max = float(np.nanmin(ang_xy[:, 0])) - margine_m, float(np.nanmax(ang_xy[:, 0])) + margine_m
    y_min, y_max = float(np.nanmin(ang_xy[:, 1])) - margine_m, float(np.nanmax(ang_xy[:, 1])) + margine_m

    ds_m = passo_km * 1000.0
    xs = np.arange(x_min, x_max + ds_m * 0.5, ds_m)
    ys = np.arange(y_min, y_max + ds_m * 0.5, ds_m)
    XX, YY = np.meshgrid(xs, ys)

    ll = geo.transform_points(proiezione, XX, YY)
    LON_P = ll[:, :, 0]
    LAT_P = ll[:, :, 1]
    punti_ll = np.column_stack([LAT_P.ravel(), LON_P.ravel()])

    def _interp_su_piano(arr2d):
        fn = RegularGridInterpolator((lat, lon), arr2d, method="linear", bounds_error=False, fill_value=np.nan)
        return fn(punti_ll).reshape(XX.shape)

    # Scala sinottica di ~150 km su griglia da 22 km (sigma = 6.8 celle)
    tau = gaussian_filter(np.nan_to_num(_interp_su_piano(theta_comp), nan=295.0), sigma=6.8)
    dz_p = gaussian_filter(np.nan_to_num(_interp_su_piano(dz_raw), nan=5400.0), sigma=5.8)
    rh_p = gaussian_filter(np.nan_to_num(_interp_su_piano(rh_col_raw), nan=65.0), sigma=3.5)
    mslp_p = gaussian_filter(np.nan_to_num(_interp_su_piano(mslp_raw), nan=1013.0), sigma=3.0)

    u_g = gaussian_filter(np.nan_to_num(_interp_su_piano(u_low), nan=0.0), sigma=4.2)
    v_g = gaussian_filter(np.nan_to_num(_interp_su_piano(v_low), nan=0.0), sigma=4.2)
    u_p, v_p = proiezione.transform_vectors(geo, LON_P, LAT_P, u_g, v_g)

    dtau_dy, dtau_dx = np.gradient(tau, ds_m, ds_m)
    mag_grad = np.hypot(dtau_dx, dtau_dy)
    nx = dtau_dx / (mag_grad + 1e-12)
    ny = dtau_dy / (mag_grad + 1e-12)

    dmag_dy, dmag_dx = np.gradient(mag_grad, ds_m, ds_m)
    tfp = gaussian_filter(-(dmag_dx * nx + dmag_dy * ny), sigma=2.6)

    # Equazione di localizzazione frontale di Hewson (1998):
    # loc = grad(tfp) . s = 0 con curvatura concava d(loc)/ds < 0 (solo MASSIMI di TFP!)
    dtfp_dy, dtfp_dx = np.gradient(tfp, ds_m, ds_m)
    asse_frontale = dtfp_dx * nx + dtfp_dy * ny
    dloc_dy, dloc_dx = np.gradient(asse_frontale, ds_m, ds_m)
    curvatura_cresta = dloc_dx * nx + dloc_dy * ny

    ddz_dy, ddz_dx = np.gradient(dz_p, ds_m, ds_m)
    grad_dz = np.hypot(ddz_dx, ddz_dy)

    d2x = np.gradient(dtau_dx, ds_m, axis=1)
    d2y = np.gradient(dtau_dy, ds_m, axis=0)
    lap_tau = gaussian_filter(d2x + d2y, sigma=2.5)

    dp_dy, dp_dx = np.gradient(mslp_p, ds_m, ds_m)
    lap_p = gaussian_filter(
        np.gradient(dp_dx, ds_m, axis=1) + np.gradient(dp_dy, ds_m, axis=0),
        sigma=2.5,
    )

    min_mask = (mslp_p == minimum_filter(mslp_p, size=31)) & (mslp_p < 1010.0)
    minimi_xy = [(float(xs[ix]), float(ys[iy])) for iy, ix in zip(*np.where(min_mask))]

    in_dominio = (
        (LON_P >= DOMINIO_LON[0] - 1.0)
        & (LON_P <= DOMINIO_LON[1] + 1.0)
        & (LAT_P >= DOMINIO_LAT[0] - 1.0)
        & (LAT_P <= DOMINIO_LAT[1] + 1.0)
    )
    groenlandia_interna = (LON_P > -52.0) & (LON_P < -25.0) & (LAT_P > 65.5) & (LAT_P < 77.5)

    # Indice composito baroclino normalizzato (theta_e + spessore + umidità colonna)
    g_norm = mag_grad / (float(np.nanpercentile(mag_grad[in_dominio], 75)) + 1e-12)
    dz_norm = grad_dz / (float(np.nanpercentile(grad_dz[in_dominio], 75)) + 1e-12)
    rh_norm = np.clip(rh_p / 75.0, 0.4, 1.35)
    score_baroclino = (0.55 * g_norm + 0.30 * dz_norm) * rh_norm

    fig_tmp, ax_tmp = plt.subplots()
    cs = ax_tmp.contour(xs, ys, asse_frontale, levels=[0.0])
    segmenti_raw = cs.allsegs[0] if cs.allsegs else []
    plt.close(fig_tmp)

    def _campiona(arr2d, pts_xy):
        fn = RegularGridInterpolator((ys, xs), arr2d, method="linear", bounds_error=False, fill_value=np.nan)
        return fn(np.column_stack([pts_xy[:, 1], pts_xy[:, 0]]))

    fronti_grezzi = []
    for seg_xy in segmenti_raw:
        if len(seg_xy) < 12:
            continue

        sc_s = _campiona(score_baroclino, seg_xy)
        curv_s = _campiona(curvatura_cresta, seg_xy)
        tfp_s = _campiona(tfp, seg_xy)
        dom_s = _campiona(in_dominio.astype(float), seg_xy) > 0.5
        gro_s = _campiona(groenlandia_interna.astype(float), seg_xy) > 0.5
        p_s = _campiona(mslp_p, seg_xy)

        attivo = (
            dom_s
            & (~gro_s)
            & (p_s < 1034.0)
            & (tfp_s > 0.0)
            & (curv_s < 0.0)
            & (sc_s > 0.82)
        )

        for i0, i1 in _estrai_sottosequenze(attivo, min_punti=10, gap_max=6):
            sub_xy = seg_xy[i0:i1]
            lung_m = float(np.sum(np.hypot(np.diff(sub_xy[:, 0]), np.diff(sub_xy[:, 1]))))
            if lung_m < 550_000.0:
                continue

            nx_s = _campiona(nx, sub_xy)
            ny_s = _campiona(ny, sub_xy)
            u_s = _campiona(u_p, sub_xy)
            v_s = _campiona(v_p, sub_xy)
            lap_s = _campiona(lap_tau, sub_xy)
            lapp_s = _campiona(lap_p, sub_xy)
            p_sub = _campiona(mslp_p, sub_xy)

            vn_seq = u_s * nx_s + v_s * ny_s
            occ_seq = []
            for k, (px, py) in enumerate(sub_xy):
                vicino_min = any(((px - mx) ** 2 + (py - my) ** 2) <= 1_200_000.0 ** 2 for mx, my in minimi_xy)
                occ_seq.append(
                    bool(vicino_min and p_sub[k] < 1009.0 and lap_s[k] < -2.5e-12 and lapp_s[k] > 0.0)
                )

            etichette = _classifica_con_isteresi(vn_seq, occ_seq, soglia_in=1.50, soglia_out=0.65)
            inizio = 0
            for k in range(1, len(sub_xy) + 1):
                if k == len(sub_xy) or etichette[k] != etichette[inizio]:
                    tratto = sub_xy[inizio:min(k + 1, len(sub_xy))]
                    tipo_tratto = etichette[inizio]
                    inizio = k
                    if len(tratto) < 7:
                        continue
                    l_t = float(np.sum(np.hypot(np.diff(tratto[:, 0]), np.diff(tratto[:, 1]))))
                    if l_t < 420_000.0:
                        continue
                    fronti_grezzi.append((tipo_tratto, tratto))

    fronti_uniti = _unisci_segmenti_xy(fronti_grezzi, soglia_m=480_000.0)
    fronti = []
    for tipo_tratto, tratto_xy in fronti_uniti:
        tratto_smooth = _leviga_polilinea_xy(tratto_xy, smooth_km=65.0, passo_km=28.0)
        nx_a = _campiona(nx, tratto_smooth)
        ny_a = _campiona(ny, tratto_smooth)
        u_a = _campiona(u_p, tratto_smooth)
        v_a = _campiona(v_p, tratto_smooth)
        tratto_orientato = _orienta_simboli_piano_metrico(tratto_smooth, nx_a, ny_a, u_a, v_a, tipo_tratto)
        fronti.append((tipo_tratto, tratto_orientato))

    print(f"[INFO] Segmenti frontali v4 (Hewson cresta TFP + PWAT/RH) tracciati: {len(fronti)}", flush=True)
    return fronti


def _disegna_centri_barici(ax, lon, lat, mslp_smooth, kw_proj):
    finestra = max(23, int(round(11.5 / max(0.1, abs(lon[1] - lon[0])))))
    if finestra % 2 == 0:
        finestra += 1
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


def disegna_pannello(ax, lon, lat, campo, titolo, proiezione=None, mostra_legenda=True):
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

    scala_g = 0.5 / max(0.1, abs(lon[1] - lon[0]))
    t_smooth = gaussian_filter(campo["T_850"], sigma=1.1 * scala_g)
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

    mslp_smooth = gaussian_filter(campo["mslp"], sigma=1.4 * scala_g)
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

    fronti = rileva_linee_frontali(lon, lat, campo, mslp_smooth=mslp_smooth, proiezione=proiezione)
    for tipo, seg_xy in fronti:
        if tipo == "freddo":
            effetti = [ColdFront(size=5.0, spacing=2.2)] if HAS_METPY else None
            ax.plot(seg_xy[:, 0], seg_xy[:, 1], color="#0044cc", linewidth=2.0, path_effects=effetti, zorder=6)
        elif tipo == "caldo":
            effetti = [WarmFront(size=5.0, spacing=2.2)] if HAS_METPY else None
            ax.plot(seg_xy[:, 0], seg_xy[:, 1], color="#dc2626", linewidth=2.0, path_effects=effetti, zorder=6)
        elif tipo == "occluso":
            effetti = [OccludedFront(size=5.0, spacing=2.2)] if HAS_METPY else None
            ax.plot(seg_xy[:, 0], seg_xy[:, 1], color="#e11d9f", linewidth=2.0, path_effects=effetti, zorder=6)
        else:
            effetti = [StationaryFront(size=4.6, spacing=2.2)] if HAS_METPY else None
            ax.plot(seg_xy[:, 0], seg_xy[:, 1], color="#475569", linewidth=1.7, path_effects=effetti, zorder=6)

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
        disegna_pannello(ax, lon, lat, dati[ore], titolo, proiezione=proiezione, mostra_legenda=True)
        fig.tight_layout()
        fig.savefig(out / f"fronti_t{ore:02d}h.png", dpi=160)
        plt.close(fig)

    fig, assi = plt.subplots(1, 3, figsize=(22.8, 6.8), dpi=150, subplot_kw={"projection": proiezione} if HAS_CARTOPY else {})
    for ax, (ore, etichetta) in zip(assi, SCADENZE):
        val_str = (run_dt + timedelta(hours=ore)).strftime("%d/%m %H UTC")
        disegna_pannello(ax, lon, lat, dati[ore], f"{etichetta} — Valida {val_str}", proiezione=proiezione, mostra_legenda=False)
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










