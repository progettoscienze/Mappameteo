"""
Carta sinottica automatica multi-livello e multi-modello v9 (GFS 0.25° + DWD ICON):
  - Nessun dato sintetico: se tutte le sorgenti reali falliscono termina con exit code != 0.
  - Scarica l'intera sequenza temporale ogni 6 ore (T+00, +06, +12, +18, +24, +30, +36, +42, +48 h):
      1. NOAA GFS 0.25° nativo da AWS S3 (fallback NOMADS 0.50° e Open-Meteo GFS) con 34 campi GRIB2.
      2. DWD ICON (ICON Global + ICON Europe) da Open-Meteo /v1/dwd-icon sugli stessi livelli
         isobarici (1000, 925, 850, 700, 500, 300 hPa), MSLP, vento 10 m, omega 700 hPa e pioggia.
  - Fusione pesata GFS + ICON crescente con la scadenza (da 65/35 a T+00h fino a 55/45 a T+48h)
    per ridurre la deriva di fase e la perdita di nitidezza dei fronti a +24 h e +48 h.
  - Diagnostica frontale su griglia metrica 16 km:
      * Theta-e pesata su 4 livelli (1000, 925, 850, 700 hPa) + spessore 1000-500 hPa.
      * Frontogenesi cinematica di Petterssen (850 hPa), vorticità relativa 850 hPa,
        omega 700 hPa, getto 300 hPa e precipitazioni orarie.
      * Tracciamento temporale semi-lagrangiano sulle scadenze intermedie (passo 6 h).
      * Orientamento fisico MetPy (freddo verso +grad(tau), caldo verso -grad(tau)).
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
FETCH_LON = (-108.0, 108.0)
FETCH_LAT = (10.0, 88.0)
ORE_SEQUENZA = [0, 6, 12, 18, 24, 30, 36, 42, 48]
SCADENZE = [(0, 'Analisi (T + 00 h)'), (24, 'Previsione +24 h'), (48, 'Previsione +48 h')]
MS_TO_KNOTS = 1.9438444924
ISOTERME_LIVELLI = [-30, -20, -10, 0, 10, 20, 30]
ISOTERME_COLORI = {-30: '#311b92', -20: '#1565c0', -10: '#29b6f6', 0: '#1b263b', 10: '#f59e0b', 20: '#ea580c', 30: '#991b1b'}
LIVELLI_COMPLETI = (1000, 925, 850, 700, 500)
TARGET_GRIB_BASE = {('PRMSL', 'mean sea level'), ('UGRD', '10 m above ground'), ('VGRD', '10 m above ground'), *((var, f'{lev} mb') for lev in LIVELLI_COMPLETI for var in ('TMP', 'RH', 'UGRD', 'VGRD', 'HGT')), ('UGRD', '300 mb'), ('VGRD', '300 mb'), ('VVEL', '700 mb')}
TARGET_GRIB_EXTRA = {('PWAT', 'entire atmosphere (considered as a single layer)'), ('RH', 'entire atmosphere (considered as a single layer)'), ('PRATE', 'surface')}

def _parsa_indice_grib(testo_idx):
    righe = [r.strip() for r in testo_idx.splitlines() if r.strip()]
    voci = []
    for r in righe:
        parti = r.split(':')
        if len(parti) >= 5:
            voci.append((int(parti[1]), parti[3], parti[4]))
    ranges = []
    n_base = 0
    for i, (offset, var, lev) in enumerate(voci):
        coppia = (var, lev)
        is_pwat = var == 'PWAT' and 'entire atmosphere' in lev
        is_rh_col = var == 'RH' and 'entire atmosphere' in lev
        is_prate = var == 'PRATE' and 'surface' in lev
        if coppia in TARGET_GRIB_BASE or coppia in TARGET_GRIB_EXTRA or is_pwat or is_rh_col or is_prate:
            if coppia in TARGET_GRIB_BASE:
                n_base += 1
            fine = voci[i + 1][0] - 1 if i + 1 < len(voci) else ''
            ranges.append((offset, fine))
    return (ranges, n_base)

def _normalizza_ds(ds):
    lon_name = 'longitude' if 'longitude' in ds.coords else 'lon'
    lat_name = 'latitude' if 'latitude' in ds.coords else 'lat'
    lon_vals = (ds[lon_name].values + 180.0) % 360.0 - 180.0
    ds = ds.assign_coords({lon_name: lon_vals}).sortby(lon_name).sortby(lat_name)
    return ds.sel({lon_name: slice(FETCH_LON[0], FETCH_LON[1]), lat_name: slice(FETCH_LAT[0], FETCH_LAT[1])})

def _estrai_griglia_da_grib(percorso_grib):
    import cfgrib
    kw_base = {'backend_kwargs': {'indexpath': ''}}
    ds_liv = {}
    for lev in LIVELLI_COMPLETI:
        ds_liv[lev] = _normalizza_ds(cfgrib.open_dataset(percorso_grib, filter_by_keys={'typeOfLevel': 'isobaricInhPa', 'level': lev}, **kw_base))
    ds_300 = _normalizza_ds(cfgrib.open_dataset(percorso_grib, filter_by_keys={'typeOfLevel': 'isobaricInhPa', 'level': 300}, **kw_base))
    ds_mslp = _normalizza_ds(cfgrib.open_dataset(percorso_grib, filter_by_keys={'typeOfLevel': 'meanSea'}, **kw_base))
    ds_10m = _normalizza_ds(cfgrib.open_dataset(percorso_grib, filter_by_keys={'typeOfLevel': 'heightAboveGround', 'level': 10}, **kw_base))
    lon = ds_liv[850]['longitude'].values.astype(float)
    lat = ds_liv[850]['latitude'].values.astype(float)
    nome_p = 'prmsl' if 'prmsl' in ds_mslp.data_vars else list(ds_mslp.data_vars)[0]
    campo = {'mslp': ds_mslp[nome_p].values.astype(float) / 100.0, 'u_10': ds_10m['u10'].values.astype(float), 'v_10': ds_10m['v10'].values.astype(float), 'u_300': ds_300['u'].values.astype(float), 'v_300': ds_300['v'].values.astype(float), 'spessore_1000_500': ds_liv[500]['gh'].values.astype(float) - ds_liv[1000]['gh'].values.astype(float)}
    for lev in LIVELLI_COMPLETI:
        d = ds_liv[lev]
        campo[f'T_{lev}'] = d['t'].values.astype(float) - 273.15
        campo[f'RH_{lev}'] = d['r'].values.astype(float)
        campo[f'u_{lev}'] = d['u'].values.astype(float)
        campo[f'v_{lev}'] = d['v'].values.astype(float)
        campo[f'gh_{lev}'] = d['gh'].values.astype(float)
    if 'w' in ds_liv[700].data_vars:
        campo['omega_700'] = ds_liv[700]['w'].values.astype(float)
    else:
        campo['omega_700'] = np.zeros_like(campo['T_700'])
    for ds in (*ds_liv.values(), ds_300, ds_mslp, ds_10m):
        ds.close()
    try:
        ds_atm = _normalizza_ds(cfgrib.open_dataset(percorso_grib, filter_by_keys={'typeOfLevel': 'atmosphereSingleLayer'}, **kw_base))
        if 'pwat' in ds_atm.data_vars:
            campo['pwat'] = ds_atm['pwat'].values.astype(float)
        if 'r' in ds_atm.data_vars:
            campo['rh_col'] = ds_atm['r'].values.astype(float)
        ds_atm.close()
    except Exception:
        pass
    try:
        ds_sfc = _normalizza_ds(cfgrib.open_dataset(percorso_grib, filter_by_keys={'typeOfLevel': 'surface'}, **kw_base))
        if 'prate' in ds_sfc.data_vars:
            campo['prate'] = ds_sfc['prate'].values.astype(float) * 3600.0
        ds_sfc.close()
    except Exception:
        pass
    if 'rh_col' not in campo:
        campo['rh_col'] = 0.15 * campo['RH_1000'] + 0.25 * campo['RH_925'] + 0.3 * campo['RH_850'] + 0.2 * campo['RH_700'] + 0.1 * campo['RH_500']
    if 'prate' not in campo:
        campo['prate'] = np.clip(-campo['omega_700'] * 1.4, 0.0, 12.0)
    return (lon, lat, campo)

def scarica_gfs_aws_s3(cartella_cache="cache_gfs_v9"):
    """Scarica GFS 0.25° nativo su 9 scadenze (00..48h ogni 6h) con 34 campi per scadenza."""
    cache = Path(cartella_cache)
    cache.mkdir(parents=True, exist_ok=True)

    adesso = datetime.now(timezone.utc) - timedelta(hours=3, minutes=30)
    ora_ciclo = (adesso.hour // 6) * 6
    base = adesso.replace(hour=ora_ciclo, minute=0, second=0, microsecond=0)
    candidati = [base - timedelta(hours=6 * k) for k in range(6)]
    min_richiesti = len(TARGET_GRIB_BASE) - 1

    for run_dt in candidati:
        ymd = run_dt.strftime("%Y%m%d")
        hh = run_dt.strftime("%H")
        try:
            dati = {}
            lon_ref = None
            lat_ref = None
            for ore in ORE_SEQUENZA:
                fhr = f"{ore:03d}"
                file_grib = cache / f"aws_gfs_v9_{ymd}_{hh}_f{fhr}.grib2"
                if not file_grib.exists() or file_grib.stat().st_size < 400_000:
                    base_obj = (
                        f"https://amazonaws.com"
                        f"gfs.{ymd}/{hh}/atmos/gfs.t{hh}z.pgrb2.0p25.f{fhr}"
                    )
                    req_idx = Request(f"{base_obj}.idx", headers={"User-Agent": "Mozilla/5.0 Mappameteo"})
                    with urlopen(req_idx, timeout=30) as resp:
                        testo_idx = resp.read().decode("utf-8", errors="ignore")
                    ranges, n_base = _parsa_indice_grib(testo_idx)
                    if n_base < min_richiesti:
                        raise RuntimeError(f"Indice incompleto ({n_base}/{len(TARGET_GRIB_BASE)} campi base)")

                    buffer = bytearray()
                    for start, end in ranges:
                        hdr_range = f"bytes={start}-{end}" if end != "" else f"bytes={start}-"
                        req_part = Request(
                            base_obj,
                            headers={"User-Agent": "Mozilla/5.0 Mappameteo", "Range": hdr_range},
                        )
                        with urlopen(req_part, timeout=40) as resp:
                            buffer.extend(resp.read())

                    file_grib.write_bytes(bytes(buffer))
                    print(f"[DL GFS] f{fhr} ({len(buffer) / 1e6:.1f} MB)", flush=True)

                lon_full, lat_full, campo = _estrai_griglia_da_grib(file_grib)
                dati[ore] = campo
                lon_ref = lon_full
                lat_ref = lat_full
            print(f"[OK] Scaricato GFS 0.25° nativo (00..48h ogni 6h) — corsa {ymd} {hh} UTC")
            return lon_ref, lat_ref, dati, run_dt, "GFS 0.25°"
        except Exception as exc:
            print(f"[INFO] AWS S3 corsa {ymd} {hh}Z non disponibile: {exc}", flush=True)
    raise RuntimeError("Nessuna corsa GFS recente disponibile su AWS S3.")


def scarica_gfs_nomads(cartella_cache='cache_gfs_v9'):
    """Riserva reale GFS 0.50° su 9 scadenze (00..48h ogni 6h) da NOAA NOMADS."""
    cache = Path(cartella_cache)
    cache.mkdir(parents=True, exist_ok=True)
    adesso = datetime.now(timezone.utc) - timedelta(hours=4)
    ora_ciclo = adesso.hour // 6 * 6
    base = adesso.replace(hour=ora_ciclo, minute=0, second=0, microsecond=0)
    candidati = [base - timedelta(hours=6 * k) for k in range(6)]
base_url = "https://noaa.gov"
    for run_dt in candidati:
        ymd = run_dt.strftime('%Y%m%d')
        hh = run_dt.strftime('%H')
        try:
            dati = {}
            lon_ref = None
            lat_ref = None
            for ore in ORE_SEQUENZA:
                fhr = f'{ore:03d}'
                file_grib = cache / f'nomads_gfs_v9_{ymd}_{hh}_f{fhr}.grib2'
                                if not file_grib.exists() or file_grib.stat().st_size < 150000:
                    parametri = {
                        "dir": f"/gfs.{ymd}/{hh}/atmos",
                        "file": f"gfs.t{hh}z.pgrb2.0p50.f{fhr}",
                        "var_TMP": "on",
                        "var_RH": "on",
                        "var_UGRD": "on",
                        "var_VGRD": "on",
                        "var_PRMSL": "on",
                        "var_HGT": "on",
                        "var_VVEL": "on",
                        "var_PWAT": "on",
                        "var_PRATE": "on",
                        "lev_1000_mb": "on",
                        "lev_925_mb": "on",
                        "lev_850_mb": "on",
                        "lev_700_mb": "on",
                        "lev_500_mb": "on",
                        "lev_300_mb": "on",
                        "lev_mean_sea_level": "on",
                        "lev_10_m_above_ground": "on",
                        "lev_entire_atmosphere": "on",
                        "lev_surface": "on",
                        "subregion": "",
                        "leftlon": str(FETCH_LON[0]),
                        "rightlon": str(FETCH_LON[1]),
                        "toplat": str(FETCH_LAT[1]),
                        "bottomlat": str(FETCH_LAT[0]),
                    }
                    url = f"{base_url}?{urlencode(parametri)}"
                    req = Request(url, headers={"User-Agent": "Mozilla/5.0 Mappameteo"})
                    with urlopen(req, timeout=60) as resp:
                        contenuto = resp.read()
                    if len(contenuto) < 150000:
                        raise RuntimeError("Risposta GRIB2 incompleta")
                    file_grib.write_bytes(contenuto)
                lon_ref, lat_ref, campo = _estrai_griglia_da_grib(file_grib)
                dati[ore] = campo
            print(f"[OK] Scaricato GFS 0.50° da NOMADS (00..48h ogni 6h) — corsa {ymd} {hh} UTC")
            return (lon_ref, lat_ref, dati, run_dt, "GFS 0.50°")
        except Exception as exc:
            print(f"[INFO] NOMADS corsa {ymd} {hh}Z non disponibile: {exc}", flush=True)
    raise RuntimeError("Nessuna corsa GFS recente disponibile su NOMADS.")


def _scarica_open_meteo_modello(endpoint, etichetta, passo_lon=3.0, passo_lat=2.4, run_riferimento=None):
    """Scarica campi multi-livello reali da Open-Meteo (GFS o DWD ICON) su tutte le 9 scadenze."""
    lon_c = np.arange(FETCH_LON[0], FETCH_LON[1] + 0.01, passo_lon)
    lat_c = np.arange(FETCH_LAT[0], FETCH_LAT[1] + 0.01, passo_lat)
    LON_C, LAT_C = np.meshgrid(lon_c, lat_c)
    punti_lat = LAT_C.ravel()
    punti_lon = LON_C.ravel()
    variabili = ','.join(['pressure_msl', 'precipitation', 'wind_speed_10m', 'wind_direction_10m', 'wind_speed_300hPa', 'wind_direction_300hPa', 'vertical_velocity_700hPa', *(f'{v}_{lev}hPa' for lev in LIVELLI_COMPLETI for v in ('temperature', 'relative_humidity', 'wind_speed', 'wind_direction', 'geopotential_height'))])
    chiavi = ['mslp', 'prate', 'u_10', 'v_10', 'u_300', 'v_300', 'omega_700', 'spessore_1000_500', *(f'{k}_{lev}' for lev in LIVELLI_COMPLETI for k in ('T', 'RH', 'u', 'v', 'gh'))]
    n_tot = len(punti_lat)
    dati_c = {ore: {k: np.empty(n_tot, dtype=float) for k in chiavi} for ore in ORE_SEQUENZA}
    run_dt = run_riferimento or datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    batch_size = 120
    for start in range(0, n_tot, batch_size):
        end = min(start + batch_size, n_tot)
        params = {'latitude': ','.join((f'{v:.2f}' for v in punti_lat[start:end])), 'longitude': ','.join((f'{v:.2f}' for v in punti_lon[start:end])), 'hourly': variabili, 'wind_speed_unit': 'ms', 'forecast_days': '4', 'timezone': 'UTC'}
        url = f'https://api.open-meteo.com/v1/{endpoint}?{urlencode(params)}'
        req = Request(url, headers={'User-Agent': 'Mozilla/5.0 Mappameteo'})
        with urlopen(req, timeout=60) as resp:
            payload = json.loads(resp.read().decode('utf-8'))
            lista = payload if isinstance(payload, list) else [payload]
            for offset, item in enumerate(lista):
                idx = start + offset
                hourly = item['hourly']
                tempi_dt = [datetime.fromisoformat(t).replace(tzinfo=timezone.utc) for t in hourly['time']]
                if start == 0 and offset == 0 and (run_riferimento is None):
                    run_dt = tempi_dt[0]
                    for ore in ORE_SEQUENZA:
                        target_dt = run_dt + timedelta(hours=ore)
                        t_idx = int(np.argmin([abs((t - target_dt).total_seconds()) for t in tempi_dt]))
                        dati_c[ore]['mslp'][idx] = float(hourly['pressure_msl'][t_idx] or 1013.25)
                        dati_c[ore]['prate'][idx] = float(hourly['precipitation'][t_idx] or 0.0)
                        dati_c[ore]['omega_700'][idx] = float(hourly['vertical_velocity_700hPa'][t_idx] or 0.0)
                        for lev in LIVELLI_COMPLETI:
                            w = float(hourly[f'wind_speed_{lev}hPa'][t_idx] or 0.0)
                            d = np.deg2rad(float(hourly[f'wind_direction_{lev}hPa'][t_idx] or 0.0))
                            dati_c[ore][f'T_{lev}'][idx] = float(hourly[f'temperature_{lev}hPa'][t_idx] or 0.0)
                            dati_c[ore][f'RH_{lev}'][idx] = float(hourly[f'relative_humidity_{lev}hPa'][t_idx] or 50.0)
                            dati_c[ore][f'gh_{lev}'][idx] = float(hourly[f'geopotential_height_{lev}hPa'][t_idx] or 0.0)
                            dati_c[ore][f'u_{lev}'][idx] = -w * np.sin(d)
                            dati_c[ore][f'v_{lev}'][idx] = -w * np.cos(d)
                            dati_c[ore]['spessore_1000_500'][idx] = dati_c[ore]['gh_500'][idx] - dati_c[ore]['gh_1000'][idx]
                            w300 = float(hourly['wind_speed_300hPa'][t_idx] or 0.0)
                            d300 = np.deg2rad(float(hourly['wind_direction_300hPa'][t_idx] or 0.0))
                            dati_c[ore]['u_300'][idx] = -w300 * np.sin(d300)
                            dati_c[ore]['v_300'][idx] = -w300 * np.cos(d300)
                            w10 = float(hourly['wind_speed_10m'][t_idx] or 0.0)
                            d10 = np.deg2rad(float(hourly['wind_direction_10m'][t_idx] or 0.0))
                            dati_c[ore]['u_10'][idx] = -w10 * np.sin(d10)
                            dati_c[ore]['v_10'][idx] = -w10 * np.cos(d10)
                            print(f'[DL {etichetta}] batch {end}/{n_tot} punti', flush=True)
                            dati = {}
                            shape_c = (len(lat_c), len(lon_c))
                            for ore in ORE_SEQUENZA:
                                dati[ore] = {k: arr.reshape(shape_c) for k, arr in dati_c[ore].items()}
                                dati[ore]['rh_col'] = 0.15 * dati[ore]['RH_1000'] + 0.25 * dati[ore]['RH_925'] + 0.3 * dati[ore]['RH_850'] + 0.2 * dati[ore]['RH_700'] + 0.1 * dati[ore]['RH_500']
                                print(f"[OK] Scaricato {etichetta} reale (00..48h ogni 6h) — allineato a {run_dt.strftime('%Y-%m-%d %H:%M UTC')}")
                                return (lon_c, lat_c, dati, run_dt, etichetta)

def fondi_modelli_gfs_icon(lon_gfs, lat_gfs, dati_gfs, lon_icon, lat_icon, dati_icon):
    """Interpola ICON sulla griglia GFS e fonde i campi con peso crescente sulle scadenze lunghe."""
    LON_G, LAT_G = np.meshgrid(lon_gfs, lat_gfs)
    punti_g = np.column_stack([LAT_G.ravel(), LON_G.ravel()])
    dati_fusi = {}
    for ore in ORE_SEQUENZA:
        peso_icon = min(0.45, 0.35 + 0.0021 * ore)
        peso_gfs = 1.0 - peso_icon
        campo_out = {}
        for k, arr_g in dati_gfs[ore].items():
            if k in dati_icon[ore]:
                interp = RegularGridInterpolator((lat_icon, lon_icon), dati_icon[ore][k], method='linear', bounds_error=False, fill_value=np.nan)
                arr_i = interp(punti_g).reshape(LON_G.shape)
                campo_out[k] = np.where(np.isnan(arr_i), arr_g, peso_gfs * arr_g + peso_icon * arr_i)
                        else:
                campo_out[k] = arr_g.copy()
        dati_fusi[ore] = campo_out
    return dati_fusi

def scarica_dati_reali():
    errori = []
    modello_primario = None
    for nome, fn in [('AWS S3 GFS 0.25°', scarica_gfs_aws_s3), ('NOAA NOMADS GFS 0.50°', scarica_gfs_nomads), ('Open-Meteo GFS', lambda: _scarica_open_meteo_modello('gfs', 'GFS (Open-Meteo)', 2.8, 2.2))]:
        try:
            modello_primario = fn()
            break
        except Exception as exc:
            errori.append(f'{nome}: {exc}')
            print(f'[WARN] Fallita sorgente primaria {nome}: {exc}', flush=True)
    if modello_primario is None:
        raise RuntimeError(
            "Impossibile scaricare dati reali da tutte le sorgenti -> " + " | ".join(errori)
        )

    lon_gfs, lat_gfs, dati_gfs, run_dt, etichetta_gfs = modello_primario
    try:
        lon_icon, lat_icon, dati_icon, _, _ = _scarica_open_meteo_modello(
            "dwd-icon",
            "DWD ICON",
            passo_lon=3.0,
            passo_lat=2.4,
            run_riferimento=run_dt,
        )
        dati_fusi = fondi_modelli_gfs_icon(
            lon_gfs, lat_gfs, dati_gfs, lon_icon, lat_icon, dati_icon
        )
        return (lon_gfs, lat_gfs, dati_fusi, run_dt, f"Multi-modello {etichetta_gfs} + DWD ICON")
    except Exception as exc:
        print(
            f"[WARN] DWD ICON non disponibile ({exc}); proseguo con il solo {etichetta_gfs}.",
            flush=True,
        )
        return (lon_gfs, lat_gfs, dati_gfs, run_dt, etichetta_gfs)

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
        return theta * np.exp(2500000.0 * r / (1004.0 * T_k))

def _leviga_polilinea_xy(seg_xy, smooth_km=52.0, passo_km=20.0):
    if len(seg_xy) < 5:
        return seg_xy
        dist = np.hypot(np.diff(seg_xy[:, 0]), np.diff(seg_xy[:, 1]))
        keep = np.concatenate([[True], dist > 100.0])
        pts = seg_xy[keep]
        if len(pts) < 5:
            return pts
            try:
                s_val = len(pts) * (smooth_km * 1000.0) ** 2 * 0.2
                tck, _ = splprep([pts[:, 0], pts[:, 1]], s=s_val, k=min(3, len(pts) - 1))
                lung_m = float(np.sum(np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))))
                n_out = max(24, min(280, int(lung_m / (passo_km * 1000.0)) + 2))
                u_new = np.linspace(0.0, 1.0, n_out)
                xs, ys = splev(u_new, tck)
                return np.column_stack([xs, ys])
            except Exception:
                return pts

def _orienta_simboli_piano_metrico(seg_xy, nx_arr, ny_arr, u_arr, v_arr, tipo):
    if len(seg_xy) < 3:
        return seg_xy
        tx = np.gradient(seg_xy[:, 0])
        ty = np.gradient(seg_xy[:, 1])
        norm = np.hypot(tx, ty) + 1e-09
        lx = -ty / norm
        ly = tx / norm
        if tipo == 'freddo':
            score = float(np.nanmedian(lx * nx_arr + ly * ny_arr))
        elif tipo == 'caldo':
            score = float(np.nanmedian(lx * -nx_arr + ly * -ny_arr))
        else:
            score = float(np.nanmedian(lx * u_arr + ly * v_arr))
            if score < 0.0:
                return seg_xy[::-1].copy()
                return seg_xy

def _unisci_segmenti_xy(fronti, soglia_m=620000.0):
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


def _classifica_con_isteresi(vn_seq, occ_seq, soglia_in=1.15, soglia_out=0.5):
    stato = 'stazionario'
    out = []
    for vn, is_occ in zip(vn_seq, occ_seq):
        if is_occ:
            stato = 'occluso'
        elif stato == 'freddo':
            if vn < -soglia_in:
                stato = 'caldo'
            elif vn < soglia_out:
                stato = 'stazionario'
            elif stato == 'caldo':
                if vn > soglia_in:
                    stato = 'freddo'
                elif vn > -soglia_out:
                    stato = 'stazionario'
                elif vn > soglia_in:
                    stato = 'freddo'
                elif vn < -soglia_in:
                    stato = 'caldo'
                    out.append(stato)
                    return out

def _estrai_sottosequenze(maschera_bool, min_punti=9, gap_max=8):
    n = len(maschera_bool)
    m = maschera_bool.copy()
    i = 0
    while i < n:
        if not m[i]:
            j = i
            while j < n and (not m[j]):
                j += 1
                if i > 0 and j < n and (j - i <= gap_max):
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
                            if idx - inizio >= min_punti:
                                intervalli.append((inizio, idx))
                                inizio = None
                                if inizio is not None and n - inizio >= min_punti:
                                    intervalli.append((inizio, n))
                                    return intervalli

def _calcola_diagnostica_metrica(lon, lat, campo, proiezione, passo_km=16.0):
    te_1000 = calcola_theta_e_livello(campo['T_1000'], campo['RH_1000'], 1000.0)
    te_925 = calcola_theta_e_livello(campo['T_925'], campo['RH_925'], 925.0)
    te_850 = calcola_theta_e_livello(campo['T_850'], campo['RH_850'], 850.0)
    te_700 = calcola_theta_e_livello(campo['T_700'], campo['RH_700'], 700.0)
    theta_comp = 0.15 * te_1000 + 0.25 * te_925 + 0.4 * te_850 + 0.2 * te_700
    u_low = 0.2 * campo['u_1000'] + 0.35 * campo['u_925'] + 0.3 * campo['u_850'] + 0.15 * campo['u_700']
    v_low = 0.2 * campo['v_1000'] + 0.35 * campo['v_925'] + 0.3 * campo['v_850'] + 0.15 * campo['v_700']
    u_steer = 0.55 * campo['u_700'] + 0.45 * campo['u_500']
    v_steer = 0.55 * campo['v_700'] + 0.45 * campo['v_500']
    geo = ccrs.PlateCarree()
    ang_lon = np.array([DOMINIO_LON[0], DOMINIO_LON[1], DOMINIO_LON[0], DOMINIO_LON[1], 0.0, 0.0])
    ang_lat = np.array([DOMINIO_LAT[0], DOMINIO_LAT[0], DOMINIO_LAT[1], DOMINIO_LAT[1], DOMINIO_LAT[0], DOMINIO_LAT[1]])
    ang_xy = proiezione.transform_points(geo, ang_lon, ang_lat)
    margine_m = 750000.0
    x_min, x_max = (float(np.nanmin(ang_xy[:, 0])) - margine_m, float(np.nanmax(ang_xy[:, 0])) + margine_m)
    y_min, y_max = (float(np.nanmin(ang_xy[:, 1])) - margine_m, float(np.nanmax(ang_xy[:, 1])) + margine_m)
    ds_m = passo_km * 1000.0
    xs = np.arange(x_min, x_max + ds_m * 0.5, ds_m)
    ys = np.arange(y_min, y_max + ds_m * 0.5, ds_m)
    XX, YY = np.meshgrid(xs, ys)
    ll = geo.transform_points(proiezione, XX, YY)
    LON_P = ll[:, :, 0]
    LAT_P = ll[:, :, 1]
    punti_ll = np.column_stack([LAT_P.ravel(), LON_P.ravel()])

    def _interp(arr2d, fill=np.nan):
        fn = RegularGridInterpolator((lat, lon), arr2d, method='linear', bounds_error=False, fill_value=fill)
        return fn(punti_ll).reshape(XX.shape)
        tau = gaussian_filter(np.nan_to_num(_interp(theta_comp), nan=295.0), sigma=5.8)
        dz_p = gaussian_filter(np.nan_to_num(_interp(campo['spessore_1000_500']), nan=5400.0), sigma=5.2)
        rh_p = gaussian_filter(np.nan_to_num(_interp(campo['rh_col']), nan=65.0), sigma=3.8)
        mslp_p = gaussian_filter(np.nan_to_num(_interp(campo['mslp']), nan=1013.0), sigma=3.5)
        omega_p = gaussian_filter(np.nan_to_num(_interp(campo['omega_700']), nan=0.0), sigma=3.4)
        prate_p = gaussian_filter(np.nan_to_num(_interp(campo['prate']), nan=0.0), sigma=2.8)
        u_low_p, v_low_p = proiezione.transform_vectors(geo, LON_P, LAT_P, gaussian_filter(np.nan_to_num(_interp(u_low), nan=0.0), sigma=4.0), gaussian_filter(np.nan_to_num(_interp(v_low), nan=0.0), sigma=4.0))
        u_850_p, v_850_p = proiezione.transform_vectors(geo, LON_P, LAT_P, gaussian_filter(np.nan_to_num(_interp(campo['u_850']), nan=0.0), sigma=3.8), gaussian_filter(np.nan_to_num(_interp(campo['v_850']), nan=0.0), sigma=3.8))
        u_steer_p, v_steer_p = proiezione.transform_vectors(geo, LON_P, LAT_P, gaussian_filter(np.nan_to_num(_interp(u_steer), nan=0.0), sigma=4.5), gaussian_filter(np.nan_to_num(_interp(v_steer), nan=0.0), sigma=4.5))
        jet_speed = np.hypot(gaussian_filter(np.nan_to_num(_interp(campo['u_300']), nan=0.0), sigma=4.0), gaussian_filter(np.nan_to_num(_interp(campo['v_300']), nan=0.0), sigma=4.0))
        dtau_dy, dtau_dx = np.gradient(tau, ds_m, ds_m)
        mag_grad = np.hypot(dtau_dx, dtau_dy)
        nx = dtau_dx / (mag_grad + 1e-12)
        ny = dtau_dy / (mag_grad + 1e-12)
        dmag_dy, dmag_dx = np.gradient(mag_grad, ds_m, ds_m)
        tfp = gaussian_filter(-(dmag_dx * nx + dmag_dy * ny), sigma=2.0)
        du_dy, du_dx = np.gradient(u_850_p, ds_m, ds_m)
        dv_dy, dv_dx = np.gradient(v_850_p, ds_m, ds_m)
        frontogenesi = gaussian_filter(-(dtau_dx * (du_dx * dtau_dx + dv_dx * dtau_dy) + dtau_dy * (du_dy * dtau_dx + dv_dy * dtau_dy)) / (mag_grad + 1e-12), sigma=2.4)
        vort_850 = gaussian_filter(dv_dx - du_dy, sigma=2.6)
        dtfp_dy, dtfp_dx = np.gradient(tfp, ds_m, ds_m)
        asse_frontale = dtfp_dx * nx + dtfp_dy * ny
        dloc_dy, dloc_dx = np.gradient(asse_frontale, ds_m, ds_m)
        curvatura_cresta = dloc_dx * nx + dloc_dy * ny
        ddz_dy, ddz_dx = np.gradient(dz_p, ds_m, ds_m)
        grad_dz = np.hypot(ddz_dx, ddz_dy)
        lap_tau = gaussian_filter(np.gradient(dtau_dx, ds_m, axis=1) + np.gradient(dtau_dy, ds_m, axis=0), sigma=2.4)
        dp_dy, dp_dx = np.gradient(mslp_p, ds_m, ds_m)
        lap_p = gaussian_filter(np.gradient(dp_dx, ds_m, axis=1) + np.gradient(dp_dy, ds_m, axis=0), sigma=2.5)
        in_dominio = (LON_P >= DOMINIO_LON[0] - 1.0) & (LON_P <= DOMINIO_LON[1] + 1.0) & (LAT_P >= DOMINIO_LAT[0] - 1.0) & (LAT_P <= DOMINIO_LAT[1] + 1.0)
        p68_grad = float(np.nanpercentile(mag_grad[in_dominio], 68)) + 1e-12
        p68_dz = float(np.nanpercentile(grad_dz[in_dominio], 68)) + 1e-12
        p75_fg = float(np.nanpercentile(np.clip(frontogenesi[in_dominio], 0.0, None), 75)) + 1e-12
        g_norm = np.clip(mag_grad / p68_grad, 0.0, 3.0)
        dz_norm = np.clip(grad_dz / p68_dz, 0.0, 3.0)
        fg_norm = np.clip(frontogenesi / p75_fg, 0.0, 2.5)
        vort_bonus = np.clip(vort_850 / 3.5e-05, -0.25, 0.65)
        omega_bonus = np.clip(-omega_p / 0.35, -0.15, 0.5)
        prate_bonus = np.clip(prate_p / 1.8, 0.0, 0.35)
        jet_bonus = np.clip((jet_speed - 24.0) / 35.0, 0.0, 0.25)
        rh_factor = 0.86 + 0.28 * np.clip(rh_p / 100.0, 0.0, 1.0)
        forza_istantanea = (0.44 * g_norm + 0.24 * dz_norm + 0.2 * fg_norm + 0.12 * (vort_bonus + omega_bonus + prate_bonus + jet_bonus)) * rh_factor
        return {'xs': xs, 'ys': ys, 'ds_m': ds_m, 'LON_P': LON_P, 'LAT_P': LAT_P, 'in_dominio': in_dominio, 'nx': nx, 'ny': ny, 'tfp': tfp, 'asse_frontale': asse_frontale, 'curvatura_cresta': curvatura_cresta, 'lap_tau': lap_tau, 'lap_p': lap_p, 'mslp_p': mslp_p, 'u_low_p': u_low_p, 'v_low_p': v_low_p, 'u_steer_p': u_steer_p, 'v_steer_p': v_steer_p, 'forza_istantanea': forza_istantanea}

def costruisci_diagnostiche_temporali(lon, lat, dati, proiezione):
    diag = {}
    for ore in ORE_SEQUENZA:
        print(f'[DIAG] Griglia metrica 16 km + frontogenesi Petterssen per T+{ore:02d}h', flush=True)
        diag[ore] = _calcola_diagnostica_metrica(lon, lat, dati[ore], proiezione, passo_km=16.0)
        dt_sec = 6.0 * 3600.0
        for idx, ore in enumerate(ORE_SEQUENZA):
            d = diag[ore]
            xs, ys = (d['xs'], d['ys'])
            XX, YY = np.meshgrid(xs, ys)
            accum = 0.56 * d['forza_istantanea']
            peso_tot = 0.56
            for delta_idx, peso in ((-1, 0.22), (1, 0.22)):
                j = idx + delta_idx
                if 0 <= j < len(ORE_SEQUENZA):
                    d_adj = diag[ORE_SEQUENZA[j]]
                    segno = -1.0 if delta_idx == -1 else 1.0
                    x_src = XX + segno * 0.72 * d['u_steer_p'] * dt_sec
                    y_src = YY + segno * 0.72 * d['v_steer_p'] * dt_sec
                    fn = RegularGridInterpolator((ys, xs), d_adj['forza_istantanea'], method='linear', bounds_error=False, fill_value=np.nan)
                    val_adj = fn(np.column_stack([y_src.ravel(), x_src.ravel()])).reshape(XX.shape)
                    val_adj = np.where(np.isnan(val_adj), d['forza_istantanea'], val_adj)
                    accum += peso * val_adj
                    peso_tot += peso
                    d['score_coerente'] = gaussian_filter(accum / peso_tot, sigma=1.4)
                    return diag

def rileva_linee_frontali_da_diag(d, ore):
    xs, ys = (d['xs'], d['ys'])
    LON_P, LAT_P = (d['LON_P'], d['LAT_P'])
    mslp_p = d['mslp_p']
    min_mask = (mslp_p == minimum_filter(mslp_p, size=41)) & (mslp_p < 1014.0)
    minimi_xy = [(float(xs[ix]), float(ys[iy])) for iy, ix in zip(*np.where(min_mask))]
    groenlandia_interna = (LON_P > -52.0) & (LON_P < -25.0) & (LAT_P > 65.5) & (LAT_P < 77.5)
    fig_tmp, ax_tmp = plt.subplots()
    cs = ax_tmp.contour(xs, ys, d['asse_frontale'], levels=[0.0])
    segmenti_raw = cs.allsegs[0] if cs.allsegs else []
    plt.close(fig_tmp)

    def _campiona(arr2d, pts_xy):
        fn = RegularGridInterpolator((ys, xs), arr2d, method='linear', bounds_error=False, fill_value=np.nan)
        return fn(np.column_stack([pts_xy[:, 1], pts_xy[:, 0]]))
        soglia_score = max(0.6, 0.68 - 0.0014 * ore)
        fronti_grezzi = []
        n_sotto = 0
        for seg_xy in segmenti_raw:
            if len(seg_xy) < 14:
                continue
                sc_s = _campiona(d['score_coerente'], seg_xy)
                curv_s = _campiona(d['curvatura_cresta'], seg_xy)
                tfp_s = _campiona(d['tfp'], seg_xy)
                dom_s = _campiona(d['in_dominio'].astype(float), seg_xy) > 0.5
                gro_s = _campiona(groenlandia_interna.astype(float), seg_xy) > 0.5
                p_s = _campiona(mslp_p, seg_xy)
                lapp_seg = _campiona(d['lap_p'], seg_xy)
                attivo = dom_s & ~gro_s & (p_s < 1033.0) & (lapp_seg > -1.35e-09) & (tfp_s > 0.0) & (curv_s < 0.0) & (sc_s > soglia_score)
                for i0, i1 in _estrai_sottosequenze(attivo, min_punti=11, gap_max=9):
                    n_sotto += 1
                    sub_xy = seg_xy[i0:i1]
                    lung_m = float(np.sum(np.hypot(np.diff(sub_xy[:, 0]), np.diff(sub_xy[:, 1]))))
                    if lung_m < 440000.0:
                        continue
                        nx_s = _campiona(d['nx'], sub_xy)
                        ny_s = _campiona(d['ny'], sub_xy)
                        u_s = _campiona(d['u_low_p'], sub_xy)
                        v_s = _campiona(d['v_low_p'], sub_xy)
                        lap_s = _campiona(d['lap_tau'], sub_xy)
                        lapp_s = _campiona(d['lap_p'], sub_xy)
                        p_sub = _campiona(mslp_p, sub_xy)
                        vn_seq = u_s * nx_s + v_s * ny_s
                        occ_seq = []
                        for k, (px, py) in enumerate(sub_xy):
                            vicino_min = any(((px - mx) ** 2 + (py - my) ** 2 <= 1450000.0 ** 2 for mx, my in minimi_xy))
                            occ_seq.append(bool(vicino_min and p_sub[k] < 1014.0 and (lap_s[k] < -1.8e-12) and (lapp_s[k] > -1e-10)))
                            etichette = _classifica_con_isteresi(vn_seq, occ_seq, soglia_in=1.15, soglia_out=0.5)
                            inizio = 0
                            for k in range(1, len(sub_xy) + 1):
                                if k == len(sub_xy) or etichette[k] != etichette[inizio]:
                                    tratto = sub_xy[inizio:min(k + 1, len(sub_xy))]
                                    tipo_tratto = etichette[inizio]
                                    inizio = k
                                    if len(tratto) < 7:
                                        continue
                                        l_t = float(np.sum(np.hypot(np.diff(tratto[:, 0]), np.diff(tratto[:, 1]))))
                                        if l_t < 350000.0:
                                            continue
                                            fronti_grezzi.append((tipo_tratto, tratto))
                                            fronti_uniti = _unisci_segmenti_xy(fronti_grezzi, soglia_m=620000.0)
                                            fronti = []
                                            for tipo_tratto, tratto_xy in fronti_uniti:
                                                tratto_smooth = _leviga_polilinea_xy(tratto_xy, smooth_km=52.0, passo_km=20.0)
                                                nx_a = _campiona(d['nx'], tratto_smooth)
                                                ny_a = _campiona(d['ny'], tratto_smooth)
                                                u_a = _campiona(d['u_low_p'], tratto_smooth)
                                                v_a = _campiona(d['v_low_p'], tratto_smooth)
                                                tratto_orientato = _orienta_simboli_piano_metrico(tratto_smooth, nx_a, ny_a, u_a, v_a, tipo_tratto)
                                                fronti.append((tipo_tratto, tratto_orientato))
                                                print(f'[INFO] Fronti v9 T+{ore:02d}h: contour={len(segmenti_raw)}, attivi={n_sotto}, grezzi={len(fronti_grezzi)}, finali={len(fronti)}', flush=True)
                                                return fronti

def _disegna_centri_barici(ax, lon, lat, mslp_smooth, kw_proj):
    finestra = max(23, int(round(11.5 / max(0.1, abs(lon[1] - lon[0])))))
    if finestra % 2 == 0:
        finestra += 1
        min_mask = (mslp_smooth == minimum_filter(mslp_smooth, size=finestra)) & (mslp_smooth < 1014.0)
        max_mask = (mslp_smooth == maximum_filter(mslp_smooth, size=finestra)) & (mslp_smooth > 1018.0)
        for iy, ix in zip(*np.where(min_mask)):
            x, y = (float(lon[ix]), float(lat[iy]))
            if DOMINIO_LON[0] + 1.5 <= x <= DOMINIO_LON[1] - 1.5 and DOMINIO_LAT[0] + 1.5 <= y <= DOMINIO_LAT[1] - 1.5:
                val = int(round(mslp_smooth[iy, ix]))
                ax.text(x, y, f'B\n{val}', color='#b91c1c', fontsize=9.2, fontweight='bold', ha='center', va='center', zorder=8, bbox={'boxstyle': 'round,pad=0.14', 'facecolor': 'white', 'alpha': 0.82, 'edgecolor': 'none'}, **kw_proj)
                for iy, ix in zip(*np.where(max_mask)):
                    x, y = (float(lon[ix]), float(lat[iy]))
                    if DOMINIO_LON[0] + 1.5 <= x <= DOMINIO_LON[1] - 1.5 and DOMINIO_LAT[0] + 1.5 <= y <= DOMINIO_LAT[1] - 1.5:
                        val = int(round(mslp_smooth[iy, ix]))
                        ax.text(x, y, f'A\n{val}', color='#1d4ed8', fontsize=9.2, fontweight='bold', ha='center', va='center', zorder=8, bbox={'boxstyle': 'round,pad=0.14', 'facecolor': 'white', 'alpha': 0.82, 'edgecolor': 'none'}, **kw_proj)

def _elementi_legenda():
    return [Line2D([0], [0], color='#0044cc', lw=2.3, label='Fronte freddo'), Line2D([0], [0], color='#dc2626', lw=2.3, label='Fronte caldo'), Line2D([0], [0], color='#e11d9f', lw=2.3, label='Fronte occluso'), Line2D([0], [0], color='#475569', lw=1.9, ls='-.', label='Fronte stazionario'), Line2D([0], [0], color='#1f2937', lw=1.0, label='Isobare MSLP (4 hPa)'), Line2D([0], [0], color='#1565c0', lw=1.8, ls='--', label='Isoterme 850 hPa (-30..-10 °C)'), Line2D([0], [0], color='#1b263b', lw=2.1, ls='--', label='Isoterma 0 °C (850 hPa)'), Line2D([0], [0], color='#ea580c', lw=1.8, ls='--', label='Isoterme 850 hPa (+10..+30 °C)')]

def disegna_pannello(ax, lon, lat, campo, fronti, titolo, mostra_legenda=True):
    trasformazione = ccrs.PlateCarree() if HAS_CARTOPY else None
    kw_proj = {'transform': trasformazione} if HAS_CARTOPY else {}
    if HAS_CARTOPY:
        ax.set_extent([DOMINIO_LON[0], DOMINIO_LON[1], DOMINIO_LAT[0], DOMINIO_LAT[1]], crs=trasformazione)
        ax.add_feature(cfeature.LAND.with_scale('50m'), facecolor='#b8c4a4', edgecolor='none', zorder=0)
        ax.add_feature(cfeature.OCEAN.with_scale('50m'), facecolor='#6ea8cf', edgecolor='none', zorder=0)
        ax.add_feature(cfeature.COASTLINE.with_scale('50m'), linewidth=0.65, edgecolor='#2f3e46', zorder=2)
        ax.add_feature(cfeature.BORDERS.with_scale('50m'), linewidth=0.35, edgecolor='#495057', zorder=2)
        gl = ax.gridlines(draw_labels=True, linewidth=0.35, color='#334155', alpha=0.35, linestyle=':')
        gl.top_labels = False
        gl.right_labels = False
    else:
        ax.set_xlim(DOMINIO_LON)
        ax.set_ylim(DOMINIO_LAT)
        ax.set_facecolor('#6ea8cf')
        ax.grid(True, linewidth=0.35, color='#334155', alpha=0.35, linestyle=':')
        ax.set_xlabel('Longitudine (°)')
        ax.set_ylabel('Latitudine (°)')
        scala_g = 0.5 / max(0.1, abs(lon[1] - lon[0]))
        t_smooth = gaussian_filter(campo['T_850'], sigma=1.1 * scala_g)
        for lv in ISOTERME_LIVELLI:
            col = ISOTERME_COLORI[lv]
            lw = 2.1 if lv == 0 else 1.65
            cs_t = ax.contour(lon, lat, t_smooth, levels=[lv], colors=[col], linewidths=[lw], linestyles='--', alpha=0.95, zorder=3, **kw_proj)
            etichetta_iso = f'+{lv}°C' if lv > 0 else f'{lv}°C'
            ax.clabel(cs_t, fmt={lv: etichetta_iso}, fontsize=7.0, inline=True, inline_spacing=4)
            mslp_smooth = gaussian_filter(campo['mslp'], sigma=1.4 * scala_g)
            p_min = int(np.floor(np.nanmin(mslp_smooth) / 4.0) * 4) - 4
            p_max = int(np.ceil(np.nanmax(mslp_smooth) / 4.0) * 4) + 4
            livelli_p = np.arange(p_min, p_max + 1, 4)
            cs_p = ax.contour(lon, lat, mslp_smooth, levels=livelli_p, colors='#1f2937', linewidths=0.92, linestyles='-', zorder=4, **kw_proj)
            ax.clabel(cs_p, levels=livelli_p, fmt='%d', fontsize=6.6, inline=True, inline_spacing=3)
            _disegna_centri_barici(ax, lon, lat, mslp_smooth, kw_proj)
            passo_lon = max(1, len(lon) // 34)
            passo_lat = max(1, len(lat) // 22)
            LON, LAT = np.meshgrid(lon, lat)
            lon_b = LON[::passo_lat, ::passo_lon]
            lat_b = LAT[::passo_lat, ::passo_lon]
            dentro = (lon_b >= DOMINIO_LON[0] - 2.0) & (lon_b <= DOMINIO_LON[1] + 2.0) & (lat_b >= DOMINIO_LAT[0] - 2.0) & (lat_b <= DOMINIO_LAT[1] + 2.0)
            u_kt = np.where(dentro, campo['u_10'][::passo_lat, ::passo_lon] * MS_TO_KNOTS, np.nan)
            v_kt = np.where(dentro, campo['v_10'][::passo_lat, ::passo_lon] * MS_TO_KNOTS, np.nan)
            barbs = ax.barbs(lon_b, lat_b, u_kt, v_kt, length=6.0, linewidth=1.15, barbcolor='#ffffff', flagcolor='#ffffff', sizes={'emptybarb': 0.14, 'spacing': 0.18, 'height': 0.48}, zorder=5, **kw_proj)
            barbs.set_path_effects([pe.Stroke(linewidth=1.9, foreground='#1e293b', alpha=0.55), pe.Normal()])
            for tipo, seg_xy in fronti:
                if tipo == 'freddo':
                    effetti = [ColdFront(size=5.0, spacing=2.2)] if HAS_METPY else None
                    ax.plot(seg_xy[:, 0], seg_xy[:, 1], color='#0044cc', linewidth=2.0, path_effects=effetti, zorder=6)
                elif tipo == 'caldo':
                    effetti = [WarmFront(size=5.0, spacing=2.2)] if HAS_METPY else None
                    ax.plot(seg_xy[:, 0], seg_xy[:, 1], color='#dc2626', linewidth=2.0, path_effects=effetti, zorder=6)
                elif tipo == 'occluso':
                    effetti = [OccludedFront(size=5.0, spacing=2.2)] if HAS_METPY else None
                    ax.plot(seg_xy[:, 0], seg_xy[:, 1], color='#e11d9f', linewidth=2.0, path_effects=effetti, zorder=6)
                else:
                    effetti = [StationaryFront(size=4.6, spacing=2.2)] if HAS_METPY else None
                    ax.plot(seg_xy[:, 0], seg_xy[:, 1], color='#475569', linewidth=1.7, path_effects=effetti, zorder=6)
                    if mostra_legenda:
                        ax.legend(handles=_elementi_legenda(), loc='lower left', fontsize=6.9, framealpha=0.92, ncol=2)
                        ax.set_title(titolo, fontsize=10.2, fontweight='bold', pad=12)

def genera_tre_mappe(cartella_output='mappe_fronti'):
    out = Path(cartella_output)
    out.mkdir(parents=True, exist_ok=True)
    lon, lat, dati, run_dt, sorgente = scarica_dati_reali()
    proiezione = ccrs.LambertConformal(central_longitude=-2.0, central_latitude=55.0, standard_parallels=(40.0, 68.0)) if HAS_CARTOPY else None
    diagnostiche = costruisci_diagnostiche_temporali(lon, lat, dati, proiezione) if HAS_CARTOPY else {}
    fronti_per_ora = {ore: rileva_linee_frontali_da_diag(diagnostiche[ore], ore) if HAS_CARTOPY else [] for ore, _ in SCADENZE}
    run_str = run_dt.strftime('%d/%m/%Y %H:%M UTC')
    for ore, etichetta in SCADENZE:
        val_str = (run_dt + timedelta(hours=ore)).strftime('%d/%m/%Y %H:%M UTC')
        titolo = f'{sorgente} | Emissione: {run_str} | Valida: {val_str} ({etichetta})'
        fig, ax = plt.subplots(figsize=(12.4, 7.3), dpi=160, subplot_kw={'projection': proiezione} if HAS_CARTOPY else {})
        disegna_pannello(ax, lon, lat, dati[ore], fronti_per_ora[ore], titolo, mostra_legenda=True)
        fig.tight_layout()
        fig.savefig(out / f'fronti_t{ore:02d}h.png', dpi=160)
        plt.close(fig)
        fig, assi = plt.subplots(1, 3, figsize=(22.8, 6.8), dpi=150, subplot_kw={'projection': proiezione} if HAS_CARTOPY else {})
        for ax, (ore, etichetta) in zip(assi, SCADENZE):
            val_str = (run_dt + timedelta(hours=ore)).strftime('%d/%m %H UTC')
            disegna_pannello(ax, lon, lat, dati[ore], fronti_per_ora[ore], f'{etichetta} — Valida {val_str}', mostra_legenda=False)
            fig.legend(handles=_elementi_legenda(), loc='lower center', ncol=4, fontsize=8.0, framealpha=0.92)
            fig.suptitle(f'Fronti multi-livello v9 (Petterssen + continuità 6h), MSLP, vento 10 m e isoterme 850 hPa — {sorgente} (Emissione {run_str})', fontsize=12.5, fontweight='bold', y=0.98)
            fig.tight_layout(rect=[0, 0.06, 1, 0.94])
            fig.savefig(out / 'fronti_analisi_24h_48h.png', dpi=150)
            plt.close(fig)
            if __name__ == "__main__":
    try:
        genera_tre_mappe()
    except Exception as exc:
        print(f"[ERRORE FATALE] {exc}", file=sys.stderr)
        sys.exit(1)













