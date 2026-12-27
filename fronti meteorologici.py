"""
Analisi e previsione sinottica automatica in stile Met Office:
  - Dominio: dal Mare del Labrador e Groenlandia fino agli Urali (-72°W .. 65°E, 32°N .. 78°N)
  - Dati reali GFS scaricati da NOAA NOMADS con passaggio automatico ad API JSON Open-Meteo
    (GFS reale, senza chiavi né GRIB2) se NOMADS non risponde
  - Isobare MSLP continue e uniformi su tutta la mappa (ogni 4 hPa) senza buchi
  - Isoterme a 850 hPa tratteggiate (ogni 4 °C, 0 °C evidenziata)
  - Barbe del vento al suolo (10 m) in nodi (mezza = 5 kt, intera = 10 kt, triangolo = 50 kt)
  - Fronti caldi (rosso + semicerchi), freddi (blu + triangoli), occlusi (magenta + misti)
    e stazionari (grigio-blu tratteggiato) con TFP di Hewson + vorticità a 850 hPa
    + levigatura B-spline e orientamento automatico dei simboli MetPy
"""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import numpy as np
import matplotlib.pyplot as plt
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


DOMINIO_LON = (-72.0, 65.0)
DOMINIO_LAT = (32.0, 78.0)
SCADENZE = [
    (0, "Analisi (T + 00 h)"),
    (24, "Previsione a 24 ore (T + 24 h)"),
    (48, "Previsione a 48 ore (T + 48 h)"),
]
MS_TO_KNOTS = 1.9438444924


def _estrai_griglia_da_grib(percorso_grib):
    """Legge da un file GRIB2 GFS (0.5°) i campi necessari sul dominio."""
    import cfgrib

    ds_850 = cfgrib.open_dataset(percorso_grib, filter_by_keys={"typeOfLevel": "isobaricInhPa", "level": 850})
    ds_mslp = cfgrib.open_dataset(percorso_grib, filter_by_keys={"typeOfLevel": "meanSea"})
    ds_10m = cfgrib.open_dataset(percorso_grib, filter_by_keys={"typeOfLevel": "heightAboveGround", "level": 10})

    def _normalizza(ds):
        lon_name = "longitude" if "longitude" in ds.coords else "lon"
        lat_name = "latitude" if "latitude" in ds.coords else "lat"
        lon_vals = ((ds[lon_name].values + 180.0) % 360.0) - 180.0
        ds = ds.assign_coords({lon_name: lon_vals}).sortby(lon_name).sortby(lat_name)
        return ds.sel({lon_name: slice(DOMINIO_LON[0], DOMINIO_LON[1]), lat_name: slice(DOMINIO_LAT[0], DOMINIO_LAT[1])})

    ds_850 = _normalizza(ds_850)
    ds_mslp = _normalizza(ds_mslp)
    ds_10m = _normalizza(ds_10m)

    lon = ds_850["longitude"].values.astype(float)
    lat = ds_850["latitude"].values.astype(float)

    t850 = ds_850["t"].values.astype(float) - 273.15
    rh850 = ds_850["r"].values.astype(float)
    u850 = ds_850["u"].values.astype(float)
    v850 = ds_850["v"].values.astype(float)

    nome_p = "prmsl" if "prmsl" in ds_mslp.data_vars else list(ds_mslp.data_vars)[0]
    mslp = ds_mslp[nome_p].values.astype(float) / 100.0

    u10 = ds_10m["u10"].values.astype(float)
    v10 = ds_10m["v10"].values.astype(float)

    return lon, lat, {
        "T_850": t850,
        "RH_850": rh850,
        "u_850": u850,
        "v_850": v850,
        "mslp": mslp,
        "u_10": u10,
        "v_10": v10,
    }


def scarica_gfs_reale(cartella_cache="cache_gfs"):
    """Scarica da NOAA NOMADS (gfs.0p50) la corsa sinottica più recente disponibile."""
    cache = Path(cartella_cache)
    cache.mkdir(parents=True, exist_ok=True)

    adesso = datetime.now(timezone.utc) - timedelta(hours=4)
    ora_ciclo = (adesso.hour // 6) * 6
    base = adesso.replace(hour=ora_ciclo, minute=0, second=0, microsecond=0)
    candidati = [base - timedelta(hours=6 * k) for k in range(5)]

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
                    "lev_850_mb": "on",
                    "lev_mean_sea_level": "on",
                    "lev_10_m_above_ground": "on",
                    "subregion": "",
                    "leftlon": str(DOMINIO_LON[0]),
                    "rightlon": str(DOMINIO_LON[1]),
                    "toplat": str(DOMINIO_LAT[1]),
                    "bottomlat": str(DOMINIO_LAT[0]),
                }
                url = f"{base_url}?{urlencode(parametri)}"
                req = Request(url, headers={"User-Agent": "Mozilla/5.0 Mappameteo"})
                file_grib = cache / f"gfs_{ymd}_{hh}_f{fhr}.grib2"
                with urlopen(req, timeout=45) as resp:
                    contenuto = resp.read()
                if len(contenuto) < 50_000:
                    raise RuntimeError("Risposta GRIB2 incompleta")
                file_grib.write_bytes(contenuto)
                lon_ref, lat_ref, campo = _estrai_griglia_da_grib(file_grib)
                dati[ore] = campo
            etichetta_run = f"GFS 0.5° run {run_dt.strftime('%d/%m/%Y %H UTC')}"
            return lon_ref, lat_ref, dati, etichetta_run
        except Exception as exc:
            print(f"NOMADS {ymd} {hh}Z non disponibile: {exc}")
    raise RuntimeError("Nessuna corsa GFS recente disponibile su NOMADS.")


def scarica_open_meteo_griglia(passo_lon=3.0, passo_lat=2.5):
    """Sorgente reale JSON di riserva (Open-Meteo GFS, senza chiavi API né GRIB2)."""
    lon_c = np.arange(DOMINIO_LON[0], DOMINIO_LON[1] + 0.01, passo_lon)
    lat_c = np.arange(DOMINIO_LAT[0], DOMINIO_LAT[1] + 0.01, passo_lat)
    LON_C, LAT_C = np.meshgrid(lon_c, lat_c)
    punti_lat = LAT_C.ravel()
    punti_lon = LON_C.ravel()

    variabili = ",".join([
        "pressure_msl",
        "temperature_850hPa",
        "relative_humidity_850hPa",
        "wind_speed_850hPa",
        "wind_direction_850hPa",
        "wind_speed_10m",
        "wind_direction_10m",
    ])

    n_tot = len(punti_lat)
    dati_c = {ore: {k: np.empty(n_tot, dtype=float) for k in ("mslp", "T_850", "RH_850", "u_850", "v_850", "u_10", "v_10")} for ore, _ in SCADENZE}
    ora_run_str = None

    batch_size = 180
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
            if ora_run_str is None:
                ora_run_str = hourly["time"][0].replace("T", " ") + " UTC"
            for ore, _ in SCADENZE:
                t_idx = min(ore, len(hourly["time"]) - 1)
                w850 = float(hourly["wind_speed_850hPa"][t_idx] or 0.0)
                d850 = np.deg2rad(float(hourly["wind_direction_850hPa"][t_idx] or 0.0))
                w10 = float(hourly["wind_speed_10m"][t_idx] or 0.0)
                d10 = np.deg2rad(float(hourly["wind_direction_10m"][t_idx] or 0.0))

                dati_c[ore]["mslp"][idx] = float(hourly["pressure_msl"][t_idx] or 1013.25)
                dati_c[ore]["T_850"][idx] = float(hourly["temperature_850hPa"][t_idx] or 0.0)
                dati_c[ore]["RH_850"][idx] = float(hourly["relative_humidity_850hPa"][t_idx] or 50.0)
                dati_c[ore]["u_850"][idx] = -w850 * np.sin(d850)
                dati_c[ore]["v_850"][idx] = -w850 * np.cos(d850)
                dati_c[ore]["u_10"][idx] = -w10 * np.sin(d10)
                dati_c[ore]["v_10"][idx] = -w10 * np.cos(d10)

    lon_fine = np.arange(DOMINIO_LON[0], DOMINIO_LON[1] + 0.01, 0.5)
    lat_fine = np.arange(DOMINIO_LAT[0], DOMINIO_LAT[1] + 0.01, 0.5)
    LON_F, LAT_F = np.meshgrid(lon_fine, lat_fine)
    punti_fine = np.column_stack([LAT_F.ravel(), LON_F.ravel()])

    dati = {}
    shape_c = (len(lat_c), len(lon_c))
    for ore, _ in SCADENZE:
        dati[ore] = {}
        for k, arr in dati_c[ore].items():
            interp = RegularGridInterpolator((lat_c, lon_c), arr.reshape(shape_c), method="cubic", bounds_error=False, fill_value=None)
            dati[ore][k] = interp(punti_fine).reshape(LON_F.shape)

    etichetta = f"GFS reale (Open-Meteo) — base {ora_run_str}"
    return lon_fine, lat_fine, dati, etichetta


def genera_campi_sintetici(dlon=0.5, dlat=0.5):
    """Fallback sintetico continuo usato solo in assenza totale di connessione."""
    lon = np.arange(DOMINIO_LON[0], DOMINIO_LON[1] + dlon / 2, dlon)
    lat = np.arange(DOMINIO_LAT[0], DOMINIO_LAT[1] + dlat / 2, dlat)
    LON, LAT = np.meshgrid(lon, lat)

    dati = {}
    for ore, _ in SCADENZE:
        sh = 0.40 * ore
        sfondo = (
            1015.0
            + 9.0 * np.sin(np.deg2rad((LAT - 46.0) * -2.2))
            + 5.5 * np.cos(np.deg2rad((LON + 14.0 - sh) * 2.4)) * np.cos(np.deg2rad((LAT - 52.0) * 1.9))
            + 3.5 * np.sin(np.deg2rad((LON - 28.0) * 3.1)) * np.sin(np.deg2rad((LAT - 40.0) * 2.5))
        )

        centri = [
            (-52.0 + 0.25 * ore, 60.0, 14.0, 9.0, -34.0),
            (-36.0 + 0.35 * ore, 63.0, 13.0, 8.0, -38.0),
            (-5.0 + 0.30 * ore, 65.0, 14.0, 8.5, -24.0),
            (37.0 + 0.20 * ore, 60.5, 16.0, 9.5, -16.0),
            (-16.0 + 0.14 * ore, 39.0, 22.0, 11.0, +24.0),
            (18.0 + 0.10 * ore, 51.0, 16.0, 9.5, +14.0),
            (56.0, 56.0, 15.0, 10.5, +18.0),
        ]
        mslp = sfondo.copy()
        for cx, cy, sx, sy, amp in centri:
            mslp += amp * np.exp(-(((LON - cx) / sx) ** 2 + ((LAT - cy) / sy) ** 2))

        lingua_calda_1 = 8.5 * np.exp(-((LON - (-22.0 + sh) + 0.55 * (LAT - 55.0)) / 5.5) ** 2) * np.exp(-((LAT - 53.0) / 12.0) ** 2)
        lingua_calda_2 = 7.0 * np.exp(-((LON - (38.0 + 0.2 * ore) + 0.45 * (LAT - 56.0)) / 5.5) ** 2) * np.exp(-((LAT - 54.0) / 11.0) ** 2)
        salto_freddo_1 = -6.5 * np.tanh((LON - (-27.0 + sh) + 0.48 * (LAT - 52.0)) / 4.2) * np.exp(-((LAT - 47.0) / 15.0) ** 2)
        T_850 = 9.0 - 0.50 * (LAT - 35.0) + lingua_calda_1 + lingua_calda_2 + salto_freddo_1

        RH_850 = np.clip(
            58.0
            + 34.0 * np.exp(-((LON - (-26.0 + sh) + 0.48 * (LAT - 52.0)) / 5.5) ** 2)
            + 32.0 * np.exp(-((LON - (-21.0 + sh) + 0.55 * (LAT - 55.0)) / 5.5) ** 2)
            + 28.0 * np.exp(-((LON - (38.0 + 0.2 * ore) + 0.45 * (LAT - 56.0)) / 5.5) ** 2),
            20.0,
            98.0,
        )

        dlon_m = np.deg2rad(np.gradient(lon)) * 6_371_000.0 * np.cos(np.deg2rad(LAT))
        dlat_m = np.deg2rad(np.gradient(lat))[:, None] * 6_371_000.0
        dp_dy, dp_dx = np.gradient(mslp * 100.0)
        dp_dx = dp_dx / dlon_m
        dp_dy = dp_dy / dlat_m

        f_coriolis = 2.0 * 7.2921e-5 * np.sin(np.deg2rad(np.clip(LAT, 25.0, 85.0)))
        u_geo = -dp_dy / (1.225 * f_coriolis)
        v_geo = dp_dx / (1.225 * f_coriolis)

        angolo = np.deg2rad(22.0)
        u_10 = 0.62 * (u_geo * np.cos(angolo) - v_geo * np.sin(angolo))
        v_10 = 0.62 * (u_geo * np.sin(angolo) + v_geo * np.cos(angolo))

        dati[ore] = {
            "T_850": T_850,
            "RH_850": RH_850,
            "u_850": 1.15 * u_geo,
            "v_850": 1.15 * v_geo,
            "mslp": mslp,
            "u_10": u_10,
            "v_10": v_10,
        }
    return lon, lat, dati, "Campi sintetici (fallback offline)"


def calcola_theta_e_850(T_850, RH_850):
    if HAS_METPY:
        p = 850.0 * units.hPa
        T = T_850 * units.degC
        Td = mpcalc.dewpoint_from_relative_humidity(T, np.clip(RH_850, 1.0, 100.0) * units.percent)
        return mpcalc.equivalent_potential_temperature(p, T, Td).magnitude

    es = 6.112 * np.exp(17.67 * T_850 / (T_850 + 243.5))
    e = np.clip(RH_850, 1.0, 100.0) / 100.0 * es
    r = 0.622 * e / (850.0 - e)
    T_k = T_850 + 273.15
    theta = T_k * (1000.0 / 850.0) ** 0.2854
    return theta * np.exp((2.5e6 * r) / (1004.0 * T_k))


def _leviga_polilinea(seg, n_out=None):
    """Applica una B-spline morbida (stile analisi Met Office) alla linea frontale."""
    if len(seg) < 6:
        return seg
    dist = np.hypot(np.diff(seg[:, 0]), np.diff(seg[:, 1]))
    keep = np.concatenate([[True], dist > 1e-4])
    pts = seg[keep]
    if len(pts) < 6:
        return pts
    try:
        tck, _ = splprep([pts[:, 0], pts[:, 1]], s=0.8, k=3)
        if n_out is None:
            n_out = max(24, min(140, len(pts) * 2))
        u_new = np.linspace(0.0, 1.0, n_out)
        xs, ys = splev(u_new, tck)
        return np.column_stack([xs, ys])
    except Exception:
        return pts


def _orienta_segmento_metpy(seg, nx_m, ny_m, tipo):
    """
    Orienta il segmento in modo che triangoli e semicerchi di MetPy puntino nella
    direzione fisica di avanzamento (verso il caldo per il fronte freddo, verso il
    freddo per il fronte caldo e l'occlusione).
    """
    if len(seg) < 2:
        return seg
    tx = float(seg[-1, 0] - seg[0, 0])
    ty = float(seg[-1, 1] - seg[0, 1])
    rx, ry = ty, -tx
    dot_caldo = rx * nx_m + ry * ny_m
    if tipo == "freddo" and dot_caldo < 0:
        return seg[::-1].copy()
    if tipo in ("caldo", "occluso") and dot_caldo > 0:
        return seg[::-1].copy()
    return seg


def _filtro_maggioranza(etichette, finestra=7):
    n = len(etichette)
    half = finestra // 2
    out = list(etichette)
    for i in range(n):
        blocco = etichette[max(0, i - half):min(n, i + half + 1)]
        out[i] = max(set(blocco), key=blocco.count)
    return out


def rileva_linee_frontali(lon, lat, T_850, RH_850, u_850, v_850, mslp=None, sigma=3.4, soglia_v=1.2):
    """
    Algoritmo frontale avanzato ispirato all'analisi sinottica Met Office:
      1. theta_e a 850 hPa filtrato (sigma=3.4) per curve continue senza rumore orografico.
      2. Thermal Front Parameter (TFP) di Hewson (1998) combinato con vorticità a 850 hPa.
      3. Classificazione in occluso (cresta calda TROWAL presso minimi depressionari),
         freddo (avvezione fredda), caldo (avvezione calda) e stazionario.
      4. Levigatura B-spline e orientamento automatico dei simboli MetPy.
    """
    LON, LAT = np.meshgrid(lon, lat)
    theta_e = calcola_theta_e_850(T_850, RH_850)
    tau = gaussian_filter(theta_e, sigma=sigma)

    dlon_m = np.deg2rad(np.gradient(lon)) * 6_371_000.0 * np.cos(np.deg2rad(LAT))
    dlat_m = np.deg2rad(np.gradient(lat))[:, None] * 6_371_000.0

    dtau_dy, dtau_dx = np.gradient(tau)
    dtau_dx = dtau_dx / dlon_m
    dtau_dy = dtau_dy / dlat_m
    mag_grad = np.hypot(dtau_dx, dtau_dy)

    nx = dtau_dx / (mag_grad + 1e-12)
    ny = dtau_dy / (mag_grad + 1e-12)

    dmag_dy, dmag_dx = np.gradient(mag_grad)
    dmag_dx = dmag_dx / dlon_m
    dmag_dy = dmag_dy / dlat_m

    tfp = -(dmag_dx * nx + dmag_dy * ny)
    tfp_s = gaussian_filter(tfp, sigma=1.4)

    d2x = np.gradient(dtau_dx, axis=1) / dlon_m
    d2y = np.gradient(dtau_dy, axis=0) / dlat_m
    lap_tau = gaussian_filter(d2x + d2y, sigma=1.8)

    dv_dx = np.gradient(gaussian_filter(v_850, sigma=2.0), axis=1) / dlon_m
    du_dy = np.gradient(gaussian_filter(u_850, sigma=2.0), axis=0) / dlat_m
    vort_850 = dv_dx - du_dy

    minimi_xy = []
    if mslp is not None:
        mslp_s = gaussian_filter(mslp, sigma=1.2)
        min_mask = (mslp_s == minimum_filter(mslp_s, size=21)) & (mslp_s < 1008.0)
        for iy, ix in zip(*np.where(min_mask)):
            minimi_xy.append((float(lon[ix]), float(lat[iy])))

    soglia_grad = max(1.0e-5, float(np.nanpercentile(mag_grad, 72)))
    maschera = (mag_grad > soglia_grad) & (vort_850 > -1.5e-5)
    loc_filtrato = np.where(maschera, tfp_s, np.nan)
    livello_tfp = float(np.nanpercentile(np.abs(tfp_s[maschera]), 48)) if np.any(maschera) else 1e-11

    fig_tmp, ax_tmp = plt.subplots()
    cs = ax_tmp.contour(lon, lat, loc_filtrato, levels=[livello_tfp])
    segmenti_raw = cs.allsegs[0] if cs.allsegs else []
    plt.close(fig_tmp)

    fronti = []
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
            p_val = float(mslp[iy, ix]) if mslp is not None else 1013.0
            vicino_min = any(((px - mx) ** 2 + (py - my) ** 2) <= 13.0 ** 2 for mx, my in minimi_xy)

            if vicino_min and p_val < 1005.0 and lap_tau[iy, ix] < -1.0e-11:
                etichette_raw.append("occluso")
            else:
                vn = float(u_850[iy, ix] * nx[iy, ix] + v_850[iy, ix] * ny[iy, ix])
                if vn > soglia_v:
                    etichette_raw.append("freddo")
                elif vn < -soglia_v:
                    etichette_raw.append("caldo")
                else:
                    etichette_raw.append("stazionario")

        etichette = _filtro_maggioranza(etichette_raw, finestra=7)

        inizio = 0
        for i in range(1, len(seg) + 1):
            if i == len(seg) or etichette[i] != etichette[inizio]:
                tratto = seg[inizio:min(i + 1, len(seg))]
                inizio = i
                if len(tratto) < 7:
                    continue
                l_tratto = float(np.sum(np.hypot(np.diff(tratto[:, 0]), np.diff(tratto[:, 1]))))
                if l_tratto < 3.5:
                    continue
                tratto_smooth = _leviga_polilinea(tratto)
                ix_m = int(np.clip(np.searchsorted(lon, np.mean(tratto_smooth[:, 0])), 0, len(lon) - 1))
                iy_m = int(np.clip(np.searchsorted(lat, np.mean(tratto_smooth[:, 1])), 0, len(lat) - 1))
                tipo_tratto = etichette[max(0, i - 1)]
                tratto_orientato = _orienta_segmento_metpy(tratto_smooth, float(nx[iy_m, ix_m]), float(ny[iy_m, ix_m]), tipo_tratto)
                fronti.append((tipo_tratto, tratto_orientato))
    return fronti


def _disegna_centri_barici(ax, lon, lat, mslp_smooth, kw_proj):
    """Disegna i minimi (B) e massimi (A) su tutto il dominio dal Labrador agli Urali."""
    finestra = 21
    min_mask = (mslp_smooth == minimum_filter(mslp_smooth, size=finestra)) & (mslp_smooth < 1012.0)
    max_mask = (mslp_smooth == maximum_filter(mslp_smooth, size=finestra)) & (mslp_smooth > 1018.0)

    for iy, ix in zip(*np.where(min_mask)):
        if 2 <= iy < len(lat) - 2 and 2 <= ix < len(lon) - 2:
            val = int(round(mslp_smooth[iy, ix]))
            ax.text(lon[ix], lat[iy], f"B\n{val}", color="#b91c1c", fontsize=9.0, fontweight="bold", ha="center", va="center", zorder=7, bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "alpha": 0.78, "edgecolor": "none"}, **kw_proj)

    for iy, ix in zip(*np.where(max_mask)):
        if 2 <= iy < len(lat) - 2 and 2 <= ix < len(lon) - 2:
            val = int(round(mslp_smooth[iy, ix]))
            ax.text(lon[ix], lat[iy], f"A\n{val}", color="#1d4ed8", fontsize=9.0, fontweight="bold", ha="center", va="center", zorder=7, bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "alpha": 0.78, "edgecolor": "none"}, **kw_proj)


def _elementi_legenda():
    return [
        Line2D([0], [0], color="#0044cc", lw=2.2, label="Fronte freddo"),
        Line2D([0], [0], color="#d62828", lw=2.2, label="Fronte caldo"),
        Line2D([0], [0], color="#c112c1", lw=2.2, label="Fronte occluso"),
        Line2D([0], [0], color="#5a6270", lw=1.9, ls="-.", label="Fronte stazionario"),
        Line2D([0], [0], color="#222222", lw=0.95, label="Isobare MSLP (4 hPa)"),
        Line2D([0], [0], color="#111111", lw=1.35, ls="--", label="Isoterma 0 °C (850 hPa)"),
        Line2D([0], [0], color="#b2182b", lw=0.85, ls="--", label="Isoterme > 0 °C / < 0 °C (blu)"),
        Line2D([0], [0], color="#2c3e50", lw=0.95, label="Barbe vento 10 m (5 / 10 / 50 kt)"),
    ]


def disegna_pannello(ax, lon, lat, campo, titolo, mostra_legenda=True):
    trasformazione = ccrs.PlateCarree() if HAS_CARTOPY else None
    kw_proj = {"transform": trasformazione} if HAS_CARTOPY else {}

    if HAS_CARTOPY:
        ax.set_extent([DOMINIO_LON[0], DOMINIO_LON[1], DOMINIO_LAT[0], DOMINIO_LAT[1]], crs=trasformazione)
        ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#f3efe6", edgecolor="none", zorder=0)
        ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#dcebf7", edgecolor="none", zorder=0)
        ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.65, edgecolor="#444444", zorder=2)
        ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.35, edgecolor="#777777", zorder=2)
        gl = ax.gridlines(draw_labels=True, linewidth=0.35, color="#8f9aa5", alpha=0.48, linestyle=":")
        gl.top_labels = False
        gl.right_labels = False
    else:
        ax.set_xlim(DOMINIO_LON)
        ax.set_ylim(DOMINIO_LAT)
        ax.grid(True, linewidth=0.35, color="#8f9aa5", alpha=0.48, linestyle=":")
        ax.set_xlabel("Longitudine (°)")
        ax.set_ylabel("Latitudine (°)")

    # Isoterme a 850 hPa tratteggiate su tutta la mappa
    t_smooth = gaussian_filter(campo["T_850"], sigma=1.0)
    livelli_t = np.arange(-36, 32, 4)
    colori_t = ["#b2182b" if lv > 0 else ("#111111" if lv == 0 else "#2166ac") for lv in livelli_t]
    spessori_t = [1.35 if lv == 0 else 0.72 for lv in livelli_t]
    cs_t = ax.contour(lon, lat, t_smooth, levels=livelli_t, colors=colori_t, linewidths=spessori_t, linestyles="--", alpha=0.80, zorder=3, **kw_proj)
    ax.clabel(cs_t, fmt="%d°C", fontsize=6.2, inline=True, inline_spacing=3)

    # Isobare MSLP continue e uniformi ogni 4 hPa su tutta la mappa (come le isoterme, zero buchi)
    mslp_smooth = gaussian_filter(campo["mslp"], sigma=1.4)
    p_min = int(np.floor(np.nanmin(mslp_smooth) / 4.0) * 4) - 4
    p_max = int(np.ceil(np.nanmax(mslp_smooth) / 4.0) * 4) + 4
    livelli_p = np.arange(p_min, p_max + 1, 4)
    cs_p = ax.contour(lon, lat, mslp_smooth, levels=livelli_p, colors="#222222", linewidths=0.90, linestyles="-", zorder=4, **kw_proj)
    ax.clabel(cs_p, levels=livelli_p, fmt="%d", fontsize=6.6, inline=True, inline_spacing=3)
    _disegna_centri_barici(ax, lon, lat, mslp_smooth, kw_proj)

    # Barbe meteorologiche del vento al suolo (10 m) in nodi
    passo_lon = max(1, len(lon) // 22)
    passo_lat = max(1, len(lat) // 14)
    LON, LAT = np.meshgrid(lon, lat)
    u_kt = campo["u_10"][::passo_lat, ::passo_lon] * MS_TO_KNOTS
    v_kt = campo["v_10"][::passo_lat, ::passo_lon] * MS_TO_KNOTS
    ax.barbs(LON[::passo_lat, ::passo_lon], LAT[::passo_lat, ::passo_lon], u_kt, v_kt, length=4.6, linewidth=0.55, barbcolor="#2c3e50", flagcolor="#2c3e50", sizes={"emptybarb": 0.11, "spacing": 0.16, "height": 0.40}, zorder=5, **kw_proj)

    # Fronti sinottici continui e orientati in stile Met Office
    fronti = rileva_linee_frontali(lon, lat, campo["T_850"], campo["RH_850"], campo["u_850"], campo["v_850"], mslp=mslp_smooth)
    for tipo, seg in fronti:
        if tipo == "freddo":
            effetti = [ColdFront(size=6.5, spacing=1.7)] if HAS_METPY else None
            ax.plot(seg[:, 0], seg[:, 1], color="#0044cc", linewidth=2.1, path_effects=effetti, zorder=6, **kw_proj)
        elif tipo == "caldo":
            effetti = [WarmFront(size=6.5, spacing=1.7)] if HAS_METPY else None
            ax.plot(seg[:, 0], seg[:, 1], color="#d62828", linewidth=2.1, path_effects=effetti, zorder=6, **kw_proj)
        elif tipo == "occluso":
            effetti = [OccludedFront(size=6.5, spacing=1.7)] if HAS_METPY else None
            ax.plot(seg[:, 0], seg[:, 1], color="#c112c1", linewidth=2.1, path_effects=effetti, zorder=6, **kw_proj)
        else:
            effetti = [StationaryFront(size=6.0, spacing=1.7)] if HAS_METPY else None
            ax.plot(seg[:, 0], seg[:, 1], color="#5a6270", linewidth=1.8, path_effects=effetti, zorder=6, **kw_proj)

    if mostra_legenda:
        ax.legend(handles=_elementi_legenda(), loc="lower left", fontsize=7.0, framealpha=0.92, ncol=2)

    ax.set_title(titolo, fontsize=10.5, fontweight="bold", pad=12)


def genera_tre_mappe(cartella_output="mappe_fronti"):
    out = Path(cartella_output)
    out.mkdir(parents=True, exist_ok=True)

    try:
        lon, lat, dati, etichetta_run = scarica_gfs_reale()
    except Exception as exc_nomads:
        print(f"NOMADS non disponibile ({exc_nomads}), passo a Open-Meteo GFS reale...")
        try:
            lon, lat, dati, etichetta_run = scarica_open_meteo_griglia()
        except Exception as exc_om:
            print(f"Open-Meteo non disponibile ({exc_om}), uso fallback sintetico.")
            lon, lat, dati, etichetta_run = genera_campi_sintetici()

    proiezione = ccrs.LambertConformal(central_longitude=-3.5, central_latitude=55.0, standard_parallels=(40.0, 68.0)) if HAS_CARTOPY else None

    for ore, etichetta in SCADENZE:
        fig, ax = plt.subplots(figsize=(12.2, 7.2), dpi=160, subplot_kw={"projection": proiezione} if HAS_CARTOPY else {})
        disegna_pannello(ax, lon, lat, dati[ore], f"{etichetta_run} — {etichetta}", mostra_legenda=True)
        fig.tight_layout()
        fig.savefig(out / f"fronti_t{ore:02d}h.png", dpi=160)
        plt.close(fig)

    fig, assi = plt.subplots(1, 3, figsize=(22.5, 6.6), dpi=150, subplot_kw={"projection": proiezione} if HAS_CARTOPY else {})
    for ax, (ore, etichetta) in zip(assi, SCADENZE):
        disegna_pannello(ax, lon, lat, dati[ore], etichetta, mostra_legenda=False)
    fig.legend(handles=_elementi_legenda(), loc="lower center", ncol=4, fontsize=8.0, framealpha=0.92)
    fig.suptitle(f"Fronti meteorologici, MSLP (hPa), barbe vento 10 m (kt) e isoterme a 850 hPa — {etichetta_run}", fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0.06, 1, 0.94])
    fig.savefig(out / "fronti_analisi_24h_48h.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    genera_tre_mappe()


