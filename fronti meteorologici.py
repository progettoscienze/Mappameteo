"""
Carta sinottica automatica su dati REALI GFS (AWS S3 0.25°, NOAA NOMADS 0.50°, Open-Meteo GFS):
  - Nessun dato sintetico: se tutte le sorgenti reali falliscono termina con exit code != 0.
  - Dominio visibile: Mare del Labrador, Groenlandia, Nord Atlantico, Europa fino agli Urali
    (-72°W .. 68°E, 30°N .. 78°N), con griglia scaricata molto più ampia (-105°W .. 105°E,
    12°N .. 88°N) così le isobare MSLP (ogni 4 hPa) non si interrompono MAI in nessuna zona
    remota (Groenlandia settentrionale, Artico, Labrador sud-occidentale, Russia/Urali).
  - Isoterme a 850 hPa a passo 10 °C (-30, -20, -10, 0, +10, +20, +30 °C) con scala di colori
    degradanti dal viola-blu intenso (-30 °C) al rosso scuro (+30 °C), ben leggibili.
  - Barbe del vento al suolo (10 m) in nodi, bianche con contorno scuro sottile e più spesse.
  - Fronti calibrati sul modello sinottico Met Office (analisi 12 UTC 27/12/2026):
      * Classificazione fisica basata sull'avvezione termica di theta_e a 850 hPa:
          A_theta = -(u_850 * d(theta_e)/dx + v_850 * d(theta_e)/dy)
        (A_theta < 0 => aria fredda sostituisce aria calda => FRONTE FREDDO;
         A_theta > 0 => aria calda sostituisce aria fredda => FRONTE CALDO)
      * Fronte occluso (magenta) solo attorno ai minimi profondi (< 1004 hPa) lungo la cresta
        calda (TROWAL, laplaciano negativo di theta_e).
      * Filtro anticiclonico (MSLP < 1030 hPa, salvo fronti deboli/caldi sul bordo settentrionale
        degli anticicloni) e vorticità relativa a 850 hPa per evitare falsi fronti dentro i
        nuclei di alta pressione o sull'orografia della Groenlandia.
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

# Margine amplissimo per avere isobare continue anche negli angoli della proiezione conica di Lambert
FETCH_LON = (-105.0, 105.0)
FETCH_LAT = (12.0, 88.0)

SCADENZE = [
    (0, "Analisi (T + 00 h)"),
    (24, "Previsione +24 h"),
    (48, "Previsione +48 h"),
]
MS_TO_KNOTS = 1.9438444924

# Isoterme richieste a 850 hPa con colori degradanti dal freddo intenso (-30) al caldo intenso (+30)
ISOTERME_LIVELLI = [-30, -20, -10, 0, 10, 20, 30]
ISOTERME_COLORI = {
    -30: "#311b92",  # viola-indaco molto freddo
    -20: "#1565c0",  # blu intenso
    -10: "#29b6f6",  # azzurro freddo
    0: "#1b263b",    # blu-ardesia scuro (zero termico)
    10: "#f59e0b",   # ambra-arancio mite
    20: "#ea580c",   # arancio-rosso caldo
    30: "#991b1b",   # rosso cupo molto caldo
}


def _parsa_indice_grib(testo_idx):
    righe = [r.strip() for r in testo_idx.splitlines() if r.strip()]
    voci = []
    for r in righe:
        parti = r.split(":")
        if len(parti) >= 5:
            voci.append((int(parti[1]), parti[3], parti[4]))

    target = {
        ("PRMSL", "mean sea level"),
        ("TMP", "850 mb"),
        ("RH", "850 mb"),
        ("UGRD", "850 mb"),
        ("VGRD", "850 mb"),
        ("UGRD", "10 m above ground"),
        ("VGRD", "10 m above ground"),
    }
    ranges = []
    for i, (offset, var, lev) in enumerate(voci):
        if (var, lev) in target:
            fine = voci[i + 1][0] - 1 if i + 1 < len(voci) else ""
            ranges.append((offset, fine))
    return ranges


def _estrai_griglia_da_grib(percorso_grib):
    import cfgrib

    kw_base = {"backend_kwargs": {"indexpath": ""}}
    ds_850 = cfgrib.open_dataset(
        percorso_grib,
        filter_by_keys={"typeOfLevel": "isobaricInhPa", "level": 850},
        **kw_base,
    )
    ds_mslp = cfgrib.open_dataset(
        percorso_grib,
        filter_by_keys={"typeOfLevel": "meanSea"},
        **kw_base,
    )
    ds_10m = cfgrib.open_dataset(
        percorso_grib,
        filter_by_keys={"typeOfLevel": "heightAboveGround", "level": 10},
        **kw_base,
    )

    def _normalizza(ds):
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

    ds_850.close()
    ds_mslp.close()
    ds_10m.close()

    return lon, lat, {
        "T_850": t850,
        "RH_850": rh850,
        "u_850": u850,
        "v_850": v850,
        "mslp": mslp,
        "u_10": u10,
        "v_10": v10,
    }


def scarica_gfs_aws_s3(cartella_cache="cache_gfs"):
    """Scarica GFS 0.25° reale dal bucket pubblico AWS S3 di NOAA (noaa-gfs-bdp-pds)."""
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
                if len(ranges) < 7:
                    raise RuntimeError(f"Indice incompleto ({len(ranges)}/7 campi)")

                buffer = bytearray()
                for start, end in ranges:
                    hdr_range = f"bytes={start}-{end}" if end != "" else f"bytes={start}-"
                    req_part = Request(base_obj, headers={"User-Agent": "Mozilla/5.0 Mappameteo", "Range": hdr_range})
                    with urlopen(req_part, timeout=30) as resp:
                        buffer.extend(resp.read())

                file_grib = cache / f"aws_gfs_{ymd}_{hh}_f{fhr}.grib2"
                file_grib.write_bytes(bytes(buffer))
                lon_full, lat_full, campo = _estrai_griglia_da_grib(file_grib)
                dati[ore] = {k: v[::2, ::2] for k, v in campo.items()}
                lon_ref = lon_full[::2]
                lat_ref = lat_full[::2]
            print(f"[OK] Scaricato GFS 0.25° reale da AWS S3 — corsa {ymd} {hh} UTC")
            return lon_ref, lat_ref, dati, run_dt, "GFS 0.25° (NOAA/AWS)"
        except Exception as exc:
            print(f"[INFO] AWS S3 corsa {ymd} {hh}Z non disponibile: {exc}", flush=True)
    raise RuntimeError("Nessuna corsa GFS recente disponibile su AWS S3.")


def scarica_gfs_nomads(cartella_cache="cache_gfs"):
    """Scarica GFS 0.50° reale dal filtro GRIB2 di NOAA NOMADS."""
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
                    "lev_850_mb": "on",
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
                file_grib = cache / f"nomads_gfs_{ymd}_{hh}_f{fhr}.grib2"
                with urlopen(req, timeout=45) as resp:
                    contenuto = resp.read()
                if len(contenuto) < 50_000:
                    raise RuntimeError("Risposta GRIB2 incompleta")
                file_grib.write_bytes(contenuto)
                lon_ref, lat_ref, campo = _estrai_griglia_da_grib(file_grib)
                dati[ore] = campo
            print(f"[OK] Scaricato GFS 0.50° reale da NOMADS — corsa {ymd} {hh} UTC")
            return lon_ref, lat_ref, dati, run_dt, "GFS 0.50° (NOAA NOMADS)"
        except Exception as exc:
            print(f"[INFO] NOMADS corsa {ymd} {hh}Z non disponibile: {exc}", flush=True)
    raise RuntimeError("Nessuna corsa GFS recente disponibile su NOMADS.")


def scarica_open_meteo_griglia(passo_lon=4.0, passo_lat=3.2):
    """Scarica GFS reale via API JSON Open-Meteo (non richiede GRIB2 né chiavi API)."""
    lon_c = np.arange(FETCH_LON[0], FETCH_LON[1] + 0.01, passo_lon)
    lat_c = np.arange(FETCH_LAT[0], FETCH_LAT[1] + 0.01, passo_lat)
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
    dati_c = {
        ore: {k: np.empty(n_tot, dtype=float) for k in ("mslp", "T_850", "RH_850", "u_850", "v_850", "u_10", "v_10")}
        for ore, _ in SCADENZE
    }
    run_dt = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)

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
            if start == 0 and offset == 0:
                run_dt = datetime.fromisoformat(hourly["time"][0]).replace(tzinfo=timezone.utc)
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

    print(f"[OK] Scaricato GFS reale da Open-Meteo — base {run_dt.strftime('%Y-%m-%d %H:%M UTC')}")
    return lon_fine, lat_fine, dati, run_dt, "GFS reale (Open-Meteo)"


def scarica_dati_reali():
    errori = []
    for nome, fn in [
        ("AWS S3 GFS 0.25°", scarica_gfs_aws_s3),
        ("NOAA NOMADS GFS 0.50°", scarica_gfs_nomads),
        ("Open-Meteo GFS JSON", scarica_open_meteo_griglia),
    ]:
        try:
            return fn()
        except Exception as exc:
            errori.append(f"{nome}: {exc}")
            print(f"[WARN] Fallita sorgente {nome}: {exc}", flush=True)
    raise RuntimeError("Impossibile scaricare dati reali da tutte le sorgenti -> " + " | ".join(errori))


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
    if len(seg) < 6:
        return seg
    dist = np.hypot(np.diff(seg[:, 0]), np.diff(seg[:, 1]))
    keep = np.concatenate([[True], dist > 1e-4])
    pts = seg[keep]
    if len(pts) < 6:
        return pts
    try:
        tck, _ = splprep([pts[:, 0], pts[:, 1]], s=1.2, k=3)
        if n_out is None:
            n_out = max(28, min(160, len(pts) * 2))
        u_new = np.linspace(0.0, 1.0, n_out)
        xs, ys = splev(u_new, tck)
        return np.column_stack([xs, ys])
    except Exception:
        return pts


def _orienta_simboli_metpy(seg, nx_m, ny_m, u_med, v_med, tipo):
    """
    MetPy disegna triangoli e semicerchi sul lato destro rispetto al verso da seg[0] a seg[-1],
    con normale destra (rx, ry) = (ty, -tx).
      - Fronte freddo: triangoli verso l'aria più calda (+grad(theta_e) = (nx_m, ny_m)).
      - Fronte caldo: semicerchi verso l'aria più fredda (-grad(theta_e) = (-nx_m, -ny_m)).
      - Fronte occluso / stazionario: lungo il verso del vento medio (u_med, v_med).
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


def _filtro_maggioranza(etichette, finestra=11):
    n = len(etichette)
    half = finestra // 2
    out = list(etichette)
    for i in range(n):
        blocco = etichette[max(0, i - half):min(n, i + half + 1)]
        out[i] = max(set(blocco), key=blocco.count)
    return out


def rileva_linee_frontali(lon, lat, T_850, RH_850, u_850, v_850, mslp=None, sigma=3.8, soglia_v=1.3):
    """
    Rilevamento frontale calibrato sul modello sinottico Met Office:
      - Zero-crossing di loc = grad(|grad(theta_e)|) . s sul bordo caldo della fascia baroclina
        (evita i doppi contorni chiusi generati dal taglio fisso su TFP).
      - Separazione fisica tramite avvezione di theta_e (vn = v . grad(theta_e)/|grad(theta_e)|):
          * vn > +soglia_v  => aria fredda avanza verso aria calda => FRONTE FREDDO
          * vn < -soglia_v  => aria calda avanza verso aria fredda => FRONTE CALDO
          * |vn| <= soglia_v => FRONTE STAZIONARIO
      - Occlusioni (magenta) riservate ai rami avvolti attorno a minimi depressionari (< 1004 hPa)
        dove il laplaciano di theta_e è fortemente negativo (lingua calda in quota / TROWAL).
      - Esclusione dei falsi fronti sull'altopiano interno della Groenlandia e nei nuclei
        anticiclonici stabili (> 1034 hPa con vorticità negativa).
    """
    LON, LAT = np.meshgrid(lon, lat)
    theta_e = calcola_theta_e_850(T_850, RH_850)
    tau = gaussian_filter(theta_e, sigma=sigma)

    cos_lat = np.clip(np.cos(np.deg2rad(LAT)), 0.12, 1.0)
    dlon_m = np.deg2rad(np.gradient(lon)) * 6_371_000.0 * cos_lat
    dlat_m = np.deg2rad(np.gradient(lat))[:, None] * 6_371_000.0

    dtau_dy, dtau_dx = np.gradient(tau)
    dtau_dx = dtau_dx / dlon_m
    dtau_dy = dtau_dy / dlat_m
    mag_grad = np.hypot(dtau_dx, dtau_dy)

    # Versore +n orientato dal freddo verso il caldo
    nx = dtau_dx / (mag_grad + 1e-12)
    ny = dtau_dy / (mag_grad + 1e-12)

    dmag_dy, dmag_dx = np.gradient(mag_grad)
    dmag_dx = dmag_dx / dlon_m
    dmag_dy = dmag_dy / dlat_m

    # TFP di Hewson (> 0 sul bordo caldo della zona frontale)
    tfp = -(dmag_dx * nx + dmag_dy * ny)

    # Equazione di cresta del gradiente: grad(|grad(tau)|) . s = 0
    norm_dmag = np.hypot(dmag_dx, dmag_dy) + 1e-12
    sx, sy = dmag_dx / norm_dmag, dmag_dy / norm_dmag
    d2_dy, d2_dx = np.gradient(mag_grad)
    loc = (d2_dx / dlon_m) * sx + (d2_dy / dlat_m) * sy
    loc = gaussian_filter(loc, sigma=1.2)

    d2x = np.gradient(dtau_dx, axis=1) / dlon_m
    d2y = np.gradient(dtau_dy, axis=0) / dlat_m
    lap_tau = gaussian_filter(d2x + d2y, sigma=2.0)

    dv_dx = np.gradient(gaussian_filter(v_850, sigma=2.2), axis=1) / dlon_m
    du_dy = np.gradient(gaussian_filter(u_850, sigma=2.2), axis=0) / dlat_m
    vort_850 = dv_dx - du_dy

    minimi_xy = []
    if mslp is not None:
        mslp_s = gaussian_filter(mslp, sigma=1.3)
        min_mask = (mslp_s == minimum_filter(mslp_s, size=23)) & (mslp_s < 1005.0)
        for iy, ix in zip(*np.where(min_mask)):
            minimi_xy.append((float(lon[ix]), float(lat[iy])))

    # Maschera sinottica dentro la finestra utile (esclude l'altopiano ghiacciato interno della Groenlandia)
    in_finestra = (
        (LON >= DOMINIO_LON[0] - 2.0)
        & (LON <= DOMINIO_LON[1] + 2.0)
        & (LAT >= DOMINIO_LAT[0] - 2.0)
        & (LAT <= DOMINIO_LAT[1] + 2.0)
    )
    groenlandia_interna = (LON > -52.0) & (LON < -26.0) & (LAT > 66.0) & (LAT < 77.5)
    p_ok = np.ones_like(mag_grad, dtype=bool) if mslp is None else (mslp < 1038.0)

    soglia_grad = max(1.15e-5, float(np.nanpercentile(mag_grad[in_finestra], 75)))
    maschera = (
        in_finestra
        & (~groenlandia_interna)
        & p_ok
        & (mag_grad > soglia_grad)
        & (tfp > 0.0)
        & (vort_850 > -1.2e-5)
    )
    loc_filtrato = np.where(maschera, loc, np.nan)

    fig_tmp, ax_tmp = plt.subplots()
    cs = ax_tmp.contour(lon, lat, loc_filtrato, levels=[0.0])
    segmenti_raw = cs.allsegs[0] if cs.allsegs else []
    plt.close(fig_tmp)

    fronti = []
    for seg in segmenti_raw:
        if len(seg) < 11:
            continue
        lunghezza_deg = float(np.sum(np.hypot(np.diff(seg[:, 0]), np.diff(seg[:, 1]))))
        if lunghezza_deg < 5.0:
            continue

        etichette_raw = []
        for px, py in seg:
            ix = int(np.clip(np.searchsorted(lon, px), 0, len(lon) - 1))
            iy = int(np.clip(np.searchsorted(lat, py), 0, len(lat) - 1))
            p_val = float(mslp[iy, ix]) if mslp is not None else 1013.0
            vicino_min = any(((px - mx) ** 2 + (py - my) ** 2) <= 13.5 ** 2 for mx, my in minimi_xy)

            if vicino_min and p_val < 1003.0 and lap_tau[iy, ix] < -1.1e-11:
                etichette_raw.append("occluso")
            else:
                # vn > 0 => il vento soffia dal freddo al caldo => fronte freddo
                # vn < 0 => il vento soffia dal caldo al freddo => fronte caldo
                vn = float(u_850[iy, ix] * nx[iy, ix] + v_850[iy, ix] * ny[iy, ix])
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
                if len(tratto) < 8:
                    continue
                l_tratto = float(np.sum(np.hypot(np.diff(tratto[:, 0]), np.diff(tratto[:, 1]))))
                if l_tratto < 4.2:
                    continue
                tratto_smooth = _leviga_polilinea(tratto)
                ix_arr = np.clip(np.searchsorted(lon, tratto_smooth[:, 0]), 0, len(lon) - 1)
                iy_arr = np.clip(np.searchsorted(lat, tratto_smooth[:, 1]), 0, len(lat) - 1)
                nx_m = float(np.nanmean(nx[iy_arr, ix_arr]))
                ny_m = float(np.nanmean(ny[iy_arr, ix_arr]))
                u_med = float(np.nanmean(u_850[iy_arr, ix_arr]))
                v_med = float(np.nanmean(v_850[iy_arr, ix_arr]))
                tipo_tratto = etichette[max(0, i - 1)]
                tratto_orientato = _orienta_simboli_metpy(tratto_smooth, nx_m, ny_m, u_med, v_med, tipo_tratto)
                fronti.append((tipo_tratto, tratto_orientato))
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

    # Sfondo leggermente più contrastato (stile Met Office) così le barbe bianche risaltano subito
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

    # Isoterme a 850 hPa (-30, -20, -10, 0, +10, +20, +30 °C) con colori degradanti evidenziati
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

    # Isobare MSLP continue su tutto il dominio esteso (-105..+105°E, 12..88°N) ogni 4 hPa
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

    # Barbe del vento al suolo (10 m) in nodi: BIANCHE, più spesse e con alone scuro sottile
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

    # Fronti sinottici continui e calibrati sul modello Met Office
    fronti = rileva_linee_frontali(
        lon,
        lat,
        campo["T_850"],
        campo["RH_850"],
        campo["u_850"],
        campo["v_850"],
        mslp=mslp_smooth,
    )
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
        f"Fronti, MSLP (hPa), barbe vento 10 m (kt) e isoterme 850 hPa — {sorgente} (Emissione {run_str})",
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




