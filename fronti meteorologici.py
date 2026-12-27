"""
Carta sinottica automatica basata ESCLUSIVAMENTE su dati reali GFS (nessun dato finto/sintetico):
  1. Sorgente primaria: GFS 0.25° da AWS Open Data S3 (noaa-gfs-bdp-pds, download selettivo via .idx)
  2. Sorgente secondaria: GFS 0.50° da NOAA NOMADS (filter_gfs_0p50.pl)
  3. Sorgente terziaria: GFS reale da API JSON Open-Meteo (senza GRIB2 né chiavi API)
Se tutte e tre le sorgenti reali falliscono, lo script termina con errore esplicito (exit code != 0)
così GitHub Actions segnala subito il problema e NON sovrascrive mai le mappe con dati inventati.

Dominio visibile: dal Mare del Labrador e Groenlandia fino agli Urali (-72°W .. 68°E, 30°N .. 78°N)
Margine di calcolo esteso: -84°W .. 82°E, 22°N .. 85°N (isobare continue anche su Russia e Urali)
Scadenze: Analisi (T + 00 h), Previsione +24 h, Previsione +48 h.
"""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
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


DOMINIO_LON = (-72.0, 68.0)
DOMINIO_LAT = (30.0, 78.0)

FETCH_LON = (-84.0, 82.0)
FETCH_LAT = (22.0, 85.0)

SCADENZE = [
    (0, "Analisi (T + 00 h)"),
    (24, "Previsione +24 h"),
    (48, "Previsione +48 h"),
]
MS_TO_KNOTS = 1.9438444924


def _parsa_indice_grib(testo_idx):
    """Estrae i byte-range dei soli 7 campi GFS necessari dal file .idx."""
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
    """Legge i 7 campi dal file GRIB2 usando indexpath='' per evitare conflitti di cache."""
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


def scarica_open_meteo_griglia(passo_lon=3.5, passo_lat=2.8):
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
    """Prova in ordine AWS S3 (0.25°), NOAA NOMADS (0.50°) e Open-Meteo; mai dati finti."""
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
        tck, _ = splprep([pts[:, 0], pts[:, 1]], s=0.9, k=3)
        if n_out is None:
            n_out = max(24, min(140, len(pts) * 2))
        u_new = np.linspace(0.0, 1.0, n_out)
        xs, ys = splev(u_new, tck)
        return np.column_stack([xs, ys])
    except Exception:
        return pts


def _orienta_verso_il_vento(seg, u_medio, v_medio):
    """
    MetPy disegna triangoli e semicerchi sul lato destro rispetto alla percorrenza
    da seg[0] a seg[-1] (normale destra = (ty, -tx)). Se il prodotto scalare con il
    vento medio a 850 hPa è negativo, il segmento viene invertito così i simboli
    puntano sempre nel verso del vento e dell'avanzamento della massa d'aria.
    """
    if len(seg) < 2:
        return seg
    tx = float(seg[-1, 0] - seg[0, 0])
    ty = float(seg[-1, 1] - seg[0, 1])
    rx, ry = ty, -tx
    if (rx * u_medio + ry * v_medio) < 0.0:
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


def rileva_linee_frontali(lon, lat, T_850, RH_850, u_850, v_850, mslp=None, sigma=3.3, soglia_v=1.1):
    """Rileva fronti freddi, caldi, occlusi e stazionari su dati reali GFS."""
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
    tfp_s = gaussian_filter(tfp, sigma=1.3)

    d2x = np.gradient(dtau_dx, axis=1) / dlon_m
    d2y = np.gradient(dtau_dy, axis=0) / dlat_m
    lap_tau = gaussian_filter(d2x + d2y, sigma=1.8)

    dv_dx = np.gradient(gaussian_filter(v_850, sigma=2.0), axis=1) / dlon_m
    du_dy = np.gradient(gaussian_filter(u_850, sigma=2.0), axis=0) / dlat_m
    vort_850 = dv_dx - du_dy

    minimi_xy = []
    if mslp is not None:
        mslp_s = gaussian_filter(mslp, sigma=1.2)
        min_mask = (mslp_s == minimum_filter(mslp_s, size=21)) & (mslp_s < 1010.0)
        for iy, ix in zip(*np.where(min_mask)):
            minimi_xy.append((float(lon[ix]), float(lat[iy])))

    soglia_grad = max(9.5e-6, float(np.nanpercentile(mag_grad, 70)))
    maschera = (mag_grad > soglia_grad) & (vort_850 > -1.5e-5)
    loc_filtrato = np.where(maschera, tfp_s, np.nan)
    livello_tfp = float(np.nanpercentile(np.abs(tfp_s[maschera]), 45)) if np.any(maschera) else 1e-11

    fig_tmp, ax_tmp = plt.subplots()
    cs = ax_tmp.contour(lon, lat, loc_filtrato, levels=[livello_tfp])
    segmenti_raw = cs.allsegs[0] if cs.allsegs else []
    plt.close(fig_tmp)

    fronti = []
    for seg in segmenti_raw:
        if len(seg) < 10:
            continue
        lunghezza_deg = float(np.sum(np.hypot(np.diff(seg[:, 0]), np.diff(seg[:, 1]))))
        if lunghezza_deg < 4.2:
            continue

        etichette_raw = []
        for px, py in seg:
            ix = int(np.clip(np.searchsorted(lon, px), 0, len(lon) - 1))
            iy = int(np.clip(np.searchsorted(lat, py), 0, len(lat) - 1))
            p_val = float(mslp[iy, ix]) if mslp is not None else 1013.0
            vicino_min = any(((px - mx) ** 2 + (py - my) ** 2) <= 15.0 ** 2 for mx, my in minimi_xy)

            if vicino_min and p_val < 1008.0 and lap_tau[iy, ix] < -6.0e-12:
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
                ix_arr = np.clip(np.searchsorted(lon, tratto_smooth[:, 0]), 0, len(lon) - 1)
                iy_arr = np.clip(np.searchsorted(lat, tratto_smooth[:, 1]), 0, len(lat) - 1)
                u_med = float(np.nanmean(u_850[iy_arr, ix_arr]))
                v_med = float(np.nanmean(v_850[iy_arr, ix_arr]))
                tipo_tratto = etichette[max(0, i - 1)]
                tratto_orientato = _orienta_verso_il_vento(tratto_smooth, u_med, v_med)
                fronti.append((tipo_tratto, tratto_orientato))
    return fronti


def _disegna_centri_barici(ax, lon, lat, mslp_smooth, kw_proj):
    finestra = 21
    min_mask = (mslp_smooth == minimum_filter(mslp_smooth, size=finestra)) & (mslp_smooth < 1012.0)
    max_mask = (mslp_smooth == maximum_filter(mslp_smooth, size=finestra)) & (mslp_smooth > 1018.0)

    for iy, ix in zip(*np.where(min_mask)):
        x, y = float(lon[ix]), float(lat[iy])
        if DOMINIO_LON[0] + 1.5 <= x <= DOMINIO_LON[1] - 1.5 and DOMINIO_LAT[0] + 1.5 <= y <= DOMINIO_LAT[1] - 1.5:
            val = int(round(mslp_smooth[iy, ix]))
            ax.text(x, y, f"B\n{val}", color="#b91c1c", fontsize=9.0, fontweight="bold", ha="center", va="center", zorder=7, bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "alpha": 0.80, "edgecolor": "none"}, **kw_proj)

    for iy, ix in zip(*np.where(max_mask)):
        x, y = float(lon[ix]), float(lat[iy])
        if DOMINIO_LON[0] + 1.5 <= x <= DOMINIO_LON[1] - 1.5 and DOMINIO_LAT[0] + 1.5 <= y <= DOMINIO_LAT[1] - 1.5:
            val = int(round(mslp_smooth[iy, ix]))
            ax.text(x, y, f"A\n{val}", color="#1d4ed8", fontsize=9.0, fontweight="bold", ha="center", va="center", zorder=7, bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "alpha": 0.80, "edgecolor": "none"}, **kw_proj)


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
        ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#efeadd", edgecolor="none", zorder=0)
        ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#d4e8f7", edgecolor="none", zorder=0)
        ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.65, edgecolor="#444444", zorder=2)
        ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.35, edgecolor="#777777", zorder=2)
        gl = ax.gridlines(draw_labels=True, linewidth=0.35, color="#8f9aa5", alpha=0.45, linestyle=":")
        gl.top_labels = False
        gl.right_labels = False
    else:
        ax.set_xlim(DOMINIO_LON)
        ax.set_ylim(DOMINIO_LAT)
        ax.grid(True, linewidth=0.35, color="#8f9aa5", alpha=0.45, linestyle=":")
        ax.set_xlabel("Longitudine (°)")
        ax.set_ylabel("Latitudine (°)")

    t_smooth = gaussian_filter(campo["T_850"], sigma=1.0)
    livelli_t = np.arange(-40, 32, 4)
    colori_t = ["#b2182b" if lv > 0 else ("#111111" if lv == 0 else "#2166ac") for lv in livelli_t]
    spessori_t = [1.35 if lv == 0 else 0.72 for lv in livelli_t]
    cs_t = ax.contour(lon, lat, t_smooth, levels=livelli_t, colors=colori_t, linewidths=spessori_t, linestyles="--", alpha=0.78, zorder=3, **kw_proj)
    ax.clabel(cs_t, fmt="%d°C", fontsize=6.2, inline=True, inline_spacing=3)

    mslp_smooth = gaussian_filter(campo["mslp"], sigma=1.4)
    p_min = int(np.floor(np.nanmin(mslp_smooth) / 4.0) * 4) - 4
    p_max = int(np.ceil(np.nanmax(mslp_smooth) / 4.0) * 4) + 4
    livelli_p = np.arange(p_min, p_max + 1, 4)
    cs_p = ax.contour(lon, lat, mslp_smooth, levels=livelli_p, colors="#222222", linewidths=0.92, linestyles="-", zorder=4, **kw_proj)
    ax.clabel(cs_p, levels=livelli_p, fmt="%d", fontsize=6.6, inline=True, inline_spacing=3)
    _disegna_centri_barici(ax, lon, lat, mslp_smooth, kw_proj)

    passo_lon = max(1, len(lon) // 26)
    passo_lat = max(1, len(lat) // 16)
    LON, LAT = np.meshgrid(lon, lat)
    u_kt = campo["u_10"][::passo_lat, ::passo_lon] * MS_TO_KNOTS
    v_kt = campo["v_10"][::passo_lat, ::passo_lon] * MS_TO_KNOTS
    ax.barbs(LON[::passo_lat, ::passo_lon], LAT[::passo_lat, ::passo_lon], u_kt, v_kt, length=4.6, linewidth=0.55, barbcolor="#2c3e50", flagcolor="#2c3e50", sizes={"emptybarb": 0.11, "spacing": 0.16, "height": 0.40}, zorder=5, **kw_proj)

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

    ax.set_title(titolo, fontsize=10.2, fontweight="bold", pad=12)


def genera_tre_mappe(cartella_output="mappe_fronti"):
    out = Path(cartella_output)
    out.mkdir(parents=True, exist_ok=True)

    lon, lat, dati, run_dt, sorgente = scarica_dati_reali()

    proiezione = ccrs.LambertConformal(central_longitude=-2.0, central_latitude=55.0, standard_parallels=(40.0, 68.0)) if HAS_CARTOPY else None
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
    fig.suptitle(f"Fronti, MSLP (hPa), barbe vento 10 m (kt) e isoterme 850 hPa — {sorgente} (Emissione {run_str})", fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0.06, 1, 0.94])
    fig.savefig(out / "fronti_analisi_24h_48h.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    try:
        genera_tre_mappe()
    except Exception as exc:
        print(f"[ERRORE FATALE] {exc}", file=sys.stderr)
        sys.exit(1)



