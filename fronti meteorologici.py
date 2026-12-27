"""
Rilevamento e tracciamento automatico dei fronti meteorologici (metodo TFP di Hewson)
su Europa, intero Nord Atlantico, Groenlandia e Mare del Labrador con dati reali GFS
scaricati automaticamente da NOAA NOMADS (senza chiavi API).

Produce tre mappe sinottiche:
  1. Analisi (T + 00 h)
  2. Previsione a 24 ore (T + 24 h)
  3. Previsione a 48 ore (T + 48 h)

Include:
  - Fronti caldi (rosso con semicerchi), freddi (blu con triangoli) e stazionari (viola)
  - Pressione al livello del mare (MSLP, isobare ogni 4 hPa) ed etichette B / A
  - Barbe del vento al suolo (10 m) in nodi (mezza bavetta = 5 kt, intera = 10 kt, triangolo = 50 kt)
  - Isoterme a 850 hPa (ogni 4 °C, con isoterma 0 °C evidenziata)
  - Legenda grafica e data/ora della corsa GFS in titolo
"""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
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
    from metpy.plots import ColdFront, WarmFront, StationaryFront
    HAS_METPY = True
except ImportError:
    HAS_METPY = False


DOMINIO_LON = (-72.0, 42.0)
DOMINIO_LAT = (32.0, 78.0)
SCADENZE = [
    (0, "Analisi (T + 00 h)"),
    (24, "Previsione a 24 ore (T + 24 h)"),
    (48, "Previsione a 48 ore (T + 48 h)"),
]
MS_TO_KNOTS = 1.9438444924


def _estrai_griglia_da_grib(percorso_grib):
    """Legge da un singolo file GRIB2 GFS (0.5°) i campi necessari sul dominio."""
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
    """
    Scarica da NOAA NOMADS (gfs.0p50) la corsa sinottica più recente già disponibile
    per T+00h, T+24h e T+48h sul riquadro Nord Atlantico - Groenlandia - Labrador - Europa.
    """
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
                    "file": f"gfs.t{hh}z.pgrb2full.0p50.f{fhr}",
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
                file_grib = cache / f"gfs_{ymd}_{hh}_f{fhr}.grib2"
                with urlopen(url, timeout=45) as resp:
                    contenuto = resp.read()
                if len(contenuto) < 50_000:
                    raise RuntimeError("Risposta GRIB2 incompleta")
                file_grib.write_bytes(contenuto)
                lon_ref, lat_ref, campo = _estrai_griglia_da_grib(file_grib)
                dati[ore] = campo
            etichetta_run = f"GFS 0.5° run {run_dt.strftime('%d/%m/%Y %H UTC')}"
            return lon_ref, lat_ref, dati, etichetta_run
        except Exception as exc:
            print(f"Corsa GFS {ymd} {hh}Z non pronta o errore: {exc}")
    raise RuntimeError("Nessuna corsa GFS recente disponibile su NOMADS.")


def genera_campi_sintetici(dlon=0.5, dlat=0.5):
    """Fallback sintetico usato solo se NOMADS è temporaneamente irraggiungibile."""
    lon = np.arange(DOMINIO_LON[0], DOMINIO_LON[1] + dlon / 2, dlon)
    lat = np.arange(DOMINIO_LAT[0], DOMINIO_LAT[1] + dlat / 2, dlat)
    LON, LAT = np.meshgrid(lon, lat)

    dati = {}
    for ore, _ in SCADENZE:
        shift_lon = 0.42 * ore
        lon_l1, lat_l1 = -24.0 + shift_lon, 60.0 + 0.06 * ore
        lon_l2, lat_l2 = -53.0 + 0.30 * ore, 57.5 + 0.05 * ore
        lon_h1, lat_h1 = -12.0 + 0.18 * ore, 38.0 + 0.03 * ore
        lon_hg, lat_hg = -40.0, 72.5

        d1 = ((LON - lon_l1) / 15.0) ** 2 + ((LAT - lat_l1) / 8.5) ** 2
        d2 = ((LON - lon_l2) / 13.0) ** 2 + ((LAT - lat_l2) / 7.5) ** 2
        dh1 = ((LON - lon_h1) / 22.0) ** 2 + ((LAT - lat_h1) / 10.5) ** 2
        dhg = ((LON - lon_hg) / 14.0) ** 2 + ((LAT - lat_hg) / 6.0) ** 2

        mslp = 1014.0 - (34.0 + 0.08 * ore) * np.exp(-d1) - 24.0 * np.exp(-d2) + 16.0 * np.exp(-dh1) + 14.0 * np.exp(-dhg)
        onda_1 = 6.5 * np.exp(-((LON - (lon_l1 + 6.0)) / 14.0) ** 2) * np.exp(-((LAT - 52.0) / 13.0) ** 2)
        salto_freddo_1 = -6.5 * np.tanh((LON - (lon_l1 - 4.0) + 0.45 * (LAT - 54.0)) / 4.2) * np.exp(-((LAT - 49.0) / 15.0) ** 2)
        salto_freddo_2 = -5.5 * np.tanh((LON - (lon_l2 - 2.0) + 0.40 * (LAT - 53.0)) / 4.0) * np.exp(-((LAT - 53.0) / 11.0) ** 2)
        T_850 = 10.0 - 0.56 * (LAT - 35.0) + onda_1 + salto_freddo_1 + salto_freddo_2

        RH_850 = np.clip(
            58.0
            + 34.0 * np.exp(-((LON - (lon_l1 - 3.5) + 0.45 * (LAT - 54.0)) / 5.5) ** 2)
            + 30.0 * np.exp(-((LON - (lon_l1 + 8.0) - 0.35 * (LAT - 56.0)) / 6.0) ** 2)
            + 26.0 * np.exp(-((LON - (lon_l2 - 1.5) + 0.40 * (LAT - 53.0)) / 5.5) ** 2),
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


def rileva_linee_frontali(lon, lat, T_850, RH_850, u_850, v_850, sigma=2.5, soglia_grad=None, soglia_v=1.2):
    """
    Rileva i fronti con il Thermal Front Parameter (TFP) di Hewson (1998)
    usando una soglia adattiva (82° percentile di |grad(tau)|) per evitare
    mappe vuote o troppo affollate sia su dati GFS sia su campi sintetici.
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
    tfp_smooth = gaussian_filter(tfp, sigma=1.2)

    if soglia_grad is None:
        soglia_eff = max(1.2e-5, float(np.nanpercentile(mag_grad, 82)))
    else:
        soglia_eff = float(soglia_grad)

    soglia_tfp = float(np.nanpercentile(np.abs(tfp_smooth[mag_grad > soglia_eff]), 35)) if np.any(mag_grad > soglia_eff) else 1e-11
    campo_frontale = np.where((mag_grad > soglia_eff) & (tfp_smooth > soglia_tfp), tfp_smooth, np.nan)

    # Avvezione termica proiettata lungo +grad(tau): positiva = caldo, negativa = freddo
    vf = -(u_850 * nx + v_850 * ny)

    fig_tmp, ax_tmp = plt.subplots()
    livello = float(np.nanpercentile(campo_frontale, 55)) if np.any(np.isfinite(campo_frontale)) else 0.0
    cs = ax_tmp.contour(lon, lat, campo_frontale, levels=[livello])
    segmenti_raw = cs.allsegs[0] if cs.allsegs else []
    plt.close(fig_tmp)

    fronti = []
    for seg in segmenti_raw:
        if len(seg) < 8:
            continue
        ix = np.clip(np.searchsorted(lon, seg[:, 0]), 0, len(lon) - 1)
        iy = np.clip(np.searchsorted(lat, seg[:, 1]), 0, len(lat) - 1)
        v_media = float(np.nanmean(vf[iy, ix]))
        if np.isnan(v_media):
            continue
        if v_media > soglia_v:
            fronti.append(("freddo", seg))
        elif v_media < -soglia_v:
            fronti.append(("caldo", seg))
        else:
            fronti.append(("stazionario", seg))
    return fronti


def _disegna_centri_barici(ax, lon, lat, mslp_smooth, kw_proj):
    """Individua e disegna i principali minimi (B) e massimi (A) di pressione."""
    finestra = 19
    min_mask = (mslp_smooth == minimum_filter(mslp_smooth, size=finestra)) & (mslp_smooth < 1006.0)
    max_mask = (mslp_smooth == maximum_filter(mslp_smooth, size=finestra)) & (mslp_smooth > 1022.0)

    for iy, ix in zip(*np.where(min_mask)):
        if 3 <= iy < len(lat) - 3 and 3 <= ix < len(lon) - 3:
            val = int(round(mslp_smooth[iy, ix]))
            ax.text(lon[ix], lat[iy], f"B\n{val}", color="#b91c1c", fontsize=9.5, fontweight="bold", ha="center", va="center", zorder=7, bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "alpha": 0.72, "edgecolor": "none"}, **kw_proj)

    for iy, ix in zip(*np.where(max_mask)):
        if 3 <= iy < len(lat) - 3 and 3 <= ix < len(lon) - 3:
            val = int(round(mslp_smooth[iy, ix]))
            ax.text(lon[ix], lat[iy], f"A\n{val}", color="#1d4ed8", fontsize=9.5, fontweight="bold", ha="center", va="center", zorder=7, bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "alpha": 0.72, "edgecolor": "none"}, **kw_proj)


def _elementi_legenda():
    return [
        Line2D([0], [0], color="#0044cc", lw=2.2, label="Fronte freddo"),
        Line2D([0], [0], color="#cc1111", lw=2.2, label="Fronte caldo"),
        Line2D([0], [0], color="#6a3d9a", lw=2.0, label="Fronte stazionario"),
        Line2D([0], [0], color="#2b2b2b", lw=1.0, label="Isobare MSLP (4 hPa)"),
        Line2D([0], [0], color="#111111", lw=1.4, ls="--", label="Isoterma 0 °C (850 hPa)"),
        Line2D([0], [0], color="#b2182b", lw=0.9, ls="--", label="Isoterme > 0 °C / < 0 °C (blu)"),
        Line2D([0], [0], color="#2c3e50", lw=1.0, label="Barbe vento 10 m (5 / 10 / 50 kt)"),
    ]


def disegna_pannello(ax, lon, lat, campo, titolo, mostra_legenda=True):
    trasformazione = ccrs.PlateCarree() if HAS_CARTOPY else None
    kw_proj = {"transform": trasformazione} if HAS_CARTOPY else {}

    if HAS_CARTOPY:
        ax.set_extent([DOMINIO_LON[0], DOMINIO_LON[1], DOMINIO_LAT[0], DOMINIO_LAT[1]], crs=trasformazione)
        ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#f2efe9", edgecolor="none", zorder=0)
        ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#e4eef7", edgecolor="none", zorder=0)
        ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.65, edgecolor="#4a4a4a", zorder=2)
        ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.35, edgecolor="#7a7a7a", zorder=2)
        gl = ax.gridlines(draw_labels=True, linewidth=0.35, color="#999999", alpha=0.5, linestyle=":")
        gl.top_labels = False
        gl.right_labels = False
    else:
        ax.set_xlim(DOMINIO_LON)
        ax.set_ylim(DOMINIO_LAT)
        ax.grid(True, linewidth=0.35, color="#999999", alpha=0.5, linestyle=":")
        ax.set_xlabel("Longitudine (°)")
        ax.set_ylabel("Latitudine (°)")

    livelli_t = np.arange(-32, 28, 4)
    colori_t = ["#b2182b" if lv > 0 else ("#111111" if lv == 0 else "#2166ac") for lv in livelli_t]
    spessori_t = [1.4 if lv == 0 else 0.75 for lv in livelli_t]
    cs_t = ax.contour(lon, lat, campo["T_850"], levels=livelli_t, colors=colori_t, linewidths=spessori_t, linestyles="--", alpha=0.85, zorder=3, **kw_proj)
    ax.clabel(cs_t, fmt="%d°C", fontsize=6.5, inline=True)

    mslp_smooth = gaussian_filter(campo["mslp"], sigma=1.1)
    livelli_p = np.arange(940, 1052, 4)
    cs_p = ax.contour(lon, lat, mslp_smooth, levels=livelli_p, colors="#2b2b2b", linewidths=0.95, zorder=4, **kw_proj)
    ax.clabel(cs_p, fmt="%d", fontsize=7, inline=True)
    _disegna_centri_barici(ax, lon, lat, mslp_smooth, kw_proj)

    passo_lon = max(1, len(lon) // 20)
    passo_lat = max(1, len(lat) // 14)
    LON, LAT = np.meshgrid(lon, lat)
    u_kt = campo["u_10"][::passo_lat, ::passo_lon] * MS_TO_KNOTS
    v_kt = campo["v_10"][::passo_lat, ::passo_lon] * MS_TO_KNOTS
    ax.barbs(LON[::passo_lat, ::passo_lon], LAT[::passo_lat, ::passo_lon], u_kt, v_kt, length=5.0, linewidth=0.6, barbcolor="#2c3e50", flagcolor="#2c3e50", sizes={"emptybarb": 0.12, "spacing": 0.16, "height": 0.42}, zorder=5, **kw_proj)

    fronti = rileva_linee_frontali(lon, lat, campo["T_850"], campo["RH_850"], campo["u_850"], campo["v_850"])
    for tipo, seg in fronti:
        if tipo == "freddo":
            effetti = [ColdFront(size=6, spacing=1.6)] if HAS_METPY else None
            ax.plot(seg[:, 0], seg[:, 1], color="#0044cc", linewidth=2.1, path_effects=effetti, zorder=6, **kw_proj)
        elif tipo == "caldo":
            effetti = [WarmFront(size=6, spacing=1.6)] if HAS_METPY else None
            ax.plot(seg[:, 0], seg[:, 1], color="#cc1111", linewidth=2.1, path_effects=effetti, zorder=6, **kw_proj)
        else:
            effetti = [StationaryFront(size=6, spacing=1.6)] if HAS_METPY else None
            ax.plot(seg[:, 0], seg[:, 1], color="#6a3d9a", linewidth=1.9, path_effects=effetti, zorder=6, **kw_proj)

    if mostra_legenda:
        ax.legend(handles=_elementi_legenda(), loc="lower left", fontsize=7.2, framealpha=0.88, ncol=2)

    ax.set_title(titolo, fontsize=10.5, fontweight="bold", pad=12)


def genera_tre_mappe(cartella_output="mappe_fronti"):
    out = Path(cartella_output)
    out.mkdir(parents=True, exist_ok=True)

    try:
        lon, lat, dati, etichetta_run = scarica_gfs_reale()
    except Exception as exc:
        print(f"Uso fallback sintetico: {exc}")
        lon, lat, dati, etichetta_run = genera_campi_sintetici()

    proiezione = ccrs.LambertConformal(central_longitude=-15.0, central_latitude=55.0, standard_parallels=(40.0, 68.0)) if HAS_CARTOPY else None

    for ore, etichetta in SCADENZE:
        fig, ax = plt.subplots(figsize=(11.5, 7.2), dpi=160, subplot_kw={"projection": proiezione} if HAS_CARTOPY else {})
        disegna_pannello(ax, lon, lat, dati[ore], f"{etichetta_run} — {etichetta}", mostra_legenda=True)
        fig.tight_layout()
        fig.savefig(out / f"fronti_t{ore:02d}h.png", dpi=160)
        plt.close(fig)

    fig, assi = plt.subplots(1, 3, figsize=(21.5, 6.6), dpi=150, subplot_kw={"projection": proiezione} if HAS_CARTOPY else {})
    for ax, (ore, etichetta) in zip(assi, SCADENZE):
        disegna_pannello(ax, lon, lat, dati[ore], etichetta, mostra_legenda=False)
    fig.legend(handles=_elementi_legenda(), loc="lower center", ncol=7, fontsize=8.0, framealpha=0.9)
    fig.suptitle(f"Fronti meteorologici, MSLP (hPa), barbe vento 10 m (kt) e isoterme a 850 hPa — {etichetta_run}", fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0.05, 1, 0.94])
    fig.savefig(out / "fronti_analisi_24h_48h.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    genera_tre_mappe()
