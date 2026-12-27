"""
Rilevamento e tracciamento automatico dei fronti meteorologici (metodo TFP di Hewson)
su Europa, intero Nord Atlantico, Groenlandia e Mare del Labrador.

Produce tre mappe sinottiche:
  1. Analisi (T + 00 h)
  2. Previsione a 24 ore (T + 24 h)
  3. Previsione a 48 ore (T + 48 h)

Variabili rappresentate su ciascuna mappa:
  - Fronti caldi (rosso con semicerchi), freddi (blu con triangoli) e stazionari
  - Pressione al livello del mare (MSLP, isobare in hPa ogni 4 hPa)
  - Vettori del vento al suolo (10 m, in m/s)
  - Isoterme a 850 hPa (in °C, ogni 4 °C, con isoterma 0 °C evidenziata)
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter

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


def carica_dataset_netcdf(percorso_nc):
    import xarray as xr

    ds = xr.open_dataset(percorso_nc)
    lon_name = "longitude" if "longitude" in ds.coords else "lon"
    lat_name = "latitude" if "latitude" in ds.coords else "lat"
    time_name = "time" if "time" in ds.coords else "valid_time"

    ds = ds.sortby(lat_name).sortby(lon_name)
    ds = ds.sel(
        {
            lon_name: slice(DOMINIO_LON[0], DOMINIO_LON[1]),
            lat_name: slice(DOMINIO_LAT[0], DOMINIO_LAT[1]),
        }
    )

    lon = ds[lon_name].values
    lat = ds[lat_name].values
    dati = {}

    t0 = ds[time_name].values[0]
    for ore, _ in SCADENZE:
        target = t0 + np.timedelta64(ore, "h")
        step = ds.sel({time_name: target}, method="nearest")

        t850 = step["t850"].values.astype(float)
        if np.nanmean(t850) > 150.0:
            t850 = t850 - 273.15

        mslp = step["mslp"].values.astype(float)
        if np.nanmean(mslp) > 2000.0:
            mslp = mslp / 100.0

        dati[ore] = {
            "T_850": t850,
            "RH_850": step["rh850"].values.astype(float),
            "u_850": step["u850"].values.astype(float),
            "v_850": step["v850"].values.astype(float),
            "mslp": mslp,
            "u_10": step["u10"].values.astype(float),
            "v_10": step["v10"].values.astype(float),
        }
    return lon, lat, dati


def genera_campi_sintetici(dlon=0.5, dlat=0.5):
    lon = np.arange(DOMINIO_LON[0], DOMINIO_LON[1] + dlon / 2, dlon)
    lat = np.arange(DOMINIO_LAT[0], DOMINIO_LAT[1] + dlat / 2, dlat)
    LON, LAT = np.meshgrid(lon, lat)

    dati = {}
    for ore, _ in SCADENZE:
        shift_lon = 0.42 * ore

        lon_l1 = -24.0 + shift_lon
        lat_l1 = 60.0 + 0.06 * ore
        lon_l2 = -53.0 + 0.30 * ore
        lat_l2 = 57.5 + 0.05 * ore
        lon_h1 = -12.0 + 0.18 * ore
        lat_h1 = 38.0 + 0.03 * ore
        lon_hg = -40.0
        lat_hg = 72.5

        d1 = ((LON - lon_l1) / 15.0) ** 2 + ((LAT - lat_l1) / 8.5) ** 2
        d2 = ((LON - lon_l2) / 13.0) ** 2 + ((LAT - lat_l2) / 7.5) ** 2
        dh1 = ((LON - lon_h1) / 22.0) ** 2 + ((LAT - lat_h1) / 10.5) ** 2
        dhg = ((LON - lon_hg) / 14.0) ** 2 + ((LAT - lat_hg) / 6.0) ** 2

        mslp = (
            1014.0
            - (34.0 + 0.08 * ore) * np.exp(-d1)
            - 24.0 * np.exp(-d2)
            + 16.0 * np.exp(-dh1)
            + 14.0 * np.exp(-dhg)
        )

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
        rho_suolo = 1.225
        u_geo = -dp_dy / (rho_suolo * f_coriolis)
        v_geo = dp_dx / (rho_suolo * f_coriolis)

        angolo = np.deg2rad(22.0)
        riduzione = 0.62
        u_10 = riduzione * (u_geo * np.cos(angolo) - v_geo * np.sin(angolo))
        v_10 = riduzione * (u_geo * np.sin(angolo) + v_geo * np.cos(angolo))

        u_850 = 1.15 * u_geo
        v_850 = 1.15 * v_geo

        dati[ore] = {
            "T_850": T_850,
            "RH_850": RH_850,
            "u_850": u_850,
            "v_850": v_850,
            "mslp": mslp,
            "u_10": u_10,
            "v_10": v_10,
        }
    return lon, lat, dati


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


def rileva_linee_frontali(lon, lat, T_850, RH_850, u_850, v_850, sigma=3.0, soglia_grad=1.4e-5, soglia_v=1.5):
    LON, LAT = np.meshgrid(lon, lat)
    theta_e = calcola_theta_e_850(T_850, RH_850)
    tau = gaussian_filter(theta_e, sigma=sigma)

    dlon_m = np.deg2rad(np.gradient(lon)) * 6_371_000.0 * np.cos(np.deg2rad(LAT))
    dlat_m = np.deg2rad(np.gradient(lat))[:, None] * 6_371_000.0

    dtau_dy, dtau_dx = np.gradient(tau)
    dtau_dx = dtau_dx / dlon_m
    dtau_dy = dtau_dy / dlat_m
    mag_grad = np.hypot(dtau_dx, dtau_dy)

    dmag_dy, dmag_dx = np.gradient(mag_grad)
    dmag_dx = dmag_dx / dlon_m
    dmag_dy = dmag_dy / dlat_m
    norm_dmag = np.hypot(dmag_dx, dmag_dy) + 1e-12
    sx, sy = dmag_dx / norm_dmag, dmag_dy / norm_dmag

    d2_dy, d2_dx = np.gradient(mag_grad)
    loc = (d2_dx / dlon_m) * sx + (d2_dy / dlat_m) * sy
    loc_filtrato = np.where(mag_grad > soglia_grad, loc, np.nan)

    vf = -(u_850 * sx + v_850 * sy)

    fig_tmp, ax_tmp = plt.subplots()
    cs = ax_tmp.contour(lon, lat, loc_filtrato, levels=[0.0])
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


def disegna_pannello(ax, lon, lat, campo, titolo):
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

    mslp_smooth = gaussian_filter(campo["mslp"], sigma=1.0)
    livelli_p = np.arange(940, 1052, 4)
    cs_p = ax.contour(lon, lat, mslp_smooth, levels=livelli_p, colors="#2b2b2b", linewidths=0.95, zorder=4, **kw_proj)
    ax.clabel(cs_p, fmt="%d", fontsize=7, inline=True)

    passo_lon = max(1, len(lon) // 26)
    passo_lat = max(1, len(lat) // 18)
    LON, LAT = np.meshgrid(lon, lat)
    ax.quiver(LON[::passo_lat, ::passo_lon], LAT[::passo_lat, ::passo_lon], campo["u_10"][::passo_lat, ::passo_lon], campo["v_10"][::passo_lat, ::passo_lon], color="#3b4d5e", scale=360.0, width=0.0022, headwidth=3.6, alpha=0.72, zorder=5, **kw_proj)

    fronti = rileva_linee_frontali(lon, lat, campo["T_850"], campo["RH_850"], campo["u_850"], campo["v_850"])
    for tipo, seg in fronti:
        if tipo == "freddo":
            effetti = [ColdFront(size=6, spacing=1.6)] if HAS_METPY else None
            ax.plot(seg[:, 0], seg[:, 1], color="#0044cc", linewidth=2.0, path_effects=effetti, zorder=6, **kw_proj)
        elif tipo == "caldo":
            effetti = [WarmFront(size=6, spacing=1.6)] if HAS_METPY else None
            ax.plot(seg[:, 0], seg[:, 1], color="#cc1111", linewidth=2.0, path_effects=effetti, zorder=6, **kw_proj)
        else:
            effetti = [StationaryFront(size=6, spacing=1.6)] if HAS_METPY else None
            ax.plot(seg[:, 0], seg[:, 1], color="#6a3d9a", linewidth=1.8, path_effects=effetti, zorder=6, **kw_proj)

    ax.set_title(titolo, fontsize=11, fontweight="bold", pad=8)


def genera_tre_mappe(percorso_nc=None, cartella_output="mappe_fronti"):
    out = Path(cartella_output)
    out.mkdir(parents=True, exist_ok=True)

    if percorso_nc is not None and Path(percorso_nc).exists():
        lon, lat, dati = carica_dataset_netcdf(percorso_nc)
    else:
        lon, lat, dati = genera_campi_sintetici()

    proiezione = ccrs.LambertConformal(central_longitude=-15.0, central_latitude=55.0, standard_parallels=(40.0, 68.0)) if HAS_CARTOPY else None

    for ore, etichetta in SCADENZE:
        fig, ax = plt.subplots(figsize=(11, 7), dpi=160, subplot_kw={"projection": proiezione} if HAS_CARTOPY else {})
        disegna_pannello(ax, lon, lat, dati[ore], f"Nord Atlantico, Groenlandia, Labrador ed Europa — {etichetta}")
        fig.tight_layout()
        fig.savefig(out / f"fronti_t{ore:02d}h.png", dpi=160)
        plt.close(fig)

    fig, assi = plt.subplots(1, 3, figsize=(21, 6.2), dpi=150, subplot_kw={"projection": proiezione} if HAS_CARTOPY else {})
    for ax, (ore, etichetta) in zip(assi, SCADENZE):
        disegna_pannello(ax, lon, lat, dati[ore], etichetta)
    fig.suptitle("Fronti meteorologici, MSLP (hPa), vento a 10 m e isoterme a 850 hPa (°C)", fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out / "fronti_analisi_24h_48h.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    genera_tre_mappe()
