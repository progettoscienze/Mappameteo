import datetime
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from scipy.ndimage import gaussian_filter, minimum_filter, maximum_filter
from herbie import Herbie

# 1. Cerca l'ultimo run disponibile del modello GFS (0.25 gradi)
date_str = ""
run_date = None

for hours_back in range(3, 18, 3):
    try:
        t_try = datetime.datetime.utcnow() - datetime.timedelta(hours=hours_back)
        run_hour = (t_try.hour // 6) * 6
        run_date = t_try.replace(hour=run_hour, minute=0, second=0, microsecond=0)
        date_str = run_date.strftime("%Y-%m-%d %H:00")
        
        # Verifica disponibilità del run controllando la prima scadenza (+12h)
        H_test = Herbie(date_str, model="gfs", product="pgrb2.0p25", fxx=12)
        if H_test.grib:
            break
    except Exception:
        run_date = None
        continue

if run_date is None:
    raise RuntimeError("Nessun run GFS disponibile al momento.")

# 2. Coordinate ritaglio Italia e mari adiacenti
lon_min, lon_max = 5.5, 19.5
lat_min, lat_max = 35.5, 48.0

def prep(ds):
    ds = ds.assign_coords(longitude=(((ds.longitude + 180) % 360) - 180)).sortby("longitude")
    return ds.sel(longitude=slice(lon_min, lon_max), latitude=slice(lat_max, lat_min))

def get_vals(ds):
    var_name = list(ds.data_vars)[0]
    return ds[var_name].values

def setup_map_italia():
    fig = plt.figure(figsize=(11, 11), dpi=150)
    ax = plt.axes(projection=ccrs.PlateCarree())
    ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())
    
    # Dettagli geografici ad alta risoluzione (10m) per zoom Italia
    ax.add_feature(cfeature.LAND.with_scale("10m"), facecolor="#f4f4f0", zorder=1)
    ax.add_feature(cfeature.OCEAN.with_scale("10m"), facecolor="#e6f0f7", zorder=1)
    ax.add_feature(cfeature.LAKES.with_scale("10m"), facecolor="#e6f0f7", edgecolor="#666666", linewidth=0.4, zorder=4)
    ax.add_feature(cfeature.COASTLINE.with_scale("10m"), linewidth=0.9, edgecolor="#222222", zorder=5)
    ax.add_feature(cfeature.BORDERS.with_scale("10m"), linewidth=0.7, edgecolor="#444444", zorder=5)
    ax.add_feature(cfeature.STATES.with_scale("10m"), linewidth=0.35, edgecolor="#888888", linestyle=":", zorder=4)
    return fig, ax

def add_footer(ax):
    txt = ax.text(
        0.99, 0.012, "© https://progettoscienze.com",
        transform=ax.transAxes, fontsize=10, fontweight="bold",
        color="#111111", ha="right", va="bottom", zorder=10
    )
    txt.set_path_effects([path_effects.withStroke(linewidth=2.5, foreground="white")])

# ==============================================================================
# 3. CICLO AUTOMATICO SCADENZE (+12h, +24h, +36h, +48h)
# ==============================================================================
scadenze = [12, 24, 36, 48]

for fxx in scadenze:
    print(f"Elaborazione scadenza +{fxx}h (Run {date_str} UTC)...")
    
    try:
        # Nel GFS, APCP si resetta ogni 6 ore: per ottenere 12h sommiamo (fxx-6) + fxx
        H_prev = Herbie(date_str, model="gfs", product="pgrb2.0p25", fxx=fxx - 6)
        H_curr = Herbie(date_str, model="gfs", product="pgrb2.0p25", fxx=fxx)
        
        if not (H_prev.grib and H_curr.grib):
            print(f"Dati incompleti per +{fxx}h, salto.")
            continue

        # Scarica variabili
        ds_p = prep(H_curr.xarray(":PRMSL:mean sea level:"))
        ds_0c = prep(H_curr.xarray(":HGT:0C isotherm:"))
        ds_apcp_1 = prep(H_prev.xarray(":APCP:surface:"))
        ds_apcp_2 = prep(H_curr.xarray(":APCP:surface:"))

        lons = ds_p.longitude.values
        lats = ds_p.latitude.values

        # Elaborazione campi (smoothing leggero adatto alla scala italiana)
        mslp = gaussian_filter(get_vals(ds_p) / 100.0, sigma=1.4)
        hgt_0c = gaussian_filter(get_vals(ds_0c), sigma=1.2)
        precip_12h = get_vals(ds_apcp_1) + get_vals(ds_apcp_2)

        valid_date_str = (run_date + datetime.timedelta(hours=fxx)).strftime("%Y-%m-%d %H:00")

        # Creazione mappa
        fig, ax = setup_map_italia()

        # A. Precipitazioni cumulate 12h (mm)
        precip_levels = [0.5, 2, 5, 10, 20, 30, 50, 75, 100, 150]
        precip_colors = [
            "#b3e2cd", "#66c2a5", "#3288bd", "#5e4fa2",
            "#fee08b", "#fdae61", "#f46d43", "#d53e4f", "#9e0142"
        ]

        cf_pr = ax.contourf(
            lons, lats, precip_12h,
            levels=precip_levels,
            colors=precip_colors,
            alpha=0.78,
            extend="max",
            zorder=2
        )
        cbar = plt.colorbar(cf_pr, ax=ax, orientation="horizontal", pad=0.025, aspect=35, shrink=0.80)
        cbar.set_label(f"Precipitazioni cumulate 12h (da +{fxx-6}h a +{fxx}h) [mm]", fontsize=10, fontweight="bold")

        # B. Altezza Zero Termico (ogni 250m per maggiore dettaglio su Alpi e Appennini)
        levels_0c = np.arange(250, 4750, 250)
        cs_0c = ax.contour(
            lons, lats, hgt_0c,
            levels=levels_0c,
            colors="#b30000",
            linestyles="dashed",
            linewidths=0.95,
            zorder=4
        )
        ax.clabel(cs_0c, inline=True, fontsize=8, fmt="%d m")

        # Evidenzia quota 1000m (riferimento neve collina/montagna in Italia)
        cs_0c_ref = ax.contour(
            lons, lats, hgt_0c,
            levels=[1000],
            colors="#7a0000",
            linestyles="dashed",
            linewidths=1.7,
            zorder=4
        )
        ax.clabel(cs_0c_ref, inline=True, fontsize=8.5, fmt="1000 m")

        # C. Isobare al suolo (ogni 2 hPa per cogliere minimi orografici italiani)
        cs_p = ax.contour(
            lons, lats, mslp,
            levels=np.arange(960, 1052, 2),
            colors="black",
            linewidths=1.2,
            zorder=6
        )
        ax.clabel(cs_p, inline=True, fontsize=8.5, fmt="%d")

        # D. Minimi (B) e Massimi (A) locali sul dominio Italia
        local_min = (mslp == minimum_filter(mslp, size=18)) & (mslp < 1010)
        local_max = (mslp == maximum_filter(mslp, size=18)) & (mslp > 1020)

        for y, x in np.argwhere(local_min):
            if lon_min + 0.8 < lons[x] < lon_max - 0.8 and lat_min + 0.8 < lats[y] < lat_max - 0.8:
                t_b = ax.text(
                    lons[x], lats[y], f"B\n{int(round(mslp[y, x]))}",
                    color="#cc0000", fontsize=11, fontweight="bold",
                    ha="center", va="center", zorder=8
                )
                t_b.set_path_effects([path_effects.withStroke(linewidth=2.5, foreground="white")])

        for y, x in np.argwhere(local_max):
            if lon_min + 0.8 < lons[x] < lon_max - 0.8 and lat_min + 0.8 < lats[y] < lat_max - 0.8:
                t_a = ax.text(
                    lons[x], lats[y], f"A\n{int(round(mslp[y, x]))}",
                    color="#0044cc", fontsize=11, fontweight="bold",
                    ha="center", va="center", zorder=8
                )
                t_a.set_path_effects([path_effects.withStroke(linewidth=2.5, foreground="white")])

        plt.title(
            f"https://progettoscienze.com  |  Italia: Pressione (hPa), Precipitazioni 12h (mm) e Zero Termico (m)\n"
            f"Modello GFS - Run: {date_str} UTC  |  Valida: {valid_date_str} UTC (+{fxx}h)",
            fontsize=10.5, fontweight="bold", pad=12
        )
        add_footer(ax)
        plt.tight_layout()
        
        filename = f"mappa_italia_{fxx:02d}h.png"
        plt.savefig(filename, bbox_inches="tight")
        plt.close(fig)
        print(f"Salvata: {filename}")

    except Exception as e:
        print(f"Errore durante l'elaborazione di +{fxx}h: {e}")
