import datetime
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from scipy.ndimage import gaussian_filter
from herbie import Herbie

# 1. Cerca l'ultimo run disponibile del modello GFS (0.25 gradi)
H = None
date_str = ""
for hours_back in range(3, 18, 3):
    try:
        t_try = datetime.datetime.utcnow() - datetime.timedelta(hours=hours_back)
        run_hour = (t_try.hour // 6) * 6
        run_date = t_try.replace(hour=run_hour, minute=0, second=0, microsecond=0)
        date_str = run_date.strftime("%Y-%m-%d %H:00")
        H_test = Herbie(date_str, model="gfs", product="pgrb2.0p25", fxx=0)
        if H_test.grib:
            H = H_test
            break
    except Exception:
        continue

if H is None:
    raise RuntimeError("Nessun run GFS disponibile al momento.")

ds_p = H.xarray(":PRMSL:mean sea level:")
ds_t = H.xarray(":TMP:850 mb:")
ds_u = H.xarray(":UGRD:850 mb:")
ds_v = H.xarray(":VGRD:850 mb:")

# 2. Ritaglia area Europa completa (Atlantico -> Russia occ., Nord Africa -> Scandinavia)
lon_min, lon_max = -25, 45
lat_min, lat_max = 28, 70

for ds in [ds_p, ds_t, ds_u, ds_v]:
    ds.coords["longitude"] = (((ds.longitude + 180) % 360) - 180)

ds_p = ds_p.sortby("longitude").sel(longitude=slice(lon_min, lon_max), latitude=slice(lat_max, lat_min))
ds_t = ds_t.sortby("longitude").sel(longitude=slice(lon_min, lon_max), latitude=slice(lat_max, lat_min))
ds_u = ds_u.sortby("longitude").sel(longitude=slice(lon_min, lon_max), latitude=slice(lat_max, lat_min))
ds_v = ds_v.sortby("longitude").sel(longitude=slice(lon_min, lon_max), latitude=slice(lat_max, lat_min))

lons = ds_p.longitude.values
lats = ds_p.latitude.values
mslp = gaussian_filter(ds_p["prmsl"].values / 100.0, sigma=2.2)   # hPa
temp850 = gaussian_filter(ds_t["t"].values - 273.15, sigma=1.8)    # °C
u850 = gaussian_filter(ds_u["u"].values, sigma=2.0)
v850 = gaussian_filter(ds_v["v"].values, sigma=2.0)

# 3. Imposta la mappa
fig = plt.figure(figsize=(14, 10), dpi=150)
ax = plt.axes(projection=ccrs.PlateCarree())
ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())

ax.add_feature(cfeature.LAND, facecolor="#f4f4f0", zorder=1)
ax.add_feature(cfeature.OCEAN, facecolor="#e6f0f7", zorder=1)
ax.add_feature(cfeature.COASTLINE, linewidth=0.8, edgecolor="#333333", zorder=4)
ax.add_feature(cfeature.BORDERS, linewidth=0.5, edgecolor="#666666", zorder=4)

# 4. Disegna Isoterme a 850 hPa
levels_t = np.arange(-28, 32, 2)
cf = ax.contourf(lons, lats, temp850, levels=levels_t, cmap="RdYlBu_r", alpha=0.65, extend="both", zorder=2)
cbar = plt.colorbar(cf, ax=ax, orientation="horizontal", pad=0.03, aspect=40, shrink=0.82)
cbar.set_label("Temperatura a 850 hPa (°C)", fontsize=10, fontweight="bold")

cs_t = ax.contour(lons, lats, temp850, levels=np.arange(-24, 32, 4), colors="#444444", linestyles="dashed", linewidths=0.7, zorder=3)
ax.clabel(cs_t, inline=True, fontsize=7, fmt="%d°")

# 5. Calcolo automatico dei fronti (gradiente termico + avvezione a 850 hPa)
dT_dy, dT_dx = np.gradient(temp850)
grad_mag = np.hypot(dT_dx, dT_dy)
# Avvezione termica: positiva = aria calda avanza (fronte caldo), negativa = aria fredda avanza (fronte freddo)
advection = -(u850 * dT_dx + v850 * dT_dy)
# Parametro frontale (dove il gradiente cambia bruscamente)
dG_dy, dG_dx = np.gradient(grad_mag)
tfp = -(dG_dx * (dT_dx / (grad_mag + 1e-5)) + dG_dy * (dT_dy / (grad_mag + 1e-5)))

soglia_grad = np.percentile(grad_mag, 88)
front_mask = (grad_mag > soglia_grad) & (np.abs(tfp) < 0.04)

cold_front = np.where(front_mask & (advection < -0.5), tfp, np.nan)
warm_front = np.where(front_mask & (advection > 0.5), tfp, np.nan)

# Disegna linee frontali fredde (blu) e calde (rosso)
cs_cold = ax.contour(lons, lats, cold_front, levels=[0], colors="#0044cc", linewidths=2.4, zorder=6)
cs_warm = ax.contour(lons, lats, warm_front, levels=[0], colors="#cc0000", linewidths=2.4, zorder=6)

# Aggiunge simboli frontali (triangoli blu e semicerchi rossi) lungo le linee
for collection, marker, col in [(cs_cold.collections, "^", "#0044cc"), (cs_warm.collections, "o", "#cc0000")]:
    for path in collection[0].get_paths():
        verts = path.vertices
        if len(verts) > 12:
            step = max(8, len(verts) // 10)
            pts = verts[step//2::step]
            ax.plot(pts[:, 0], pts[:, 1], linestyle="none", marker=marker, markersize=6, color=col, zorder=7)

# 6. Disegna Isobare al suolo (ogni 4 hPa)
levels_p = np.arange(956, 1056, 4)
cs_p = ax.contour(lons, lats, mslp, levels=levels_p, colors="black", linewidths=1.3, zorder=5)
ax.clabel(cs_p, inline=True, fontsize=8, fmt="%d")

# 7. Intestazione e Copyright
plt.title(
    f"www.progettoscienze.it  |  Analisi Sinottica Europa: Isobare (hPa), Isoterme 850 hPa (°C) e Fronti\n"
    f"Modello GFS - Run: {date_str} UTC",
    fontsize=12,
    fontweight="bold",
    pad=12
)

# Firma Copyright in basso a destra sulla mappa
txt = ax.text(
    0.99, 0.015, "© www.progettoscienze.it",
    transform=ax.transAxes,
    fontsize=10,
    fontweight="bold",
    color="#111111",
    ha="right",
    va="bottom",
    zorder=10
)
txt.set_path_effects([path_effects.withStroke(linewidth=2.5, foreground="white")])

plt.tight_layout()
plt.savefig("mappa.png", bbox_inches="tight")
