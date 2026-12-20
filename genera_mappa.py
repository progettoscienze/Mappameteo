import datetime
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from scipy.ndimage import gaussian_filter, minimum_filter, maximum_filter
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

# 2. Ritaglia area Europa completa
lon_min, lon_max = -25, 45
lat_min, lat_max = 28, 70

for ds in [ds_p, ds_t]:
    ds.coords["longitude"] = (((ds.longitude + 180) % 360) - 180)

ds_p = ds_p.sortby("longitude").sel(longitude=slice(lon_min, lon_max), latitude=slice(lat_max, lat_min))
ds_t = ds_t.sortby("longitude").sel(longitude=slice(lon_min, lon_max), latitude=slice(lat_max, lat_min))

lons = ds_p.longitude.values
lats = ds_p.latitude.values
mslp = gaussian_filter(ds_p["prmsl"].values / 100.0, sigma=2.2)   # hPa
temp850 = gaussian_filter(ds_t["t"].values - 273.15, sigma=1.8)    # °C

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

# 5. Disegna Isobare al suolo (ogni 4 hPa)
levels_p = np.arange(956, 1056, 4)
cs_p = ax.contour(lons, lats, mslp, levels=levels_p, colors="black", linewidths=1.3, zorder=5)
ax.clabel(cs_p, inline=True, fontsize=8, fmt="%d")

# 6. Individua e segna i centri di Alta (A) e Bassa (B) pressione
local_min = (mslp == minimum_filter(mslp, size=28)) & (mslp < 1008)
local_max = (mslp == maximum_filter(mslp, size=28)) & (mslp > 1020)

for y, x in np.argwhere(local_min):
    if lon_min + 2 < lons[x] < lon_max - 2 and lat_min + 2 < lats[y] < lat_max - 2:
        t_b = ax.text(lons[x], lats[y], f"B\n{int(round(mslp[y, x]))}", color="#cc0000", fontsize=11, fontweight="bold", ha="center", va="center", zorder=8)
        t_b.set_path_effects([path_effects.withStroke(linewidth=2.5, foreground="white")])

for y, x in np.argwhere(local_max):
    if lon_min + 2 < lons[x] < lon_max - 2 and lat_min + 2 < lats[y] < lat_max - 2:
        t_a = ax.text(lons[x], lats[y], f"A\n{int(round(mslp[y, x]))}", color="#0044cc", fontsize=11, fontweight="bold", ha="center", va="center", zorder=8)
        t_a.set_path_effects([path_effects.withStroke(linewidth=2.5, foreground="white")])

# 7. Intestazione e Copyright www.progettoscienze.com
plt.title(
    f"www.progettoscienze.com  |  Analisi Sinottica Europa: Isobare (hPa) e Isoterme 850 hPa (°C)\n"
    f"Modello GFS - Run: {date_str} UTC",
    fontsize=12,
    fontweight="bold",
    pad=12
)

txt = ax.text(
    0.99, 0.015, "© www.progettoscienze.com",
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
