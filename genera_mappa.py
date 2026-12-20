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

# Scarica variabili suolo/850 hPa e 500 hPa
ds_p = H.xarray(":PRMSL:mean sea level:")
ds_t850 = H.xarray(":TMP:850 mb:")
ds_z500 = H.xarray(":HGT:500 mb:")
ds_t500 = H.xarray(":TMP:500 mb:")
ds_u500 = H.xarray(":UGRD:500 mb:")
ds_v500 = H.xarray(":VGRD:500 mb:")

# 2. Ritaglia area Europa completa
lon_min, lon_max = -25, 45
lat_min, lat_max = 28, 70

def prep(ds):
    ds = ds.assign_coords(longitude=(((ds.longitude + 180) % 360) - 180)).sortby("longitude")
    return ds.sel(longitude=slice(lon_min, lon_max), latitude=slice(lat_max, lat_min))

ds_p = prep(ds_p)
ds_t850 = prep(ds_t850)
ds_z500 = prep(ds_z500)
ds_t500 = prep(ds_t500)
ds_u500 = prep(ds_u500)
ds_v500 = prep(ds_v500)

lons = ds_p.longitude.values
lats = ds_p.latitude.values

def setup_map():
    fig = plt.figure(figsize=(14, 10), dpi=150)
    ax = plt.axes(projection=ccrs.PlateCarree())
    ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND, facecolor="#f4f4f0", zorder=1)
    ax.add_feature(cfeature.OCEAN, facecolor="#e6f0f7", zorder=1)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.8, edgecolor="#333333", zorder=4)
    ax.add_feature(cfeature.BORDERS, linewidth=0.5, edgecolor="#666666", zorder=4)
    return fig, ax

def add_footer(ax):
    txt = ax.text(
        0.99, 0.015, "© www.progettoscienze.com",
        transform=ax.transAxes, fontsize=10, fontweight="bold",
        color="#111111", ha="right", va="bottom", zorder=10
    )
    txt.set_path_effects([path_effects.withStroke(linewidth=2.5, foreground="white")])

# ==============================================================================
# MAPPA 1: ISOBARE AL SUOLO + ISOTERME 850 hPa (mappa.png)
# ==============================================================================
mslp = gaussian_filter(ds_p["prmsl"].values / 100.0, sigma=2.2)
temp850 = gaussian_filter(ds_t850["t"].values - 273.15, sigma=1.8)

fig, ax = setup_map()
cf = ax.contourf(lons, lats, temp850, levels=np.arange(-28, 32, 2), cmap="RdYlBu_r", alpha=0.65, extend="both", zorder=2)
cbar = plt.colorbar(cf, ax=ax, orientation="horizontal", pad=0.03, aspect=40, shrink=0.82)
cbar.set_label("Temperatura a 850 hPa (°C)", fontsize=10, fontweight="bold")

cs_t = ax.contour(lons, lats, temp850, levels=np.arange(-24, 32, 4), colors="#444444", linestyles="dashed", linewidths=0.7, zorder=3)
ax.clabel(cs_t, inline=True, fontsize=7, fmt="%d°")

cs_p = ax.contour(lons, lats, mslp, levels=np.arange(956, 1056, 4), colors="black", linewidths=1.3, zorder=5)
ax.clabel(cs_p, inline=True, fontsize=8, fmt="%d")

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

plt.title(f"www.progettoscienze.com  |  Analisi Sinottica Europa: Isobare (hPa) e Isoterme 850 hPa (°C)\nModello GFS - Run: {date_str} UTC", fontsize=12, fontweight="bold", pad=12)
add_footer(ax)
plt.tight_layout()
plt.savefig("mappa.png", bbox_inches="tight")
plt.close(fig)

# ==============================================================================
# MAPPA 2: GEOPOTENZIALE 500 hPa (dam) + ISOTERME 500 hPa + VENTI 500 hPa
# ==============================================================================
z500 = gaussian_filter(ds_z500["gh"].values / 10.0, sigma=2.0)   # decametri (dam)
t500 = gaussian_filter(ds_t500["t"].values - 273.15, sigma=1.8)  # °C
u500 = ds_u500["u"].values * 1.94384  # nodi (kt)
v500 = ds_v500["v"].values * 1.94384  # nodi (kt)

fig, ax = setup_map()

# Sfondo colorato: Geopotenziale a 500 hPa (dam)
cf5 = ax.contourf(lons, lats, z500, levels=np.arange(496, 604, 4), cmap="Spectral_r", alpha=0.68, extend="both", zorder=2)
cbar5 = plt.colorbar(cf5, ax=ax, orientation="horizontal", pad=0.03, aspect=40, shrink=0.82)
cbar5.set_label("Altezza Geopotenziale a 500 hPa (dam)", fontsize=10, fontweight="bold")

# Linee nere continue: Geopotenziale 500 hPa (ogni 4 dam)
cs_z = ax.contour(lons, lats, z500, levels=np.arange(496, 604, 4), colors="black", linewidths=1.3, zorder=5)
ax.clabel(cs_z, inline=True, fontsize=8, fmt="%d")

# Linee tratteggiate blu scuro: Isoterme a 500 hPa (ogni 4 °C)
cs_t5 = ax.contour(lons, lats, t500, levels=np.arange(-48, -4, 4), colors="#002266", linestyles="dashed", linewidths=1.0, zorder=6)
ax.clabel(cs_t5, inline=True, fontsize=7.5, fmt="%d°")

# Vettori del vento a 500 hPa (barbe meteorologiche in nodi)
skip = 9
ax.barbs(lons[::skip], lats[::skip], u500[::skip, ::skip], v500[::skip, ::skip], length=5.2, linewidth=0.65, color="#222222", zorder=7)

# Centri di Bassa (B) e Alta (A) pressione in quota a 500 hPa (in dam)
min_z = (z500 == minimum_filter(z500, size=28)) & (z500 < 548)
max_z = (z500 == maximum_filter(z500, size=28)) & (z500 > 564)

for y, x in np.argwhere(min_z):
    if lon_min + 2 < lons[x] < lon_max - 2 and lat_min + 2 < lats[y] < lat_max - 2:
        t_b = ax.text(lons[x], lats[y], f"B\n{int(round(z500[y, x]))}", color="#cc0000", fontsize=11, fontweight="bold", ha="center", va="center", zorder=9)
        t_b.set_path_effects([path_effects.withStroke(linewidth=2.5, foreground="white")])

for y, x in np.argwhere(max_z):
    if lon_min + 2 < lons[x] < lon_max - 2 and lat_min + 2 < lats[y] < lat_max - 2:
        t_a = ax.text(lons[x], lats[y], f"A\n{int(round(z500[y, x]))}", color="#0044cc", fontsize=11, fontweight="bold", ha="center", va="center", zorder=9)
        t_a.set_path_effects([path_effects.withStroke(linewidth=2.5, foreground="white")])

plt.title(f"www.progettoscienze.com  |  500 hPa: Geopotenziale (dam), Isoterme (°C) e Venti (kt)\nModello GFS - Run: {date_str} UTC", fontsize=12, fontweight="bold", pad=12)
add_footer(ax)
plt.tight_layout()
plt.savefig("mappa_500hpa.png", bbox_inches="tight")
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
