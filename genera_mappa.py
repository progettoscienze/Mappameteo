import datetime
import re
import requests
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from scipy.ndimage import gaussian_filter
from herbie import Herbie

# 1. Cerca l'ultimo run disponibile del modello GFS (0.25 gradi)
H = None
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

ds_p = H.xarray(":PRMSL:mean sea level:")
ds_t = H.xarray(":TMP:850 mb:")

# Ritaglia area Europa / Mediterraneo
lon_min, lon_max = -15, 35
lat_min, lat_max = 30, 60

ds_p = ds_p.assign_coords(longitude=(((ds_p.longitude + 180) % 360) - 180)).sortby("longitude")
ds_t = ds_t.assign_coords(longitude=(((ds_t.longitude + 180) % 360) - 180)).sortby("longitude")

ds_p = ds_p.sel(longitude=slice(lon_min, lon_max), latitude=slice(lat_max, lat_min))
ds_t = ds_t.sel(longitude=slice(lon_min, lon_max), latitude=slice(lat_max, lat_min))

lons = ds_p.longitude.values
lats = ds_p.latitude.values
mslp = gaussian_filter(ds_p["prmsl"].values / 100.0, sigma=2.0)  # hPa
temp850 = gaussian_filter(ds_t["t"].values - 273.15, sigma=1.5)   # °C

# 2. Imposta la mappa
fig = plt.figure(figsize=(12, 9), dpi=150)
ax = plt.axes(projection=ccrs.PlateCarree())
ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())

ax.add_feature(cfeature.LAND, facecolor="#f4f4f0", zorder=1)
ax.add_feature(cfeature.OCEAN, facecolor="#e6f0f7", zorder=1)
ax.add_feature(cfeature.COASTLINE, linewidth=0.8, edgecolor="#333333", zorder=4)
ax.add_feature(cfeature.BORDERS, linewidth=0.5, edgecolor="#666666", zorder=4)

# 3. Disegna Isoterme a 850 hPa
levels_t = np.arange(-24, 30, 2)
cf = ax.contourf(lons, lats, temp850, levels=levels_t, cmap="RdYlBu_r", alpha=0.65, extend="both", zorder=2)
cbar = plt.colorbar(cf, ax=ax, orientation="horizontal", pad=0.04, aspect=35, shrink=0.85)
cbar.set_label("Temperatura a 850 hPa (°C)", fontsize=10)

cs_t = ax.contour(lons, lats, temp850, levels=np.arange(-20, 28, 4), colors="#444444", linestyles="dashed", linewidths=0.7, zorder=3)
ax.clabel(cs_t, inline=True, fontsize=7, fmt="%d°")

# 4. Disegna Isobare al suolo (ogni 4 hPa)
levels_p = np.arange(960, 1052, 4)
cs_p = ax.contour(lons, lats, mslp, levels=levels_p, colors="black", linewidths=1.3, zorder=5)
ax.clabel(cs_p, inline=True, fontsize=8, fmt="%d")

# 5. Fronti sinottici dal bollettino NOAA WPC (Atlantico / Europa occidentale)
try:
    wpc_url = "https://noaa.gov"
    resp = requests.get(wpc_url, timeout=10)
    if resp.status_code == 200:
        lines = resp.text.splitlines()
        front_colors = {"COLD": "blue", "WARM": "red", "OCFNT": "purple", "STNRY": "green"}
        current_type = None
        coords = []
        for line in lines:
            tokens = line.split()
            if not tokens:
                continue
            if tokens[0] in front_colors:
                if current_type and len(coords) > 1:
                    f_lats, f_lons = zip(*coords)
                    ax.plot(f_lons, f_lats, color=front_colors[current_type], linewidth=2.5, zorder=6)
                current_type = tokens[0]
                coords = []
                tokens = tokens[1:]
            for tok in tokens:
                if re.match(r"^\d{4,5}$", tok):
                    lat_v = int(tok[:2])
                    lon_v = -int(tok[2:])
                    coords.append((lat_v, lon_v))
        if current_type and len(coords) > 1:
            f_lats, f_lons = zip(*coords)
            ax.plot(f_lons, f_lats, color=front_colors[current_type], linewidth=2.5, zorder=6)
except Exception as e:
    print("Fronti non disponibili:", e)

plt.title(f"Analisi Sinottica: Isobare (hPa), Isoterme 850 hPa (°C) e Fronti\nRun GFS: {date_str} UTC", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig("mappa.png", bbox_inches="tight")
