import datetime
import io
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import gaussian_filter, minimum_filter, maximum_filter

# ==============================================================================
# 1. DEFINIZIONE FINESTRA TEMPORALE (Ultimo ciclo sinottico utile: 00 o 12 UTC)
# ==============================================================================
now_utc = datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)
ref_time = now_utc - datetime.timedelta(hours=3)
synop_hour = (ref_time.hour // 12) * 12
target_dt = ref_time.replace(hour=synop_hour, minute=0, second=0, microsecond=0)
date_str = target_dt.strftime("%Y-%m-%d %H:00")
print(f"Avvio analisi osservata per il ciclo: {date_str} UTC")

# ==============================================================================
# 2. SCARICAMENTO PRESSIONE AL SUOLO (METAR + BOE MARINE NDBC)
# ==============================================================================
# 2A. METAR aeroportuali globali (NOAA Aviation Weather Center)
print("1/3 - Scaricamento METAR globali (NOAA AWC)...")
metar_url = "https://aviationweather.gov"
df_metar = pd.read_csv(metar_url, compression="gzip", skiprows=5, low_memory=False)

df_sfc_land = df_metar[
    (df_metar["latitude"] >= 12) &
    (df_metar["sea_level_pressure_mb"].notna()) &
    (df_metar["sea_level_pressure_mb"].between(940, 1065))
][["station_id", "latitude", "longitude", "sea_level_pressure_mb"]].copy()
df_sfc_land.columns = ["id", "lat", "lon", "mslp"]
df_sfc_land = df_sfc_land.drop_duplicates(subset=["id"])

# 2B. Boe marine e navi meteo (NOAA NDBC latest_obs)
print("2/3 - Scaricamento dati oceanici boe/navi (NOAA NDBC)...")
ndbc_url = "https://noaa.gov"
try:
    resp_ndbc = requests.get(ndbc_url, timeout=30)
    lines = resp_ndbc.text.splitlines()
    # La riga 0 è l'intestazione (#STN LAT LON ... PRES ...), la riga 1 contiene le unità
    header = lines[0].lstrip("#").split()
    df_ndbc = pd.read_csv(
        io.StringIO("\n".join(lines[2:])),
        sep=r"\s+",
        names=header,
        na_values=["MM", "9999.0", "999.0"]
    )
    df_sfc_sea = df_ndbc[
        (df_ndbc["LAT"] >= 12) &
        (df_ndbc["PRES"].notna()) &
        (df_ndbc["PRES"].between(940, 1065))
    ][["STN", "LAT", "LON", "PRES"]].copy()
    df_sfc_sea.columns = ["id", "lat", "lon", "mslp"]
    df_sfc_sea = df_sfc_sea.drop_duplicates(subset=["id"])
    print(f"   -> Recuperate {len(df_sfc_land)} stazioni terrestri e {len(df_sfc_sea)} boe/navi.")
except Exception as e:
    print(f"   -> Avviso: feed boe NDBC non disponibile ({e}), proseguo solo con METAR.")
    df_sfc_sea = pd.DataFrame(columns=["id", "lat", "lon", "mslp"])

# Unione dataset suolo (terra + mare)
df_mslp = pd.concat([df_sfc_land, df_sfc_sea], ignore_index=True)

# ==============================================================================
# 3. SCARICAMENTO TEMPERATURA 850 hPa (RADIOSONDAGGI - IOWA MESONET)
# ==============================================================================
print("3/3 - Scaricamento radiosondaggi 850 hPa (IEM RAOB)...")
sts = target_dt.strftime("%Y-%m-%dT%H:%MZ")
ets = (target_dt + datetime.timedelta(hours=1)).strftime("%Y-%m-%dT%H:%MZ")
raob_url = f"https://iastate.edu{sts}&ets={ets}&dl=1"

resp_raob = requests.get(raob_url, timeout=60)
df_raob = pd.read_csv(io.StringIO(resp_raob.text), low_memory=False)

df_850 = df_raob[
    (df_raob["pressure_mb"] == 850) &
    (df_raob["tmpc"].notna())
][["station", "tmpc"]].drop_duplicates(subset=["station"])

# Coordinate stazioni radiosonda dal catalogo globale IEM
stations_url = "https://iastate.edu"
df_st = pd.read_csv(stations_url)
df_850 = pd.merge(df_850, df_st[["stid", "lat", "lon"]], left_on="station", right_on="stid")
df_850 = df_850[(df_850["lat"] >= 12) & (df_850["tmpc"].between(-55, 45))]
print(f"   -> Recuperati {len(df_850)} radiosondaggi validi a 850 hPa nell'Emisfero Nord.")

# ==============================================================================
# 4. INTERPOLAZIONE SU GRIGLIA REGOLARE
# ==============================================================================
grid_lon = np.linspace(-180, 180, 361)  # Passo 1°
grid_lat = np.linspace(12, 90, 79)
LON, LAT = np.meshgrid(grid_lon, grid_lat)

def interpolate_to_grid(lons, lats, values, sigma=2.2):
    # Replica ai bordi ±360° per continuità sul meridiano di cambio data
    lons_ext = np.concatenate([lons - 360, lons, lons + 360])
    lats_ext = np.concatenate([lats, lats, lats])
    vals_ext = np.concatenate([values, values, values])
    
    interp = LinearNDInterpolator(list(zip(lons_ext, lats_ext)), vals_ext)
    grid = interp(LON, LAT)
    
    # Riempie eventuali NaN estremi al Polo Nord con la media zonale per il filtro gaussiano
    nan_mask = np.isnan(grid)
    if np.any(nan_mask):
        col_mean = np.nanmean(grid, axis=1, keepdims=True)
        # Fallback globale se un'intera latitudine polare è vuota
        col_mean = np.where(np.isnan(col_mean), np.nanmean(grid), col_mean)
        grid = np.where(nan_mask, col_mean, grid)
    return gaussian_filter(grid, sigma=sigma)

mslp_grid = interpolate_to_grid(df_mslp["lon"].values, df_mslp["lat"].values, df_mslp["mslp"].values, sigma=2.0)
t850_grid = interpolate_to_grid(df_850["lon"].values, df_850["lat"].values, df_850["tmpc"].values, sigma=2.6)

# ==============================================================================
# 5. FUNZIONE DI PLOTTING RIUTILIZZABILE (EMISFERO NORD & EUROPA)
# ==============================================================================
def render_synoptic_map(projection, extent, filename, title_area, is_polar=True):
    fig = plt.figure(figsize=(14, 13 if is_polar else 10), dpi=150)
    ax = plt.axes(projection=projection)
    ax.set_extent(extent, crs=ccrs.PlateCarree())

    ax.add_feature(cfeature.LAND, facecolor="#f4f4f0", zorder=1)
    ax.add_feature(cfeature.OCEAN, facecolor="#e6f0f7", zorder=1)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.75, edgecolor="#333333", zorder=4)
    ax.add_feature(cfeature.BORDERS, linewidth=0.45, edgecolor="#666666", zorder=4)

    # 1. Isoterme 850 hPa (sfondo colorato + tratteggio)
    cf = ax.contourf(
        LON, LAT, t850_grid, levels=np.arange(-32, 32, 2),
        cmap="RdYlBu_r", alpha=0.65, extend="both",
        transform=ccrs.PlateCarree(), zorder=2
    )
    cbar = plt.colorbar(cf, ax=ax, orientation="horizontal", pad=0.03, aspect=40, shrink=0.78)
    cbar.set_label("Temperatura osservata a 850 hPa (°C) — Radiosondaggi TEMP", fontsize=9.5, fontweight="bold")

    cs_t = ax.contour(
        LON, LAT, t850_grid, levels=np.arange(-28, 32, 4),
        colors="#444444", linestyles="dashed", linewidths=0.7,
        transform=ccrs.PlateCarree(), zorder=3
    )
    ax.clabel(cs_t, inline=True, fontsize=7, fmt="%d°")

    # 2. Puntini delle stazioni reali (trasparenza leggera per non sporcare la lettura)
    ax.scatter(
        df_sfc_land["lon"], df_sfc_land["lat"], s=1.5 if is_polar else 4,
        c="#222222", alpha=0.22, transform=ccrs.PlateCarree(), zorder=4, label="METAR (Terra)"
    )
    ax.scatter(
        df_sfc_sea["lon"], df_sfc_sea["lat"], s=4 if is_polar else 9,
        c="#006699", alpha=0.45, transform=ccrs.PlateCarree(), zorder=4, label="Boe/Navi NDBC (Mare)"
    )
    ax.scatter(
        df_850["lon"], df_850["lat"], s=10 if is_polar else 18, marker="^",
        c="#660066", alpha=0.55, transform=ccrs.PlateCarree(), zorder=6, label="Radiosondaggi 850 hPa"
    )

    # 3. Isobare al suolo
    cs_p = ax.contour(
        LON, LAT, mslp_grid, levels=np.arange(956, 1056, 4),
        colors="black", linewidths=1.25, transform=ccrs.PlateCarree(), zorder=5
    )
    ax.clabel(cs_p, inline=True, fontsize=7.5 if is_polar else 8.5, fmt="%d")

    # 4. Centri di Bassa (B) e Alta (A) Pressione
    win_size = 18 if is_polar else 14
    local_min = (mslp_grid == minimum_filter(mslp_grid, size=win_size)) & (mslp_grid < 1006)
    local_max = (mslp_grid == maximum_filter(mslp_grid, size=win_size)) & (mslp_grid > 1022)

    lon_min, lon_max, lat_min, lat_max = extent
    for y, x in np.argwhere(local_min):
        lo, la = grid_lon[x], grid_lat[y]
        in_bounds = (22 < la < 84) if is_polar else (lon_min + 2 < lo < lon_max - 2 and lat_min + 2 < la < lat_max - 2)
        if in_bounds:
            tb = ax.text(lo, la, f"B\n{int(round(mslp_grid[y, x]))}", color="#cc0000", fontsize=10, fontweight="bold", ha="center", va="center", transform=ccrs.PlateCarree(), zorder=8)
            tb.set_path_effects([path_effects.withStroke(linewidth=2.5, foreground="white")])

    for y, x in np.argwhere(local_max):
        lo, la = grid_lon[x], grid_lat[y]
        in_bounds = (22 < la < 84) if is_polar else (lon_min + 2 < lo < lon_max - 2 and lat_min + 2 < la < lat_max - 2)
        if in_bounds:
            ta = ax.text(lo, la, f"A\n{int(round(mslp_grid[y, x]))}", color="#0044cc", fontsize=10, fontweight="bold", ha="center", va="center", transform=ccrs.PlateCarree(), zorder=8)
            ta.set_path_effects([path_effects.withStroke(linewidth=2.5, foreground="white")])

    # Legenda stazioni e titolo
    leg = ax.legend(loc="lower left", fontsize=8, framealpha=0.85, markerscale=1.5)
    leg.set_zorder(10)

    plt.title(
        f"https://progettoscienze.com  |  Analisi Sinottica Reale ({title_area}): Isobare e Isoterme 850 hPa\n"
        f"Dati osservati METAR + Boe NDBC + Radiosondaggi TEMP (No Modelli) — {date_str} UTC",
        fontsize=11.5, fontweight="bold", pad=12
    )
