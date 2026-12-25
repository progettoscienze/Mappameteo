import bz2
import datetime
import io
import os
import re
import tempfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import requests
import xarray as xr
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
import cartopy.crs as ccrs
import cartopy.feature as cfeature

SITE_URL = "https://progettoscienze.com"
LOGO_URL = (
    "https://wp.com"
    "/wp-content/uploads/2020/08/cropped-progettoscienze-1.png?fit=500%2C500&ssl=1"
)
BASE_DWD = "https://opendata." + "dwd.de/weather/nwp"
TMP_DIR = "/dev/shm" if os.path.isdir("/dev/shm") else tempfile.gettempdir()
FXX = 48
THRESHOLDS_CM = [2, 5, 10]

def find_eps_file(model, run_dt, var, fxx):
    run_str = run_dt.strftime("%Y%m%d%H")
    hh = run_dt.strftime("%H")
    dir_url = f"{BASE_DWD}/{model}/grib/{hh}/{var}/"
    r = requests.get(dir_url, timeout=15)
    if r.status_code != 200:
        return None
    links = re.findall(r'href="([^"]+\.grib2\.bz2)"', r.text)
    candidates = [
        name for name in links
        if "regular-lat-lon" in name and run_str in name and f"_{fxx:03d}_" in name
    ]
    if not candidates:
        candidates = [
            name for name in links
            if run_str in name and f"_{fxx:03d}_" in name and "icosahedral" not in name
        ]
    return dir_url + candidates[0] if candidates else None

BASE_DWD = "https://" + "opendata.dwd.de" + "/weather/nwp"
RESOLVED_BASE = {}

FILE_INDEX = {}

def list_entries(url, headers):
    r = requests.get(url, headers=headers, timeout=15)
    if r.status_code != 200:
        return [], []
    hrefs = [
        h for h in re.findall(r'href="([^"]+)"', r.text)
        if not h.startswith(".") and not h.startswith("?") and not h.startswith("/")
    ]
    dirs = [h.rstrip("/") for h in hrefs if h.endswith("/")]
    files = [h for h in hrefs if not h.endswith("/")]
    return dirs, files

def find_latest_run(model, fxx=FXX):
    headers = {"User-Agent": "Mozilla/5.0"}
    model_root = f"{BASE_DWD}/v1/m/{model}"
    top_dirs, _ = list_entries(f"{model_root}/", headers)
    print(f"[{model}] Sottocartelle in {model_root}/:", top_dirs[:25])

    # Raccoglie le cartelle foglia che contengono le variabili (es. snow_gsp, snow_con, t_2m)
    var_parents = []
    queue = [(model_root, 0)]
    visited = set()
    while queue:
        cur, depth = queue.pop(0)
        if cur in visited or depth > 4:
            continue
        visited.add(cur)
        dirs, _ = list_entries(f"{cur}/", headers)
        if "snow_gsp" in dirs:
            var_parents.append(cur)
            continue
        # Se ci sono timestamp YYYYMMDDHH o ore 00..21, tiene prima i più recenti
        ranked = sorted(
            [d for d in dirs if "icosahedral" not in d.lower()],
            reverse=True,
        )
        for d in ranked[:8]:
            queue.append((f"{cur}/{d}", depth + 1))

    if not var_parents:
        raise RuntimeError(f"Nessuna cartella snow_gsp trovata sotto {model_root}/ (viste: {top_dirs[:25]})")

    found_runs = {}
    for parent in var_parents:
        _, files = list_entries(f"{parent}/snow_gsp/", headers)
        for name in files:
            if not name.endswith(".bz2") or "icosahedral" in name or f"_{fxx:03d}_" not in name:
                continue
            m_ts = re.search(r"(\d{10})", name)
            if m_ts:
                run_str = m_ts.group(1)
                found_runs.setdefault(run_str, []).append(parent)

    if not found_runs:
        _, sample = list_entries(f"{var_parents[0]}/snow_gsp/", headers)
        raise RuntimeError(
            f"Nessun file +{fxx}h trovato in {var_parents[0]}/snow_gsp/ (esempi: {sample[:3]})"
        )

    latest_str = max(found_runs.keys())
    FILE_INDEX[(model, latest_str)] = found_runs[latest_str]
    latest_dt = datetime.datetime.strptime(latest_str, "%Y%m%d%H")
    print(f"[{model}] Run scelto da DWD: {latest_str} ({found_runs[latest_str][0]})")
    return latest_dt

def find_eps_file(model, run_dt, var, fxx):
    headers = {"User-Agent": "Mozilla/5.0"}
    run_str = run_dt.strftime("%Y%m%d%H")
    parents = FILE_INDEX.get((model, run_str), [])
    for parent in parents:
        var_dir = f"{parent}/{var}"
        _, files = list_entries(f"{var_dir}/", headers)
        matches = [
            name for name in files
            if name.endswith(".bz2")
            and "icosahedral" not in name
            and run_str in name
            and f"_{fxx:03d}_" in name
        ]
        if matches:
            preferred = [m for m in matches if "regular-lat-lon" in m]
            chosen = preferred[0] if preferred else matches[0]
            return f"{var_dir}/{chosen}"
    return None

def find_eps_file(model, run_dt, var, fxx):
    grib_base = resolve_model_grib_url(model)
    run_str = run_dt.strftime("%Y%m%d%H")
    hh = run_dt.strftime("%H")
    dir_url = f"{grib_base}/{hh}/{var}/"
    r = requests.get(dir_url, timeout=15)
    if r.status_code != 200:
        return None
    links = re.findall(r'href="([^"]+\.grib2\.bz2)"', r.text)
    candidates = [
        name for name in links
        if "regular-lat-lon" in name and run_str in name and f"_{fxx:03d}_" in name
    ]
    if not candidates:
        candidates = [
            name for name in links
            if run_str in name and f"_{fxx:03d}_" in name and "icosahedral" not in name
        ]
    return dir_url + candidates[0] if candidates else None

def find_latest_run(model, fxx=FXX):
    grib_base = resolve_model_grib_url(model)
    found = []
    sample = []
    for hour in range(0, 24, 3):
        hh = f"{hour:02d}"
        dir_url = f"{grib_base}/{hh}/snow_gsp/"
        try:
            r = requests.get(dir_url, timeout=15)
            if r.status_code != 200:
                continue
        except Exception:
            continue
        links = re.findall(r'href="([^"]+\.grib2\.bz2)"', r.text)
        if not sample and links:
            sample = links[:3]
        for name in links:
            if "icosahedral" in name or f"_{fxx:03d}_" not in name:
                continue
            m_ts = re.search(r"_(\d{10})_", name)
            if m_ts:
                found.append(datetime.datetime.strptime(m_ts.group(1), "%Y%m%d%H"))
    if found:
        latest = max(found)
        print(f"[{model}] Run scelto da {grib_base}: {latest:%Y%m%d%H}")
        return latest
    ri = requests.get(f"{grib_base}/00/", timeout=15)
    vars_avail = re.findall(r'href="([^"/]+/)"', ri.text)
    print(f"[{model}] Variabili disponibili in {grib_base}/00/:", vars_avail[:45])
    print(f"[{model}] Esempi file in directory:", sample)
    raise RuntimeError(f"Nessun run {model.upper()} +{fxx}h trovato in {grib_base}.")
    print("Scarico:", url)
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    raw_grib = bz2.decompress(r.content)

    fd, path = tempfile.mkstemp(suffix=".grib2", dir=TMP_DIR)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(raw_grib)
        ds = xr.open_dataset(path, engine="cfgrib", backend_kwargs={"indexpath": ""})
        ds.load()
    finally:
        if os.path.exists(path):
            os.remove(path)

    if float(ds.longitude.max()) > 180.0:
        ds = ds.assign_coords(longitude=(((ds.longitude + 180) % 360) - 180))
    ds = ds.sortby("longitude").sortby("latitude")
    sub = ds.sel(
        longitude=slice(lon_min - 0.4, lon_max + 0.4),
        latitude=slice(lat_min - 0.4, lat_max + 0.4),
    )
    da = sub[next(iter(sub.data_vars))]
    if "number" in da.dims:
        da = da.transpose("number", "latitude", "longitude")
        arr = np.nan_to_num(da.values, nan=0.0).astype(np.float32)
    else:
        arr = np.nan_to_num(da.values, nan=0.0).astype(np.float32)[np.newaxis, ...]
    return sub.longitude.values, sub.latitude.values, arr

def slr_from_t2m(t2m_c):
    return np.clip(9.5 - 0.7 * (t2m_c + 1.0), 6.0, 15.0)

def load_logo():
    try:
        r = requests.get(LOGO_URL, timeout=6)
        r.raise_for_status()
        return Image.open(io.BytesIO(r.content)).convert("RGBA")
    except Exception:
        return None

SITE_LOGO = load_logo()

PROB_LEVELS = [5, 15, 30, 50, 70, 85, 95, 100]
PROB_COLORS = [
    "#e0f2fe", "#bae6fd", "#7dd3fc", "#38bdf8",
    "#0284c7", "#4f46e5", "#7e22ce",
]
PROB_CMAP = ListedColormap(PROB_COLORS)
PROB_NORM = BoundaryNorm(PROB_LEVELS, ncolors=PROB_CMAP.N, clip=True)

CONFIGS = [
    {
        "model": "icon-d2-eps",
        "label": "ICON-D2-EPS (~2,2 km)",
        "area_title": "Nord Italia e Appennino settentrionale",
        "extent": (6.2, 14.2, 43.3, 47.4),
        "out": "mappa_prob_neve_icond2_nord_48h.png",
        "cities": [
            ("Torino", 7.69, 45.07),
            ("Milano", 9.19, 45.46),
            ("Genova", 8.93, 44.41),
            ("Bologna", 11.34, 44.49),
            ("Venezia", 12.33, 45.44),
            ("Trento", 11.12, 46.07),
            ("Bolzano", 11.35, 46.50),
            ("Trieste", 13.78, 45.65),
        ],
    },
    {
        "model": "icon-eu-eps",
        "label": "ICON-EU-EPS (~6,5 km)",
        "area_title": "Centro-Sud Italia e Isole",
        "extent": (8.0, 18.8, 36.5, 44.2),
        "out": "mappa_prob_neve_iconeu_centrosud_48h.png",
        "cities": [
            ("Firenze", 11.25, 43.77),
            ("Ancona", 13.52, 43.62),
            ("Perugia", 12.39, 43.11),
            ("L'Aquila", 13.40, 42.35),
            ("Roma", 12.50, 41.90),
            ("Campobasso", 14.67, 41.56),
            ("Napoli", 14.27, 40.85),
            ("Bari", 16.87, 41.12),
            ("Potenza", 15.81, 40.64),
            ("Catanzaro", 16.59, 38.91),
            ("Palermo", 13.36, 38.12),
            ("Cagliari", 9.12, 39.22),
        ],
    },
]

def build_eps_panel(cfg):
    lon_min, lon_max, lat_min, lat_max = cfg["extent"]
    model = cfg["model"]
    run_dt = find_latest_run(model, FXX)
    run_str = run_dt.strftime("%Y-%m-%d %H:00")
    valid_str = (run_dt + datetime.timedelta(hours=FXX)).strftime("%Y-%m-%d %H:00")

    with ThreadPoolExecutor(max_workers=3) as ex:
        f_gsp = ex.submit(load_eps_field, model, run_dt, "snow_gsp", FXX, lon_min, lon_max, lat_min, lat_max)
        f_con = ex.submit(load_eps_field, model, run_dt, "snow_con", FXX, lon_min, lon_max, lat_min, lat_max)
        f_t2m = ex.submit(load_eps_field, model, run_dt, "t_2m", 24, lon_min, lon_max, lat_min, lat_max)
        lons, lats, snow_gsp = f_gsp.result()
        _, _, snow_con = f_con.result()
        _, _, t2m_k = f_t2m.result()

    n_members = min(snow_gsp.shape[0], snow_con.shape[0], t2m_k.shape[0])
    swe_mm = np.clip(snow_gsp[:n_members] + snow_con[:n_members], 0.0, None)
    snow_cm = (swe_mm * slr_from_t2m(t2m_k[:n_members] - 273.15)) / 10.0

    fig, axes = plt.subplots(
        1, 3,
        figsize=(16.5, 6.2),
        dpi=125,
        facecolor="#ffffff",
        subplot_kw={"projection": ccrs.PlateCarree()},
    )
    stroke_lbl = [path_effects.withStroke(linewidth=2.0, foreground="white")]

    last_cf = None
    for ax, thr in zip(axes, THRESHOLDS_CM):
        ax.set_facecolor("#ffffff")
        ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())
        ax.add_feature(cfeature.LAND, facecolor="#f4f4f0", zorder=1)
        ax.add_feature(cfeature.OCEAN, facecolor="#eef6fc", zorder=1)
        ax.add_feature(cfeature.LAKES, facecolor="#dcebf7", edgecolor="#64748b", linewidth=0.35, zorder=2)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.75, edgecolor="#334155", zorder=5)
        ax.add_feature(cfeature.BORDERS, linewidth=0.65, edgecolor="#475569", zorder=5)
        ax.add_feature(
            cfeature.STATES.with_scale("10m"),
            linewidth=0.3,
            edgecolor="#94a3b8",
            linestyle=":",
            zorder=4,
        )

        prob_pct = np.mean(snow_cm >= thr, axis=0) * 100.0
        masked = np.ma.masked_less(prob_pct, PROB_LEVELS[0])
        last_cf = ax.contourf(
            lons, lats, masked,
            levels=PROB_LEVELS, cmap=PROB_CMAP, norm=PROB_NORM,
            alpha=0.85, zorder=3,
        )

        for nome, lo, la in cfg["cities"]:
            ax.plot(lo, la, "o", color="#0f172a", markersize=2.4, zorder=7)
            lbl = ax.text(lo + 0.08, la + 0.05, nome, fontsize=6.0, fontweight="bold", color="#0f172a", zorder=8)
            lbl.set_path_effects(stroke_lbl)

        ax.set_title(f"Probabilità ≥ {thr} cm in {FXX}h", fontsize=11, fontweight="bold", pad=6)

    if SITE_LOGO is not None:
        box = OffsetImage(SITE_LOGO, zoom=0.075)
        ab = AnnotationBbox(
            box,
            (0.985, 0.98),
            xycoords="axes fraction",
            box_alignment=(1.0, 1.0),
            frameon=True,
            bboxprops={"facecolor": "white", "edgecolor": "#cbd5e1", "alpha": 0.92, "pad": 2.0},
            zorder=10,
        )
        axes[-1].add_artist(ab)

    cbar = fig.colorbar(
        last_cf, ax=axes, orientation="horizontal",
        fraction=0.045, pad=0.06, aspect=48, shrink=0.72,
    )
    cbar.set_ticks(PROB_LEVELS)
    cbar.set_label(
        f"Probabilità ensemble (% su {n_members} membri, SLR dinamico membro per membro)",
        fontsize=9.8, fontweight="bold",
    )

    fig.suptitle(
        f"https://progettoscienze.com  |  {cfg['area_title']}: Probabilità neve (+{FXX}h)\n"
        f"Ensemble {cfg['label']} - Run: {run_str} UTC  →  Valida fino a: {valid_str} UTC",
        fontsize=12, fontweight="bold", y=0.98,
    )
    fig.text(
        0.99, 0.01,
        "© https://progettoscienze.com",
        fontsize=9.0, fontweight="bold", color="#111111",
        ha="right", va="bottom",
    )
    fig.savefig(
        cfg["out"],
        bbox_inches="tight",
        facecolor="#ffffff",
        pil_kwargs={"compress_level": 6},
    )
    plt.close(fig)
    print("Salvata:", cfg["out"])

for cfg in CONFIGS:
    build_eps_panel(cfg)
