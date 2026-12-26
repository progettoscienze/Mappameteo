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

SITE_URL = "https://www.progettoscienze.com"
LOGO_URL = (
    "https://wp.com"
    "/wp-content/uploads/2020/08/cropped-progettoscienze-1.png?fit=500%2C500&ssl=1"
)
BASE_DWD = "https://" + "opendata.dwd.de" + "/weather/nwp"
TMP_DIR = "/dev/shm" if os.path.isdir("/dev/shm") else tempfile.gettempdir()
FXX = 48
THRESHOLDS_CM = [2, 5, 10]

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

HEADERS = {"User-Agent": "Mozilla/5.0"}

def find_latest_run(model, fxx=FXX):
    step_file = f"PT{fxx:03d}H00M.grib2"
    r_root = f"{BASE_DWD}/v1/m/{model}/p/SNOW_GSP/r"
    run_dirs, _ = list_entries(f"{r_root}/", HEADERS)
    iso_runs = sorted([d for d in run_dirs if re.match(r"^\d{4}-\d{2}-\d{2}T\d{2}", d)], reverse=True)

    for run_dir in iso_runs[:12]:
        e_url = f"{r_root}/{run_dir}/e"
        members, _ = list_entries(f"{e_url}/", HEADERS)
        if not members:
            continue
        test_url = f"{e_url}/{members[0]}/s/{step_file}"
        try:
            rh = requests.head(test_url, headers=HEADERS, timeout=10)
            if rh.status_code == 200:
                clean_iso = requests.utils.unquote(run_dir)[:13]
                run_dt = datetime.datetime.strptime(clean_iso, "%Y-%m-%dT%H")
                FILE_INDEX[(model, run_dt.strftime("%Y%m%d%H"))] = (run_dir, members)
                print(f"[{model}] Run scelto: {run_dir} ({len(members)} membri, {step_file})")
                return run_dt
        except Exception:
            continue

    raise RuntimeError(f"Nessun run {model.upper()} con {step_file} trovato in {r_root}/")

GRID_CACHE = {}

def _read_grib_values(path, target_hpa=None):
    import eccodes
    with open(path, "rb") as f:
        while True:
            gid = eccodes.codes_grib_new_from_file(f)
            if gid is None:
                break
            try:
                if target_hpa is not None:
                    try:
                        lvl = eccodes.codes_get_long(gid, "level")
                    except Exception:
                        lvl = None
                    if lvl not in (target_hpa, target_hpa * 100):
                        continue
                vals = eccodes.codes_get_values(gid).astype(np.float32)
                try:
                    uuid_hex = eccodes.codes_get_string(gid, "uuidOfHGrid")
                except Exception:
                    uuid_hex = ""
                vals = np.where((vals > 1e19) | np.isnan(vals), 0.0, vals)
                return vals, uuid_hex
            finally:
                eccodes.codes_release(gid)
    raise RuntimeError(f"Livello {target_hpa} hPa non trovato in {path}")


def _extract_clon_clat_from_nc_bytes(nc_bytes, expected_n):
    fd, path = tempfile.mkstemp(suffix=".nc", dir=TMP_DIR)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(nc_bytes)
        ds = xr.open_dataset(path)
        clon = np.rad2deg(ds["clon"].values).astype(np.float32)
        clat = np.rad2deg(ds["clat"].values).astype(np.float32)
        ds.close()
        if clon.size == expected_n and clat.size == expected_n:
            return ((clon + 180.0) % 360.0) - 180.0, clat
    except Exception:
        return None
    finally:
        if os.path.exists(path):
            os.remove(path)
    return None

def _try_load_coords_from_url(url, expected_n):
    import tarfile
    r = requests.get(url, headers=HEADERS, timeout=90)
    if r.status_code != 200:
        return None
    low = url.lower()
    if low.endswith(".tar.bz2") or low.endswith(".tar.gz") or low.endswith(".tgz") or low.endswith(".tar"):
        try:
            with tarfile.open(fileobj=io.BytesIO(r.content), mode="r:*") as tf:
                for member in tf.getmembers():
                    if member.isfile() and member.name.endswith(".nc"):
                        fobj = tf.extractfile(member)
                        if fobj is not None:
                            res = _extract_clon_clat_from_nc_bytes(fobj.read(), expected_n)
                            if res is not None:
                                return res
        except Exception:
            return None
        return None
    raw = bz2.decompress(r.content) if low.endswith(".bz2") else r.content
    return _extract_clon_clat_from_nc_bytes(raw, expected_n)

def _extract_clon_clat_from_any_bytes(raw_bytes, low_name, expected_n):
    import tarfile
    if low_name.endswith(".tar.bz2") or low_name.endswith(".tar.gz") or low_name.endswith(".tgz") or low_name.endswith(".tar"):
        try:
            with tarfile.open(fileobj=io.BytesIO(raw_bytes), mode="r:*") as tf:
                for member in tf.getmembers():
                    if member.isfile() and member.name.lower().endswith(".nc"):
                        fobj = tf.extractfile(member)
                        if fobj is not None:
                            res = _extract_clon_clat_from_nc_bytes(fobj.read(), expected_n)
                            if res is not None:
                                return res
        except Exception:
            return None
        return None
    if low_name.endswith(".bz2"):
        try:
            raw_bytes = bz2.decompress(raw_bytes)
        except Exception:
            return None
    return _extract_clon_clat_from_nc_bytes(raw_bytes, expected_n)

import threading

GRID_LOCK = threading.Lock()

def _find_first_grib_under(root_url, max_depth=6):
    queue = [(root_url.rstrip("/"), 0)]
    visited = set()
    while queue:
        cur, depth = queue.pop(0)
        if cur in visited or depth > max_depth:
            continue
        visited.add(cur)
        dirs, files = list_entries(f"{cur}/", HEADERS)
        for f in sorted(files):
            low = f.lower()
            if low.endswith(".grib2") or low.endswith(".grib2.bz2"):
                return f"{cur}/{f}"
        for d in sorted(dirs, reverse=True)[:2]:
            queue.append((f"{cur}/{d}", depth + 1))
    return None

def _load_coord_grib_values(url, expected_n):
    r = requests.get(url, headers=HEADERS, timeout=60)
    r.raise_for_status()
    raw = bz2.decompress(r.content) if url.lower().endswith(".bz2") else r.content
    fd, path = tempfile.mkstemp(suffix=".grib2", dir=TMP_DIR)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(raw)
        vals, _ = _read_grib_values(path)
    finally:
        if os.path.exists(path):
            os.remove(path)
    if vals.size != expected_n:
        raise RuntimeError(f"Lunghezza coordinate ({vals.size}) diversa da {expected_n} in {url}")
    if float(np.max(np.abs(vals))) <= 4.0:
        vals = np.rad2deg(vals).astype(np.float32)
    return vals

def _resolve_unstructured_coords(model, expected_n, uuid_hex):
    key = (model, expected_n)
    with GRID_LOCK:
        if key in GRID_CACHE:
            return GRID_CACHE[key]

        p_root = f"{BASE_DWD}/v1/m/{model}/p"
        clon_url = _find_first_grib_under(f"{p_root}/CLON")
        clat_url = _find_first_grib_under(f"{p_root}/CLAT")
        if not clon_url or not clat_url:
            raise RuntimeError(f"CLON/CLAT non trovati sotto {p_root}/ (clon={clon_url}, clat={clat_url})")

        clon = _load_coord_grib_values(clon_url, expected_n)
        clat = _load_coord_grib_values(clat_url, expected_n)
        clon = ((clon + 180.0) % 360.0) - 180.0

        GRID_CACHE[key] = (clon, clat)
        print(f"[{model}] Coordinate caricate da {clon_url} ({expected_n} punti)")
        return GRID_CACHE[key]

def _download_one_member(url, lon_min, lon_max, lat_min, lat_max, target_hpa=None):
    from scipy.interpolate import griddata
    model = "icon-d2-eps" if "icon-d2-eps" in url else "icon-eu-eps"
    r = requests.get(url, headers=HEADERS, timeout=45)
    r.raise_for_status()
    raw_grib = bz2.decompress(r.content) if url.lower().endswith(".bz2") else r.content
    fd, path = tempfile.mkstemp(suffix=".grib2", dir=TMP_DIR)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(raw_grib)
        vals_pt, uuid_hex = _read_grib_values(path, target_hpa=target_hpa)
    finally:
        if os.path.exists(path):
            os.remove(path)

    lons_pt, lats_pt = _resolve_unstructured_coords(model, vals_pt.size, uuid_hex)
    mask = (
        (lons_pt >= lon_min - 0.35)
        & (lons_pt <= lon_max + 0.35)
        & (lats_pt >= lat_min - 0.35)
        & (lats_pt <= lat_max + 0.35)
    )
    step = 0.03 if (lon_max - lon_min) <= 9.0 else 0.06
    glon_1d = np.arange(lon_min, lon_max + step * 0.5, step, dtype=np.float32)
    glat_1d = np.arange(lat_min, lat_max + step * 0.5, step, dtype=np.float32)
    glon_2d, glat_2d = np.meshgrid(glon_1d, glat_1d)

    grid_vals = griddata(
        (lons_pt[mask], lats_pt[mask]),
        vals_pt[mask],
        (glon_2d, glat_2d),
        method="nearest",
    ).astype(np.float32)
    return glon_1d, glat_1d, grid_vals


def load_eps_field(model, run_dt, var, fxx, lon_min, lon_max, lat_min, lat_max):
    run_key = run_dt.strftime("%Y%m%d%H")
    run_dir, members = FILE_INDEX[(model, run_key)]
    param = var.upper()
    step_file = f"PT{fxx:03d}H00M.grib2"
    base_e = f"{BASE_DWD}/v1/m/{model}/p/{param}/r/{run_dir}/e"
    urls = [f"{base_e}/{m}/s/{step_file}" for m in members]
    print(f"[{model}] Scarico {len(urls)} membri per {param} ({step_file})")

    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(
            ex.map(lambda u: _download_one_member(u, lon_min, lon_max, lat_min, lat_max), urls)
        )

    lons, lats = results[0][0], results[0][1]
    stacked = np.stack([item[2] for item in results], axis=0)
    return lons, lats, stacked

def slr_from_t2m(t2m_c):
    return np.clip(9.5 - 0.7 * (t2m_c + 1.0), 6.0, 15.0)

def load_logo():
    try:
        r = requests.get(LOGO_URL, timeout=6)
        r.raise_for_status()
        return Image.open(io.BytesIO(r.content)).convert("RGBA")
    except Exception:
        return None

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
SITE_LOGO = load_logo()

PROB_LEVELS = [5, 15, 30, 50, 70, 85, 95, 100]
PROB_COLORS = [
    "#e0f2fe", "#bae6fd", "#7dd3fc", "#38bdf8",
    "#0284c7", "#4f46e5", "#7e22ce",
]
PROB_CMAP = ListedColormap(PROB_COLORS)
PROB_NORM = BoundaryNorm(PROB_LEVELS, ncolors=PROB_CMAP.N, clip=True)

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

# for cfg in CONFIGS:
#     build_eps_panel(cfg)

FROST_THRESHOLDS_C = [2, 0, -2, -4, -6, -9, -12, -15, -18, -20]
FROST_STEPS = [12, 24, 36, 48]

def build_frost_panel(cfg):
    lon_min, lon_max, lat_min, lat_max = cfg["extent"]
    model = cfg["model"]
    run_dt = find_latest_run(model, FXX)
    run_str = run_dt.strftime("%Y-%m-%d %H:00")
    valid_str = (run_dt + datetime.timedelta(hours=FXX)).strftime("%Y-%m-%d %H:00")

    tmin_stack = None
    lons = lats = None
    for step in FROST_STEPS:
        lons, lats, t2m_k = load_eps_field(
            model, run_dt, "t_2m", step, lon_min, lon_max, lat_min, lat_max
        )
        t2m_c = t2m_k - 273.15
        tmin_stack = (
            t2m_c
            if tmin_stack is None
            else np.minimum(tmin_stack[: t2m_c.shape[0]], t2m_c[: tmin_stack.shape[0]])
        )

    n_members = tmin_stack.shape[0]
    out_file = cfg["out"].replace("mappa_prob_neve_", "mappa_prob_gelo_")

    fig, axes = plt.subplots(
        2, 5,
        figsize=(22.0, 9.2),
        dpi=120,
        facecolor="#ffffff",
        subplot_kw={"projection": ccrs.PlateCarree()},
    )
    axes_flat = axes.ravel()
    stroke_lbl = [path_effects.withStroke(linewidth=1.8, foreground="white")]

    last_cf = None
    for ax, thr in zip(axes_flat, FROST_THRESHOLDS_C):
        ax.set_facecolor("#ffffff")
        ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())
        ax.add_feature(cfeature.LAND, facecolor="#f4f4f0", zorder=1)
        ax.add_feature(cfeature.OCEAN, facecolor="#eef6fc", zorder=1)
        ax.add_feature(cfeature.LAKES, facecolor="#dcebf7", edgecolor="#64748b", linewidth=0.35, zorder=2)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.7, edgecolor="#334155", zorder=5)
        ax.add_feature(cfeature.BORDERS, linewidth=0.6, edgecolor="#475569", zorder=5)
        ax.add_feature(
            cfeature.STATES.with_scale("10m"),
            linewidth=0.28,
            edgecolor="#94a3b8",
            linestyle=":",
            zorder=4,
        )

        prob_pct = np.mean(tmin_stack <= thr, axis=0) * 100.0
        masked = np.ma.masked_less(prob_pct, PROB_LEVELS[0])
        last_cf = ax.contourf(
            lons, lats, masked,
            levels=PROB_LEVELS, cmap=PROB_CMAP, norm=PROB_NORM,
            alpha=0.85, zorder=3,
        )

        for nome, lo, la in cfg["cities"]:
            ax.plot(lo, la, "o", color="#0f172a", markersize=2.0, zorder=7)
            lbl = ax.text(lo + 0.08, la + 0.05, nome, fontsize=5.1, fontweight="bold", color="#0f172a", zorder=8)
            lbl.set_path_effects(stroke_lbl)

        ax.set_title(f"Probabilità T2m ≤ {thr} °C in {FXX}h", fontsize=9.8, fontweight="bold", pad=5)

    if SITE_LOGO is not None:
        box = OffsetImage(SITE_LOGO, zoom=0.068)
        ab = AnnotationBbox(
            box,
            (0.985, 0.98),
            xycoords="axes fraction",
            box_alignment=(1.0, 1.0),
            frameon=True,
            bboxprops={"facecolor": "white", "edgecolor": "#cbd5e1", "alpha": 0.92, "pad": 2.0},
            zorder=10,
        )
        axes_flat[4].add_artist(ab)

    cbar = fig.colorbar(
        last_cf, ax=axes_flat.tolist(), orientation="horizontal",
        fraction=0.032, pad=0.045, aspect=56, shrink=0.64,
    )
    cbar.set_ticks(PROB_LEVELS)
    cbar.set_label(
        f"Probabilità ensemble (% su {n_members} membri, minimo su +{', +'.join(str(s) for s in FROST_STEPS)}h)",
        fontsize=9.8, fontweight="bold",
    )

    fig.suptitle(
        f"https://progettoscienze.com  |  {cfg['area_title']}: Probabilità gelo su 10 soglie (+{FXX}h)\n"
        f"Ensemble {cfg['label']} - Run: {run_str} UTC  →  Valida fino a: {valid_str} UTC",
        fontsize=12.5, fontweight="bold", y=0.975,
    )
    fig.text(
        0.99, 0.01,
        "© https://progettoscienze.com",
        fontsize=9.0, fontweight="bold", color="#111111",
        ha="right", va="bottom",
    )
    fig.savefig(
        out_file,
        bbox_inches="tight",
        facecolor="#ffffff",
        pil_kwargs={"compress_level": 6},
    )
    plt.close(fig)
    print("Salvata:", out_file)

for cfg in CONFIGS:
    build_frost_panel(cfg)
PREC_THRESHOLDS_MM = [2, 5, 10, 20, 35, 50, 75, 100, 150, 200]

def build_prec_panel(cfg):
    lon_min, lon_max, lat_min, lat_max = cfg["extent"]
    model = cfg["model"]
    run_dt = find_latest_run(model, FXX)
    run_str = run_dt.strftime("%Y-%m-%d %H:00")
    valid_str = (run_dt + datetime.timedelta(hours=FXX)).strftime("%Y-%m-%d %H:00")

    lons, lats, tot_prec = load_eps_field(
        model, run_dt, "tot_prec", FXX, lon_min, lon_max, lat_min, lat_max
    )
    tot_prec = np.clip(tot_prec, 0.0, None)
    n_members = tot_prec.shape[0]
    out_file = cfg["out"].replace("mappa_prob_neve_", "mappa_prob_pioggia_")

    fig, axes = plt.subplots(
        2, 5,
        figsize=(22.0, 9.2),
        dpi=120,
        facecolor="#ffffff",
        subplot_kw={"projection": ccrs.PlateCarree()},
    )
    axes_flat = axes.ravel()
    stroke_lbl = [path_effects.withStroke(linewidth=1.8, foreground="white")]

    last_cf = None
    for ax, thr in zip(axes_flat, PREC_THRESHOLDS_MM):
        ax.set_facecolor("#ffffff")
        ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())
        ax.add_feature(cfeature.LAND, facecolor="#f4f4f0", zorder=1)
        ax.add_feature(cfeature.OCEAN, facecolor="#eef6fc", zorder=1)
        ax.add_feature(cfeature.LAKES, facecolor="#dcebf7", edgecolor="#64748b", linewidth=0.35, zorder=2)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.7, edgecolor="#334155", zorder=5)
        ax.add_feature(cfeature.BORDERS, linewidth=0.6, edgecolor="#475569", zorder=5)
        ax.add_feature(
            cfeature.STATES.with_scale("10m"),
            linewidth=0.28,
            edgecolor="#94a3b8",
            linestyle=":",
            zorder=4,
        )

        prob_pct = np.mean(tot_prec >= thr, axis=0) * 100.0
        masked = np.ma.masked_less(prob_pct, PROB_LEVELS[0])
        last_cf = ax.contourf(
            lons, lats, masked,
            levels=PROB_LEVELS, cmap=PROB_CMAP, norm=PROB_NORM,
            alpha=0.85, zorder=3,
        )

        for nome, lo, la in cfg["cities"]:
            ax.plot(lo, la, "o", color="#0f172a", markersize=2.0, zorder=7)
            lbl = ax.text(lo + 0.08, la + 0.05, nome, fontsize=5.1, fontweight="bold", color="#0f172a", zorder=8)
            lbl.set_path_effects(stroke_lbl)

        ax.set_title(f"Probabilità TOT_PREC ≥ {thr} mm in {FXX}h", fontsize=9.6, fontweight="bold", pad=5)

    if SITE_LOGO is not None:
        box = OffsetImage(SITE_LOGO, zoom=0.068)
        ab = AnnotationBbox(
            box,
            (0.985, 0.98),
            xycoords="axes fraction",
            box_alignment=(1.0, 1.0),
            frameon=True,
            bboxprops={"facecolor": "white", "edgecolor": "#cbd5e1", "alpha": 0.92, "pad": 2.0},
            zorder=10,
        )
        axes_flat[4].add_artist(ab)

    cbar = fig.colorbar(
        last_cf, ax=axes_flat.tolist(), orientation="horizontal",
        fraction=0.032, pad=0.045, aspect=56, shrink=0.64,
    )
    cbar.set_ticks(PROB_LEVELS)
    cbar.set_label(
        f"Probabilità ensemble (% su {n_members} membri, cumulata 0–{FXX}h da TOT_PREC)",
        fontsize=9.8, fontweight="bold",
    )

    fig.suptitle(
        f"https://progettoscienze.com  |  {cfg['area_title']}: Probabilità precipitazioni su 10 soglie (+{FXX}h)\n"
        f"Ensemble {cfg['label']} - Run: {run_str} UTC  →  Valida fino a: {valid_str} UTC",
        fontsize=12.5, fontweight="bold", y=0.975,
    )
    fig.text(
        0.99, 0.01,
        "© https://progettoscienze.com",
        fontsize=9.0, fontweight="bold", color="#111111",
        ha="right", va="bottom",
    )
    fig.savefig(
        out_file,
        bbox_inches="tight",
        facecolor="#ffffff",
        pil_kwargs={"compress_level": 6},
    )
    plt.close(fig)
    print("Salvata:", out_file)

for cfg in CONFIGS:
    build_prec_panel(cfg)


GUST_THRESHOLDS_KMH = [30, 40, 50, 60, 75, 90, 105, 120, 140, 160]
GUST_STEPS = [12, 24, 36, 48]

def build_gust_panel(cfg):
    lon_min, lon_max, lat_min, lat_max = cfg["extent"]
    model = cfg["model"]
    run_dt = find_latest_run(model, FXX)
    run_str = run_dt.strftime("%Y-%m-%d %H:00")
    valid_str = (run_dt + datetime.timedelta(hours=FXX)).strftime("%Y-%m-%d %H:00")

    vmax_stack = None
    lons = lats = None
    for step in GUST_STEPS:
        lons, lats, vmax_ms = load_eps_field(
            model, run_dt, "vmax_10m", step, lon_min, lon_max, lat_min, lat_max
        )
        vmax_kmh = np.clip(vmax_ms * 3.6, 0.0, None)
        vmax_stack = (
            vmax_kmh
            if vmax_stack is None
            else np.maximum(vmax_stack[: vmax_kmh.shape[0]], vmax_kmh[: vmax_stack.shape[0]])
        )

    n_members = vmax_stack.shape[0]
    out_file = cfg["out"].replace("mappa_prob_neve_", "mappa_prob_raffiche_")

    fig, axes = plt.subplots(
        2, 5,
        figsize=(22.0, 9.2),
        dpi=120,
        facecolor="#ffffff",
        subplot_kw={"projection": ccrs.PlateCarree()},
    )
    axes_flat = axes.ravel()
    stroke_lbl = [path_effects.withStroke(linewidth=1.8, foreground="white")]

    last_cf = None
    for ax, thr in zip(axes_flat, GUST_THRESHOLDS_KMH):
        ax.set_facecolor("#ffffff")
        ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())
        ax.add_feature(cfeature.LAND, facecolor="#f4f4f0", zorder=1)
        ax.add_feature(cfeature.OCEAN, facecolor="#eef6fc", zorder=1)
        ax.add_feature(cfeature.LAKES, facecolor="#dcebf7", edgecolor="#64748b", linewidth=0.35, zorder=2)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.7, edgecolor="#334155", zorder=5)
        ax.add_feature(cfeature.BORDERS, linewidth=0.6, edgecolor="#475569", zorder=5)
        ax.add_feature(
            cfeature.STATES.with_scale("10m"),
            linewidth=0.28,
            edgecolor="#94a3b8",
            linestyle=":",
            zorder=4,
        )

        prob_pct = np.mean(vmax_stack >= thr, axis=0) * 100.0
        masked = np.ma.masked_less(prob_pct, PROB_LEVELS[0])
        last_cf = ax.contourf(
            lons, lats, masked,
            levels=PROB_LEVELS, cmap=PROB_CMAP, norm=PROB_NORM,
            alpha=0.85, zorder=3,
        )

        for nome, lo, la in cfg["cities"]:
            ax.plot(lo, la, "o", color="#0f172a", markersize=2.0, zorder=7)
            lbl = ax.text(lo + 0.08, la + 0.05, nome, fontsize=5.1, fontweight="bold", color="#0f172a", zorder=8)
            lbl.set_path_effects(stroke_lbl)

        ax.set_title(f"Probabilità VMAX ≥ {thr} km/h in {FXX}h", fontsize=9.4, fontweight="bold", pad=5)

    if SITE_LOGO is not None:
        box = OffsetImage(SITE_LOGO, zoom=0.068)
        ab = AnnotationBbox(
            box,
            (0.985, 0.98),
            xycoords="axes fraction",
            box_alignment=(1.0, 1.0),
            frameon=True,
            bboxprops={"facecolor": "white", "edgecolor": "#cbd5e1", "alpha": 0.92, "pad": 2.0},
            zorder=10,
        )
        axes_flat[4].add_artist(ab)

    cbar = fig.colorbar(
        last_cf, ax=axes_flat.tolist(), orientation="horizontal",
        fraction=0.032, pad=0.045, aspect=56, shrink=0.64,
    )
    cbar.set_ticks(PROB_LEVELS)
    cbar.set_label(
        f"Probabilità ensemble (% su {n_members} membri, massimo su +{', +'.join(str(s) for s in GUST_STEPS)}h)",
        fontsize=9.8, fontweight="bold",
    )

    fig.suptitle(
        f"https://progettoscienze.com  |  {cfg['area_title']}: Probabilità raffiche di vento su 10 soglie (+{FXX}h)\n"
        f"Ensemble {cfg['label']} - Run: {run_str} UTC  →  Valida fino a: {valid_str} UTC",
        fontsize=12.5, fontweight="bold", y=0.975,
    )
    fig.text(
        0.99, 0.01,
        "© https://progettoscienze.com",
        fontsize=9.0, fontweight="bold", color="#111111",
        ha="right", va="bottom",
    )
    fig.savefig(
        out_file,
        bbox_inches="tight",
        facecolor="#ffffff",
        pil_kwargs={"compress_level": 6},
    )
    plt.close(fig)
    print("Salvata:", out_file)

for cfg in CONFIGS:
    build_gust_panel(cfg)

GUST_THRESHOLDS_KMH = [30, 40, 50, 60, 75, 90, 105, 120, 140, 160]
GUST_STEPS = [12, 24, 36, 48]

def build_gust_panel(cfg):
    lon_min, lon_max, lat_min, lat_max = cfg["extent"]
    model = cfg["model"]
    run_dt = find_latest_run(model, FXX)
    run_str = run_dt.strftime("%Y-%m-%d %H:00")
    valid_str = (run_dt + datetime.timedelta(hours=FXX)).strftime("%Y-%m-%d %H:00")

    vmax_stack = None
    lons = lats = None
    for step in GUST_STEPS:
        lons, lats, vmax_ms = load_eps_field(
            model, run_dt, "vmax_10m", step, lon_min, lon_max, lat_min, lat_max
        )
        vmax_kmh = np.clip(vmax_ms * 3.6, 0.0, None)
        vmax_stack = (
            vmax_kmh
            if vmax_stack is None
            else np.maximum(vmax_stack[: vmax_kmh.shape[0]], vmax_kmh[: vmax_stack.shape[0]])
        )

    n_members = vmax_stack.shape[0]
    out_file = cfg["out"].replace("mappa_prob_neve_", "mappa_prob_raffiche_")

    fig, axes = plt.subplots(
        2, 5,
        figsize=(22.0, 9.2),
        dpi=120,
        facecolor="#ffffff",
        subplot_kw={"projection": ccrs.PlateCarree()},
    )
    axes_flat = axes.ravel()
    stroke_lbl = [path_effects.withStroke(linewidth=1.8, foreground="white")]

    last_cf = None
    for ax, thr in zip(axes_flat, GUST_THRESHOLDS_KMH):
        ax.set_facecolor("#ffffff")
        ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())
        ax.add_feature(cfeature.LAND, facecolor="#f4f4f0", zorder=1)
        ax.add_feature(cfeature.OCEAN, facecolor="#eef6fc", zorder=1)
        ax.add_feature(cfeature.LAKES, facecolor="#dcebf7", edgecolor="#64748b", linewidth=0.35, zorder=2)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.7, edgecolor="#334155", zorder=5)
        ax.add_feature(cfeature.BORDERS, linewidth=0.6, edgecolor="#475569", zorder=5)
        ax.add_feature(
            cfeature.STATES.with_scale("10m"),
            linewidth=0.28,
            edgecolor="#94a3b8",
            linestyle=":",
            zorder=4,
        )

        prob_pct = np.mean(vmax_stack >= thr, axis=0) * 100.0
        masked = np.ma.masked_less(prob_pct, PROB_LEVELS[0])
        last_cf = ax.contourf(
            lons, lats, masked,
            levels=PROB_LEVELS, cmap=PROB_CMAP, norm=PROB_NORM,
            alpha=0.85, zorder=3,
        )

        for nome, lo, la in cfg["cities"]:
            ax.plot(lo, la, "o", color="#0f172a", markersize=2.0, zorder=7)
            lbl = ax.text(lo + 0.08, la + 0.05, nome, fontsize=5.1, fontweight="bold", color="#0f172a", zorder=8)
            lbl.set_path_effects(stroke_lbl)

        ax.set_title(f"Probabilità VMAX ≥ {thr} km/h in {FXX}h", fontsize=9.4, fontweight="bold", pad=5)

    if SITE_LOGO is not None:
        box = OffsetImage(SITE_LOGO, zoom=0.068)
        ab = AnnotationBbox(
            box,
            (0.985, 0.98),
            xycoords="axes fraction",
            box_alignment=(1.0, 1.0),
            frameon=True,
            bboxprops={"facecolor": "white", "edgecolor": "#cbd5e1", "alpha": 0.92, "pad": 2.0},
            zorder=10,
        )
        axes_flat[4].add_artist(ab)

    cbar = fig.colorbar(
        last_cf, ax=axes_flat.tolist(), orientation="horizontal",
        fraction=0.032, pad=0.045, aspect=56, shrink=0.64,
    )
    cbar.set_ticks(PROB_LEVELS)
    cbar.set_label(
        f"Probabilità ensemble (% su {n_members} membri, massimo su +{', +'.join(str(s) for s in GUST_STEPS)}h)",
        fontsize=9.8, fontweight="bold",
    )

    fig.suptitle(
        f"https://progettoscienze.com  |  {cfg['area_title']}: Probabilità raffiche di vento su 10 soglie (+{FXX}h)\n"
        f"Ensemble {cfg['label']} - Run: {run_str} UTC  →  Valida fino a: {valid_str} UTC",
        fontsize=12.5, fontweight="bold", y=0.975,
    )
    fig.text(
        0.99, 0.01,
        "© https://progettoscienze.com",
        fontsize=9.0, fontweight="bold", color="#111111",
        ha="right", va="bottom",
    )
    fig.savefig(
        out_file,
        bbox_inches="tight",
        facecolor="#ffffff",
        pil_kwargs={"compress_level": 6},
    )
    plt.close(fig)
    print("Salvata:", out_file)

for cfg in CONFIGS:
    build_gust_panel(cfg)

SNOW_WINDOWS = [
    (6, [1, 3, 5, 10, 20, 35]),
    (12, [2, 5, 10, 20, 35, 60]),
    (24, [5, 15, 30, 50, 80, 120]),
    (36, [10, 25, 45, 75, 115, 160]),
    (48, [15, 35, 60, 100, 150, 200]),
]

def build_snow_windows_panel(cfg):
    lon_min, lon_max, lat_min, lat_max = cfg["extent"]
    model = cfg["model"]
    run_dt = find_latest_run(model, FXX)
    run_str = run_dt.strftime("%Y-%m-%d %H:00")
    out_file = cfg["out"].replace("mappa_prob_neve_", "mappa_prob_neve_fasce_").replace("_48h.png", ".png")

    n_cols = len(SNOW_WINDOWS[0][1])
    fig, axes = plt.subplots(
        len(SNOW_WINDOWS), n_cols,
        figsize=(26.0, 20.2),
        dpi=115,
        facecolor="#ffffff",
        subplot_kw={"projection": ccrs.PlateCarree()},
    )
    stroke_lbl = [path_effects.withStroke(linewidth=1.8, foreground="white")]

    last_cf = None
    n_members_ref = 0
    for row_idx, (lead_h, thresholds) in enumerate(SNOW_WINDOWS):
        lons, lats, snow_gsp = load_eps_field(
            model, run_dt, "snow_gsp", lead_h, lon_min, lon_max, lat_min, lat_max
        )
        _, _, snow_con = load_eps_field(
            model, run_dt, "snow_con", lead_h, lon_min, lon_max, lat_min, lat_max
        )
        _, _, t2m_k = load_eps_field(
            model, run_dt, "t_2m", lead_h, lon_min, lon_max, lat_min, lat_max
        )

        n_members = min(snow_gsp.shape[0], snow_con.shape[0], t2m_k.shape[0])
        n_members_ref = n_members
        swe_mm = np.clip(snow_gsp[:n_members] + snow_con[:n_members], 0.0, None)
        snow_cm = (swe_mm * slr_from_t2m(t2m_k[:n_members] - 273.15)) / 10.0
        valid_str = (run_dt + datetime.timedelta(hours=lead_h)).strftime("%d/%m %H UTC")

        for col_idx, thr in enumerate(thresholds):
            ax = axes[row_idx, col_idx]
            ax.set_facecolor("#ffffff")
            ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())
            ax.add_feature(cfeature.LAND, facecolor="#f4f4f0", zorder=1)
            ax.add_feature(cfeature.OCEAN, facecolor="#eef6fc", zorder=1)
            ax.add_feature(cfeature.LAKES, facecolor="#dcebf7", edgecolor="#64748b", linewidth=0.3, zorder=2)
            ax.add_feature(cfeature.COASTLINE, linewidth=0.65, edgecolor="#334155", zorder=5)
            ax.add_feature(cfeature.BORDERS, linewidth=0.55, edgecolor="#475569", zorder=5)
            ax.add_feature(
                cfeature.STATES.with_scale("10m"),
                linewidth=0.25,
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
                ax.plot(lo, la, "o", color="#0f172a", markersize=1.9, zorder=7)
                lbl = ax.text(lo + 0.08, la + 0.05, nome, fontsize=4.8, fontweight="bold", color="#0f172a", zorder=8)
                lbl.set_path_effects(stroke_lbl)

            ax.set_title(f"0–{lead_h}h · ≥ {thr} cm (fino {valid_str})", fontsize=8.5, fontweight="bold", pad=4)
            area_tag = "icond2_nord" if "d2" in model else "iconeu_centrosud"
            single_file = f"mappa_prob_neve_singola_{area_tag}_{lead_h}h_{thr}cm.png"
            fig_s = plt.figure(figsize=(8.6, 6.4), dpi=130, facecolor="#ffffff")
            ax_s = plt.axes(projection=ccrs.PlateCarree())
            ax_s.set_facecolor("#ffffff")
            ax_s.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())
            ax_s.add_feature(cfeature.LAND, facecolor="#f4f4f0", zorder=1)
            ax_s.add_feature(cfeature.OCEAN, facecolor="#eef6fc", zorder=1)
            ax_s.add_feature(cfeature.LAKES, facecolor="#dcebf7", edgecolor="#64748b", linewidth=0.35, zorder=2)
            ax_s.add_feature(cfeature.COASTLINE, linewidth=0.75, edgecolor="#334155", zorder=5)
            ax_s.add_feature(cfeature.BORDERS, linewidth=0.65, edgecolor="#475569", zorder=5)
            ax_s.add_feature(
                cfeature.STATES.with_scale("10m"),
                linewidth=0.3,
                edgecolor="#94a3b8",
                linestyle=":",
                zorder=4,
            )
            cf_s = ax_s.contourf(
                lons, lats, masked,
                levels=PROB_LEVELS, cmap=PROB_CMAP, norm=PROB_NORM,
                alpha=0.85, zorder=3,
            )
            for nome, lo, la in cfg["cities"]:
                ax_s.plot(lo, la, "o", color="#0f172a", markersize=2.8, zorder=7)
                lbl_s = ax_s.text(lo + 0.08, la + 0.05, nome, fontsize=6.8, fontweight="bold", color="#0f172a", zorder=8)
                lbl_s.set_path_effects(stroke_lbl)
            cbar_s = fig_s.colorbar(cf_s, ax=ax_s, orientation="horizontal", pad=0.04, aspect=36, shrink=0.82)
            cbar_s.set_ticks(PROB_LEVELS)
            cbar_s.set_label(f"Probabilità ensemble (% su {n_members} membri)", fontsize=9, fontweight="bold")
            ax_s.set_title(
                f"https://progettoscienze.com  |  {cfg['area_title']}\n"
                f"Neve ≥ {thr} cm in 0–{lead_h}h (fino {valid_str}) · Run {run_str} UTC",
                fontsize=10.5, fontweight="bold", pad=10,
            )
            fig_s.savefig(single_file, bbox_inches="tight", facecolor="#ffffff", pil_kwargs={"compress_level": 6})
            plt.close(fig_s)

    if SITE_LOGO is not None:
        box = OffsetImage(SITE_LOGO, zoom=0.068)
        ab = AnnotationBbox(
            box,
            (0.985, 0.98),
            xycoords="axes fraction",
            box_alignment=(1.0, 1.0),
            frameon=True,
            bboxprops={"facecolor": "white", "edgecolor": "#cbd5e1", "alpha": 0.92, "pad": 2.0},
            zorder=10,
        )
        axes[0, n_cols - 1].add_artist(ab)

    cbar = fig.colorbar(
        last_cf, ax=axes.ravel().tolist(), orientation="horizontal",
        fraction=0.02, pad=0.028, aspect=62, shrink=0.58,
    )
    cbar.set_ticks(PROB_LEVELS)
    cbar.set_label(
        f"Probabilità ensemble (% su {n_members_ref} membri, SLR dinamico per singola scadenza 6–12–24–36–48h)",
        fontsize=9.8, fontweight="bold",
    )

    fig.suptitle(
        f"https://www.progettoscienze.com  |  {cfg['area_title']}: Probabilità neve per fasce 6–12–24–36–48h\n"
        f"Ensemble {cfg['label']} - Run: {run_str} UTC",
        fontsize=12.5, fontweight="bold", y=0.985,
    )
    fig.text(
        0.99, 0.008,
        "© https://www.progettoscienze.com",
        fontsize=9.0, fontweight="bold", color="#111111",
        ha="right", va="bottom",
    )
    fig.savefig(
        out_file,
        bbox_inches="tight",
        facecolor="#ffffff",
        pil_kwargs={"compress_level": 6},
    )
    plt.close(fig)
    print("Salvata:", out_file)

for cfg in CONFIGS:
    build_snow_windows_panel(cfg)

def save_single_prob_map(cfg, lons, lats, prob_pct, fname, title_line, cbar_label):
    lon_min, lon_max, lat_min, lat_max = cfg["extent"]
    masked = np.ma.masked_less(prob_pct, PROB_LEVELS[0])
    stroke_lbl = [path_effects.withStroke(linewidth=1.8, foreground="white")]
    fig_s = plt.figure(figsize=(8.6, 6.4), dpi=130, facecolor="#ffffff")
    ax_s = plt.axes(projection=ccrs.PlateCarree())
    ax_s.set_facecolor("#ffffff")
    ax_s.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())
    ax_s.add_feature(cfeature.LAND, facecolor="#f4f4f0", zorder=1)
    ax_s.add_feature(cfeature.OCEAN, facecolor="#eef6fc", zorder=1)
    ax_s.add_feature(cfeature.LAKES, facecolor="#dcebf7", edgecolor="#64748b", linewidth=0.35, zorder=2)
    ax_s.add_feature(cfeature.COASTLINE, linewidth=0.75, edgecolor="#334155", zorder=5)
    ax_s.add_feature(cfeature.BORDERS, linewidth=0.65, edgecolor="#475569", zorder=5)
    ax_s.add_feature(
        cfeature.STATES.with_scale("10m"),
        linewidth=0.3,
        edgecolor="#94a3b8",
        linestyle=":",
        zorder=4,
    )
    cf_s = ax_s.contourf(
        lons, lats, masked,
        levels=PROB_LEVELS, cmap=PROB_CMAP, norm=PROB_NORM,
        alpha=0.85, zorder=3,
    )
    for nome, lo, la in cfg["cities"]:
        ax_s.plot(lo, la, "o", color="#0f172a", markersize=2.8, zorder=7)
        lbl_s = ax_s.text(lo + 0.08, la + 0.05, nome, fontsize=6.8, fontweight="bold", color="#0f172a", zorder=8)
        lbl_s.set_path_effects(stroke_lbl)
    cbar_s = fig_s.colorbar(cf_s, ax=ax_s, orientation="horizontal", pad=0.04, aspect=36, shrink=0.82)
    cbar_s.set_ticks(PROB_LEVELS)
    cbar_s.set_label(cbar_label, fontsize=9, fontweight="bold")
    ax_s.set_title(title_line, fontsize=10.5, fontweight="bold", pad=10)
    fig_s.savefig(fname, bbox_inches="tight", facecolor="#ffffff", pil_kwargs={"compress_level": 6})
    plt.close(fig_s)

def export_extra_single_maps(cfg):
    lon_min, lon_max, lat_min, lat_max = cfg["extent"]
    model = cfg["model"]
    area_tag = "icond2_nord" if "d2" in model else "iconeu_centrosud"
    run_dt = find_latest_run(model, FXX)
    run_str = run_dt.strftime("%Y-%m-%d %H:00")
    valid_str = (run_dt + datetime.timedelta(hours=FXX)).strftime("%Y-%m-%d %H:00")

    tmin_stack = None
    lons = lats = None
    for step in FROST_STEPS:
        lons, lats, t2m_k = load_eps_field(model, run_dt, "t_2m", step, lon_min, lon_max, lat_min, lat_max)
        t2m_c = t2m_k - 273.15
        tmin_stack = t2m_c if tmin_stack is None else np.minimum(tmin_stack[: t2m_c.shape[0]], t2m_c[: tmin_stack.shape[0]])
    for thr in FROST_THRESHOLDS_C:
        prob_pct = np.mean(tmin_stack <= thr, axis=0) * 100.0
        save_single_prob_map(
            cfg, lons, lats, prob_pct,
            f"mappa_prob_gelo_singola_{area_tag}_48h_{thr}C.png",
            f"https://progettoscienze.com  |  {cfg['area_title']}\nGelo T2m ≤ {thr} °C entro +{FXX}h (fino {valid_str}) · Run {run_str} UTC",
            f"Probabilità ensemble (% su {tmin_stack.shape[0]} membri)",
        )

    lons, lats, tot_prec = load_eps_field(model, run_dt, "tot_prec", FXX, lon_min, lon_max, lat_min, lat_max)
    tot_prec = np.clip(tot_prec, 0.0, None)
    for thr in PREC_THRESHOLDS_MM:
        prob_pct = np.mean(tot_prec >= thr, axis=0) * 100.0
        save_single_prob_map(
            cfg, lons, lats, prob_pct,
            f"mappa_prob_pioggia_singola_{area_tag}_48h_{thr}mm.png",
            f"https://progettoscienze.com  |  {cfg['area_title']}\nPioggia ≥ {thr} mm in 0–{FXX}h (fino {valid_str}) · Run {run_str} UTC",
            f"Probabilità ensemble (% su {tot_prec.shape[0]} membri)",
        )

    vmax_stack = None
    for step in GUST_STEPS:
        lons, lats, vmax_ms = load_eps_field(model, run_dt, "vmax_10m", step, lon_min, lon_max, lat_min, lat_max)
        vmax_kmh = np.clip(vmax_ms * 3.6, 0.0, None)
        vmax_stack = vmax_kmh if vmax_stack is None else np.maximum(vmax_stack[: vmax_kmh.shape[0]], vmax_kmh[: vmax_stack.shape[0]])
    for thr in GUST_THRESHOLDS_KMH:
        prob_pct = np.mean(vmax_stack >= thr, axis=0) * 100.0
        save_single_prob_map(
            cfg, lons, lats, prob_pct,
            f"mappa_prob_raffiche_singola_{area_tag}_48h_{thr}kmh.png",
            f"https://progettoscienze.com  |  {cfg['area_title']}\nRaffiche ≥ {thr} km/h entro +{FXX}h (fino {valid_str}) · Run {run_str} UTC",
            f"Probabilità ensemble (% su {vmax_stack.shape[0]} membri)",
        )

for cfg in CONFIGS:
    export_extra_single_maps(cfg)

TEMP_HOURS = list(range(1, FXX + 1))
TEMP_LEVELS = [
    ("suolo", "Suolo (T 2m)", None),
    ("950hpa", "950 hPa", 950),
    ("850hpa", "850 hPa", 850),
    ("500hpa", "500 hPa", 500),
]

ISO_COLORS_LOW = {
    50: "#881337",   # bordeaux scurissimo (+50 °C)
    40: "#be123c",   # cremisi intenso (+40 °C)
    30: "#ff00ff",
    20: "#dc2626",
    10: "#eab308",
    0: "#16a34a",
    -10: "#38bdf8",
    -20: "#1d4ed8",
    -30: "#7e22ce",
}
ISO_COLORS_500 = {
    **ISO_COLORS_LOW,
    -40: "#581c87",
    -50: "#311042",
}
PRESSURE_DIR_CACHE = {}
PRESSURE_LOGGED = set()

def _find_pressure_step_urls(model, run_dir, hpa, step_h):
    step_names = {
        f"PT{step_h:03d}H00M.grib2",
        f"PT{step_h:02d}H00M.grib2",
        f"PT{step_h:03d}H.grib2",
    }
    cache_key = (model, run_dir, hpa)
    if cache_key in PRESSURE_DIR_CACHE:
        base_dirs, fmt_template = PRESSURE_DIR_CACHE[cache_key]
        cur_step = f"PT{step_h:03d}H00M.grib2" if "00M" in fmt_template else fmt_template
        return [f"{d}/{cur_step}" for d in base_dirs]

    p_root = f"{BASE_DWD}/v1/m/{model}/p"
    all_params, _ = list_entries(f"{p_root}/", HEADERS)
    t_params = [
        p for p in all_params
        if p.upper() in ("T", "T_PL", "TEMP") or (p.upper().startswith("T_") and "2M" not in p.upper() and "SO" not in p.upper() and "MAX" not in p.upper() and "MIN" not in p.upper() and "SNOW" not in p.upper())
    ]
    if "T" in all_params and "T" not in t_params:
        t_params.insert(0, "T")

    pat_hpa = re.compile(rf"(?<!\d)({hpa}00|{hpa})(?!\d)")
    matched_dirs = {}
    generic_dirs = {}
    first_sample = None

    for param in t_params:
        r_root = f"{p_root}/{param}/r"
        r_dirs, _ = list_entries(f"{r_root}/", HEADERS)
        cand_runs = [run_dir] if run_dir in r_dirs else []
        cand_runs += [rd for rd in sorted(r_dirs, reverse=True)[:3] if rd not in cand_runs]
        for rd in cand_runs:
            r_base = f"{r_root}/{rd}"
            queue = [(r_base, 0)]
            visited = set()
            while queue:
                cur, depth = queue.pop(0)
                if cur in visited or depth > 7:
                    continue
                visited.add(cur)
                dirs, files = list_entries(f"{cur}/", HEADERS)
                gfiles = [f for f in files if f.endswith(".grib2") or f.endswith(".grib2.bz2")]
                if gfiles:
                    if first_sample is None:
                        first_sample = f"{cur}/{gfiles[0]}"
                    step_hit = next((f for f in gfiles if f in step_names), gfiles[0])
                    rel = cur[len(r_base):]
                    if pat_hpa.search(rel) or pat_hpa.search(step_hit):
                        matched_dirs[cur] = step_hit
                    else:
                        generic_dirs[cur] = step_hit
                    continue
                for d in sorted(dirs):
                    queue.append((f"{cur}/{d}", depth + 1))
            if matched_dirs or generic_dirs:
                break
        if matched_dirs or generic_dirs:
            break

    if (model, run_dir) not in PRESSURE_LOGGED:
        PRESSURE_LOGGED.add((model, run_dir))
        print(f"[{model}] Parametri T={t_params} | Primo file reale: {first_sample}")

    chosen = matched_dirs if matched_dirs else generic_dirs
    if chosen:
        sample_step = next(iter(chosen.values()))
        fmt_step = f"PT{step_h:03d}H00M.grib2" if "00M" in sample_step else sample_step
        dirs_sorted = sorted(chosen.keys())
        PRESSURE_DIR_CACHE[cache_key] = (dirs_sorted, fmt_step)
        print(f"[{model}] {hpa} hPa: {len(dirs_sorted)} cartelle -> {dirs_sorted[0]}/{fmt_step}")
        return [f"{d}/{fmt_step}" for d in dirs_sorted]

    return []

def _load_temp_mean_c(model, run_dt, hpa, step_h, lon_min, lon_max, lat_min, lat_max):
    if hpa is None:
        lons, lats, stack_k = load_eps_field(
            model, run_dt, "t_2m", step_h, lon_min, lon_max, lat_min, lat_max
        )
        return lons, lats, np.mean(stack_k - 273.15, axis=0)

    run_key = run_dt.strftime("%Y%m%d%H")
    run_dir, _ = FILE_INDEX[(model, run_key)]
    urls = _find_pressure_step_urls(model, run_dir, hpa, step_h)
    if not urls:
        return None, None, None
    with ThreadPoolExecutor(max_workers=4) as ex:
                results = list(
            ex.map(lambda u: _download_one_member(u, lon_min, lon_max, lat_min, lat_max, target_hpa=hpa), urls)
        )
    lons, lats = results[0][0], results[0][1]
    stack_k = np.stack([item[2] for item in results], axis=0)
    return lons, lats, np.mean(stack_k - 273.15, axis=0)

def export_hourly_temp_maps(cfg):
    lon_min, lon_max, lat_min, lat_max = cfg["extent"]
    model = cfg["model"]
    area_tag = "icond2_nord" if "d2" in model else "iconeu_centrosud"
    run_dt = find_latest_run(model, FXX)
    run_str = run_dt.strftime("%Y-%m-%d %H:00")
    stroke_lbl = [path_effects.withStroke(linewidth=1.8, foreground="white")]

    for lvl_tag, lvl_label, hpa in TEMP_LEVELS:
        key_map = ISO_COLORS_500 if hpa == 500 else ISO_COLORS_LOW
        vmin, vmax = (-52, -4) if hpa == 500 else (-28, 50)
        for step_h in TEMP_HOURS:
            try:
                lons, lats, temp_c = _load_temp_mean_c(
                    model, run_dt, hpa, step_h, lon_min, lon_max, lat_min, lat_max
                )
            except Exception as exc:
                print(f"[{model}] Salto {lvl_tag} +{step_h}h: {exc}")
                continue
            if temp_c is None:
                continue

            valid_str = (run_dt + datetime.timedelta(hours=step_h)).strftime("%d/%m %H UTC")
            out_file = f"mappa_temp_oraria_{area_tag}_{lvl_tag}_{step_h:02d}h.png"

            fig_t = plt.figure(figsize=(8.6, 6.4), dpi=120, facecolor="#ffffff")
            ax_t = plt.axes(projection=ccrs.PlateCarree())
            ax_t.set_facecolor("#ffffff")
            ax_t.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())
            ax_t.add_feature(cfeature.LAND, facecolor="#f4f4f0", zorder=1)
            ax_t.add_feature(cfeature.OCEAN, facecolor="#eef6fc", zorder=1)
            ax_t.add_feature(cfeature.LAKES, facecolor="#dcebf7", edgecolor="#64748b", linewidth=0.35, zorder=2)
            ax_t.add_feature(cfeature.COASTLINE, linewidth=0.75, edgecolor="#334155", zorder=5)
            ax_t.add_feature(cfeature.BORDERS, linewidth=0.65, edgecolor="#475569", zorder=5)
            ax_t.add_feature(
                cfeature.STATES.with_scale("10m"),
                linewidth=0.3,
                edgecolor="#94a3b8",
                linestyle=":",
                zorder=4,
            )

            cf_t = ax_t.contourf(
                lons, lats, temp_c,
                levels=np.arange(vmin, vmax + 2, 2),
                cmap="RdYlBu_r",
                alpha=0.68,
                extend="both",
                zorder=2,
            )
            minor_lv = [lv for lv in range(vmin, vmax + 1, 2) if lv not in key_map]
            cs_m = ax_t.contour(
                lons, lats, temp_c,
                levels=minor_lv,
                colors="#475569",
                linestyles="dashed",
                linewidths=0.55,
                alpha=0.65,
                zorder=3,
            )
            ax_t.clabel(cs_m, inline=True, fontsize=6.0, fmt="%d°", colors="#475569")

            dmin, dmax = float(np.nanmin(temp_c)), float(np.nanmax(temp_c))
            major_lv = [lv for lv in sorted(key_map.keys()) if dmin <= lv <= dmax]
            if major_lv:
                cs_k = ax_t.contour(
                    lons, lats, temp_c,
                    levels=major_lv,
                    colors=[key_map[lv] for lv in major_lv],
                    linestyles="solid",
                    linewidths=2.1,
                    zorder=4,
                )
                for lbl_k in ax_t.clabel(cs_k, inline=True, fontsize=7.8, fmt="%d°"):
                    lbl_k.set_fontweight("bold")
                    lbl_k.set_path_effects(stroke_lbl)

            for nome, lo, la in cfg["cities"]:
                ax_t.plot(lo, la, "o", color="#0f172a", markersize=2.6, zorder=7)
                lbl_c = ax_t.text(lo + 0.08, la + 0.05, nome, fontsize=6.4, fontweight="bold", color="#0f172a", zorder=8)
                lbl_c.set_path_effects(stroke_lbl)

            cbar_t = fig_t.colorbar(cf_t, ax=ax_t, orientation="horizontal", pad=0.04, aspect=36, shrink=0.82)
            cbar_t.set_label(f"Temperatura media ensemble {lvl_label} (°C)", fontsize=9, fontweight="bold")
            ax_t.set_title(
                f"https://progettoscienze.com  |  {cfg['area_title']}\n"
                f"Temperatura {lvl_label} · +{step_h:02d}h (valida {valid_str}) · Run {run_str} UTC",
                fontsize=10.2, fontweight="bold", pad=10,
            )
            fig_t.savefig(out_file, bbox_inches="tight", facecolor="#ffffff", pil_kwargs={"compress_level": 6})
            plt.close(fig_t)
        print(f"[{model}] Salvate mappe orarie temperatura: {lvl_tag} (1h–{FXX}h)")

for cfg in CONFIGS:
    export_hourly_temp_maps(cfg)


