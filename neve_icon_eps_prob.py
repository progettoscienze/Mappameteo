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

def _read_grib_values(path):
    import eccodes
    with open(path, "rb") as f:
        gid = eccodes.codes_grib_new_from_file(f)
        if gid is None:
            raise RuntimeError(f"Messaggio GRIB vuoto in {path}")
        try:
            vals = eccodes.codes_get_values(gid).astype(np.float32)
            try:
                uuid_hex = eccodes.codes_get_string(gid, "uuidOfHGrid")
            except Exception:
                uuid_hex = ""
        finally:
            eccodes.codes_release(gid)
    vals = np.where((vals > 1e19) | np.isnan(vals), 0.0, vals)
    return vals, uuid_hex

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

def _resolve_unstructured_coords(model, expected_n, uuid_hex):
    key = (model, expected_n)
    if key in GRID_CACHE:
        return GRID_CACHE[key]

    host = "https://" + "opendata.dwd.de"
    # 1. Percorsi diretti noti per le griglie ICON-D2 (0047_R19B07_L) e ICON-EU (0037_R03B07_N02)
    direct_names = (
        [
            "icon_grid_0047_R19B07_L.nc.bz2",
            "icon_grid_0047_R19B07_L.nc",
            "icon_grid_0047_R19B07_L.tar.bz2",
        ]
        if "d2" in model
        else [
            "icon_grid_0037_R03B07_N02.nc.bz2",
            "icon_grid_0037_R03B07_N02.nc",
            "icon_grid_0037_R03B07_N02.tar.bz2",
        ]
    )
    direct_bases = [
        f"{host}/weather/lib/cdo",
        f"{host}/weather/nwp/v1/g",
        f"{host}/weather/nwp/v1/grids",
        f"{host}/weather/nwp/v1/m/{model}/g",
    ]
    if uuid_hex:
        direct_bases.insert(0, f"{host}/weather/nwp/v1/g/{uuid_hex}")

    for base in direct_bases:
        for fname in direct_names:
            url = f"{base}/{fname}"
            try:
                r = requests.get(url, headers=HEADERS, timeout=45)
                if r.status_code == 200:
                    res = _extract_clon_clat_from_any_bytes(r.content, fname.lower(), expected_n)
                    if isinstance(res, tuple):
                        GRID_CACHE[key] = res
                        print(f"[{model}] Griglia trovata: {url} ({expected_n} punti)")
                        return res
            except Exception:
                continue

    # 2. Scansione dell'indice /weather/nwp/v1/ per trovare dove DWD pubblica le griglie o CLON/CLAT
    v1_dirs, v1_files = list_entries(f"{host}/weather/nwp/v1/", HEADERS)
    m_dirs, m_files = list_entries(f"{host}/weather/nwp/v1/m/{model}/", HEADERS)
    p_dirs, _ = list_entries(f"{host}/weather/nwp/v1/m/{model}/p/", HEADERS)
    coord_params = [p for p in p_dirs if any(k in p.upper() for k in ("LON", "LAT", "GRID", "HHL"))]
    print(f"[{model}] v1 dirs={v1_dirs} files={v1_files[:5]}")
    print(f"[{model}] model dirs={m_dirs} files={m_files[:5]} coord_params={coord_params}")

    raise RuntimeError(
        f"Griglia non trovata per {model} ({expected_n} punti, uuid={uuid_hex})"
    )

def _download_one_member(url, lon_min, lon_max, lat_min, lat_max):
    from scipy.interpolate import griddata
    model = "icon-d2-eps" if "icon-d2-eps" in url else "icon-eu-eps"
    r = requests.get(url, headers=HEADERS, timeout=45)
    r.raise_for_status()
    raw_grib = bz2.decompress(r.content) if url.lower().endswith(".bz2") else r.content
    fd, path = tempfile.mkstemp(suffix=".grib2", dir=TMP_DIR)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(raw_grib)
        vals_pt, uuid_hex = _read_grib_values(path)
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

for cfg in CONFIGS:
    build_eps_panel(cfg)

