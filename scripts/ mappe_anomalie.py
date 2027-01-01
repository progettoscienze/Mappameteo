from pathlib import Path
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm
from scipy.interpolate import Rbf

ARCHIVE_CSV = Path("archivio/estremi_giornalieri.csv")
CLIM_CSV = Path("archivio/climatologia_1991_2020.csv")
OUT_DIR = Path("output/anomalie")
OUT_DIR.mkdir(parents=True, exist_ok=True)

AREAS = {
    "italia": ([6.0, 19.0, 36.2, 47.4], "Italia", 0.95, 0.12),
    "europa": ([-11.0, 42.0, 35.0, 64.0], "Europa", 3.2, 0.35),
}

LEVELS = np.arange(-12, 13, 1)
CONTOUR_LEVELS = np.arange(-12, 13, 2)


def interpolate_field(
    sub: pd.DataFrame, extent: list[float], grid_step: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    gx = np.arange(extent[0] - 1.5, extent[1] + 1.5 + grid_step, grid_step)
    gy = np.arange(extent[2] - 1.5, extent[3] + 1.5 + grid_step, grid_step)
    grid_lon, grid_lat = np.meshgrid(gx, gy)

    # Media eventuali stazioni con coordinate identiche prima dell'interpolazione
    pts = sub.groupby(["lon", "lat"], as_index=False)["anom"].mean()
    rbf = Rbf(
        pts["lon"].to_numpy(),
        pts["lat"].to_numpy(),
        pts["anom"].to_numpy(),
        function="multiquadric",
        smooth=0.8,
    )
    field = np.clip(rbf(grid_lon, grid_lat), -12.0, 12.0)
    return grid_lon, grid_lat, field


def plot_anomaly(
    df: pd.DataFrame,
    extent: list[float],
    title: str,
    out_path: Path,
    min_label_deg: float,
    grid_step: float,
) -> None:
    fig = plt.figure(figsize=(9.2, 8.6), dpi=160)
    ax = plt.axes(projection=ccrs.PlateCarree())
    ax.set_extent(extent, crs=ccrs.PlateCarree())
    ax.set_facecolor("#f8fafc")

    # Usa anche le stazioni subito fuori bordo per evitare distorsioni ai margini
    buf = df[
        (df["lon"] >= extent[0] - 3.0)
        & (df["lon"] <= extent[1] + 3.0)
        & (df["lat"] >= extent[2] - 3.0)
        & (df["lat"] <= extent[3] + 3.0)
    ].dropna(subset=["lon", "lat", "anom"])

    inside = df[
        (df["lon"] >= extent[0])
        & (df["lon"] <= extent[1])
        & (df["lat"] >= extent[2])
        & (df["lat"] <= extent[3])
    ].dropna(subset=["lon", "lat", "anom"]).copy()

    cmap = plt.get_cmap("bwr")
    norm = BoundaryNorm(LEVELS, ncolors=cmap.N, extend="both")

    cf = None
    if len(buf) >= 6:
        glon, glat, field = interpolate_field(buf, extent, grid_step)
        cf = ax.contourf(
            glon,
            glat,
            field,
            levels=LEVELS,
            cmap=cmap,
            norm=norm,
            extend="both",
            alpha=0.88,
            zorder=1,
            transform=ccrs.PlateCarree(),
        )
        cs = ax.contour(
            glon,
            glat,
            field,
            levels=CONTOUR_LEVELS,
            colors="#1e293b",
            linewidths=1.15,
            zorder=2,
            transform=ccrs.PlateCarree(),
        )
        ax.clabel(cs, fmt="%d", fontsize=8.5, inline=True, inline_spacing=3)

    ax.add_feature(cfeature.COASTLINE, linewidth=0.75, edgecolor="#0f172a", zorder=3)
    ax.add_feature(cfeature.BORDERS, linewidth=0.5, edgecolor="#334155", zorder=3)

    if not inside.empty:
        # Priorità ai valori più marcati per evitare sovrapposizioni tra etichette
        inside = inside.reindex(inside["anom"].abs().sort_values(ascending=False).index)
        placed: list[tuple[float, float]] = []
        for _, r in inside.iterrows():
            lat, lon = float(r["lat"]), float(r["lon"])
            if all(np.hypot(lat - plat, lon - plon) >= min_label_deg for plat, plon in placed):
                placed.append((lat, lon))
                val = float(r["anom"])
                label_txt = "0.0°" if abs(val) < 0.05 else f"{val:+.1f}°"
                ax.text(
                    lon,
                    lat,
                    label_txt,
                    fontsize=6.4,
                    fontweight="bold",
                    ha="center",
                    va="center",
                    color="#0f172a",
                    bbox=dict(
                        boxstyle="round,pad=0.14",
                        fc="white",
                        ec="#64748b",
                        lw=0.35,
                        alpha=0.84,
                    ),
                    zorder=5,
                    transform=ccrs.PlateCarree(),
                )

    watermark = "https://" + ".".join(["progettoscienze", "com"])
    ax.text(
        0.985,
        0.02,
        f"© {watermark}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9,
        color="#334155",
        bbox=dict(boxstyle="square,pad=0.22", fc="white", ec="none", alpha=0.82),
        zorder=6,
    )

    if cf is not None:
        cbar = fig.colorbar(
            cf,
            ax=ax,
            orientation="horizontal",
            fraction=0.048,
            pad=0.035,
            aspect=34,
            ticks=range(-12, 13, 2),
        )
        cbar.set_label("Anomalia termica (°C rispetto a 1991–2020)", fontsize=10)
        cbar.ax.tick_params(labelsize=9)

    ax.set_title(title, fontsize=12.5, fontweight="bold", pad=10)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    obs = pd.read_csv(ARCHIVE_CSV, dtype={"id_stazione": str})
    clim = pd.read_csv(CLIM_CSV, dtype={"id_stazione": str})

    obs["dt"] = pd.to_datetime(obs["data"])
    obs["doy"] = obs["dt"].dt.dayofyear
    obs["tmean"] = (obs["tmin_c"] + obs["tmax_c"]) / 2.0

    merged = obs.merge(clim, on=["id_stazione", "doy"], how="inner")
    merged["anom"] = merged["tmean"] - merged["tmean_clim"]
    if merged.empty:
        return

    ref_date = merged["dt"].max()
    periods = {
     "daily": (
         merged["dt"] == ref_date,
         f"Anomalia Giornaliera ({ref_date.date()})",
     ),
     "weekly": (
         merged["dt"] >= ref_date - pd.Timedelta(days=6),
         f"Anomalia Ultimi 7 Giorni (al {ref_date.date()})",
     ),
     "monthly": (
         merged["dt"] >= ref_date - pd.Timedelta(days=29),
         f"Anomalia Ultimi 30 Giorni (al {ref_date.date()})",
     ),
     "annual": (
         merged["dt"].dt.year == ref_date.year,
         f"Anomalia Annuale ({ref_date.year})",
     ),
 }

     for key, (mask, label) in periods.items():
     agg = (
         merged[mask]
         .groupby("id_stazione", as_index=False)
         .agg({"lat": "last", "lon": "last", "anom": "mean"})
     )
     for area_key, (extent, area_label, min_deg, step) in AREAS.items():
         plot_anomaly(
             agg,
             extent,
             f"{area_label} — {label}",
             OUT_DIR / f"{area_key}_{key}.png",
             min_deg,
             step,
         )

 (OUT_DIR / "manifest.json").write_text(
     f'{{"updated": "{ref_date.date()}"}}\n',
     encoding="utf-8",
 )

    for key, (mask, label) in periods.items():
        agg = (
            merged[mask]
            .groupby("id_stazione", as_index=False)
            .agg({"lat": "last", "lon": "last", "anom": "mean"})
        )
    for area_key, (extent, area_label, min_deg, step) in AREAS.items():
            plot_anomaly(
                agg,
                extent,
                f"{area_label} — {label}",
                OUT_DIR / f"{area_key}_anomalia_{key}.png",
                min_deg,
                step,
            )


    if __name__ == "__main__":
    main()


