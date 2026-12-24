def find_pressure_centers(glon, glat, field, cfg: dict):
    win = cfg["extrema_window"]
    extent_lon_min, extent_lon_max, extent_lat_min, extent_lat_max = cfg["extent"]

    local_max = (field == maximum_filter(field, size=win)) & (
        field - gaussian_filter(field, sigma=win * 0.6) >= cfg["min_prominence"]
    )
    local_min = (field == minimum_filter(field, size=win)) & (
        gaussian_filter(field, sigma=win * 0.6) - field >= cfg["min_prominence"]
    )

    centers = []
    for label, mask, color in (("H", local_max, "#b91c1c"), ("L", local_min, "#1d4ed8")):
        rows, cols = np.where(mask)
        for r, c in zip(rows, cols):
            lon = float(glon[r, c])
            lat = float(glat[r, c])
            if lon > 180.0:
                continue
            if not (extent_lon_min <= lon <= extent_lon_max and extent_lat_min <= lat <= extent_lat_max):
                continue
            if lat > extent_lat_max - 1.5 or lat < extent_lat_min + 1.5:
                continue
            centers.append((label, lon, lat, float(field[r, c]), color))
    return centers


def thin_wind_stations(obs: list[dict], cfg: dict):
    priority = {"SYNOP": 0, "BUOY": 1, "SHIP": 2, "METAR": 3}
    extent_lon_min, extent_lon_max, extent_lat_min, extent_lat_max = cfg["extent"]
    spacing = cfg["barb_spacing_deg"]

    candidates = [
        o
        for o in obs
        if o.get("wdir") is not None
        and o.get("wspd") is not None
        and o["wspd"] >= 2.0
        and extent_lon_min <= o["lon"] <= extent_lon_max
        and extent_lat_min <= o["lat"] <= extent_lat_max
    ]
    candidates.sort(key=lambda o: (priority.get(o["source"], 9), -o["wspd"]))

    occupied: set[tuple[int, int]] = set()
    lons, lats, u_vals, v_vals = [], [], [], []
    for st in candidates:
        cos_lat = max(np.cos(np.deg2rad(st["lat"])), 0.25)
        lon_step = spacing / cos_lat
        cell = (int(np.floor(st["lat"] / spacing)), int(np.floor(st["lon"] / lon_step)))
        if cell in occupied:
            continue
        occupied.add(cell)

        rad = np.deg2rad(st["wdir"])
        lons.append(st["lon"])
        lats.append(st["lat"])
        u_vals.append(-st["wspd"] * np.sin(rad))
        v_vals.append(-st["wspd"] * np.cos(rad))

    return np.array(lons), np.array(lats), np.array(u_vals), np.array(v_vals)


def render_map(cfg: dict) -> None:
    obs, counts = collect_observations(cfg)
    if len(obs) < 15:
        raise RuntimeError(f"[{cfg['output']}] Osservazioni insufficienti ({len(obs)})")

    glon, glat, mslp = interpolate_pressure(obs, cfg)
    centers = find_pressure_centers(glon, glat, mslp, cfg)

    proj = build_projection(cfg["projection"])
    fig = plt.figure(figsize=(11, 9.5), dpi=160)
    ax = fig.add_subplot(1, 1, 1, projection=proj)

    if cfg["projection"] == "north_polar":
        ax.set_extent([-179.99, 179.99, 0, 90], crs=ccrs.PlateCarree())
        set_circular_boundary(ax)
    else:
        ax.set_extent(cfg["extent"], crs=ccrs.PlateCarree())

    fill_levels = np.arange(960, 1052, 4)
    cf = ax.contourf(
        glon,
        glat,
        mslp,
        levels=fill_levels,
        cmap="RdYlBu_r",
        alpha=0.35,
        extend="both",
        transform=ccrs.PlateCarree(),
        zorder=1,
    )

    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#f8fafc", alpha=0.55, zorder=0)
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#e0f2fe", alpha=0.45, zorder=0)
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.8, edgecolor="#1e293b", zorder=2)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.5, edgecolor="#475569", zorder=2)

    is_polar = cfg["projection"] == "north_polar"
    gl = ax.gridlines(
        draw_labels=(not is_polar),
        linewidth=0.4,
        color="#64748b",
        alpha=0.45,
        linestyle="--",
        zorder=2,
    )
    if not is_polar:
        gl.top_labels = False
        gl.right_labels = False
        gl.xlabel_style = {"size": 8, "color": "#475569"}
        gl.ylabel_style = {"size": 8, "color": "#475569"}

    ax.scatter(
        [o["lon"] for o in obs],
        [o["lat"] for o in obs],
        s=2.0 if is_polar else 4.0,
        c="#0f172a",
        alpha=0.22,
        transform=ccrs.PlateCarree(),
        zorder=2,
    )

    p_step = cfg["isobar_step"]
    major_step = cfg["major_step"]
    p_min = int(np.floor(np.nanmin(mslp) / p_step) * p_step)
    p_max = int(np.ceil(np.nanmax(mslp) / p_step) * p_step)
    all_levels = np.arange(p_min, p_max + p_step, p_step)
    major_levels = [lvl for lvl in all_levels if lvl % major_step == 0]
    minor_levels = [lvl for lvl in all_levels if lvl % major_step != 0]

    if minor_levels:
        ax.contour(
            glon,
            glat,
            mslp,
            levels=minor_levels,
            colors="#334155",
            linewidths=0.65,
            transform=ccrs.PlateCarree(),
            zorder=3,
        )

    major_cs = ax.contour(
        glon,
        glat,
        mslp,
        levels=major_levels,
        colors="#0f172a",
        linewidths=1.25,
        transform=ccrs.PlateCarree(),
        zorder=4,
    )
    ax.clabel(major_cs, fmt="%d", fontsize=8, inline=True, inline_spacing=4)

    blon, blat, bu, bv = thin_wind_stations(obs, cfg)
    if len(blon) > 0:
        ax.barbs(
            blon,
            blat,
            bu,
            bv,
            length=cfg["barb_length"],
            linewidth=0.65,
            barbcolor="#0f172a",
            flagcolor="#0f172a",
            sizes={"emptybarb": 0.08, "spacing": 0.16, "height": 0.45},
            transform=ccrs.PlateCarree(),
            zorder=5,
        )

    for label, lon, lat, pressure, color in centers:
        ax.text(
            lon,
            lat + cfg["label_lat_offset"],
            label,
            color=color,
            fontsize=15,
            fontweight="bold",
            ha="center",
            va="center",
            bbox={
                "boxstyle": "circle,pad=0.15",
                "facecolor": "white",
                "alpha": 0.88,
                "edgecolor": color,
                "linewidth": 1.0,
            },
            transform=ccrs.PlateCarree(),
            zorder=6,
        )
        ax.text(
            lon,
            lat - cfg["label_val_offset"],
            f"{pressure:.0f} hPa",
            color=color,
            fontsize=8.5,
            fontweight="bold",
            ha="center",
            va="center",
            bbox={
                "boxstyle": "round,pad=0.18",
                "facecolor": "white",
                "alpha": 0.9,
                "edgecolor": "none",
            },
            transform=ccrs.PlateCarree(),
            zorder=6,
        )

    cbar = fig.colorbar(cf, ax=ax, orientation="horizontal", pad=0.04, fraction=0.035, aspect=35)
    cbar.set_label(
        "Pressione al livello del mare (hPa) — Barbe vento in nodi (mezza = 5 kt, intera = 10 kt, bandierina = 50 kt)",
        fontsize=8.5,
        color="#334155",
    )
    cbar.ax.tick_params(labelsize=8)

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    subtitle = (
        f"Aggiornamento: {now_utc} | SYNOP: {counts['SYNOP']} · "
        f"METAR: {counts['METAR']} · Boe: {counts['BUOY']} · Navi: {counts['SHIP']}"
    )
    ax.set_title(f"{cfg['title']}\n{subtitle}", fontsize=11.5, fontweight="bold", pad=12)

    target = OUT_DIR / cfg["output"]
    tmp = OUT_DIR / f".{cfg['output']}.tmp.png"
    fig.savefig(tmp, bbox_inches="tight")
    plt.close(fig)
    os.replace(tmp, target)
    print(f"Salvata {target} | {counts} | {len(blon)} barbe | {len(centers)} centri H/L")


    if cfg["projection"] == "north_polar":
        smooth, grid_lon_cyc = add_cyclic_point(smooth, coord=grid_lon)
        glon, glat = np.meshgrid(grid_lon_cyc, grid_lat)

    return glon, glat, smooth


def find_pressure_centers(glon, glat, field, cfg: dict):
    win = cfg["extrema_window"]
    extent_lon_min, extent_lon_max, extent_lat_min, extent_lat_max = cfg["extent"]





