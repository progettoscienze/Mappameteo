from dati_meteo import render_map

CONFIG = {
    "title": "Emisfero Nord (0-90 N) — Pressione al suolo (hPa) e vento (kt)",
    "output": "emisfero_nord.png",
    "projection": "north_polar",
    "extent": [-180, 180, 0, 90],
    "data_lat": (0, 90),
    "data_lon": (-180, 180),
    "tile_step": 60,
    "grid_res": 1.25,
    "isobar_step": 4,
    "major_step": 8,
    "smooth_sigma": 2.4,
    "extrema_window": 17,
    "min_prominence": 3.0,
    "barb_spacing_deg": 10.0,
    "barb_length": 4.4,
    "label_lat_offset": 0.9,
    "label_val_offset": 1.3,
}

if __name__ == "__main__":
    render_map(CONFIG)
