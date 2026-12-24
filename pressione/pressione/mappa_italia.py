from dati_meteo import render_map

CONFIG = {
    "title": "Italia — Pressione al suolo (hPa) e vento (kt)",
    "output": "italia.png",
    "projection": "plate_carree",
    "extent": [5.5, 19.5, 35.5, 47.8],
    "data_lat": (32, 51),
    "data_lon": (1, 24),
    "tile_step": 12,
    "grid_res": 0.12,
    "isobar_step": 2,
    "major_step": 4,
    "smooth_sigma": 2.6,
    "extrema_window": 17,
    "min_prominence": 1.8,
    "barb_spacing_deg": 1.4,
    "barb_length": 5.8,
    "label_lat_offset": 0.25,
    "label_val_offset": 0.35,
}

if __name__ == "__main__":
    render_map(CONFIG)

