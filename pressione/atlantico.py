from dati_meteo import render_map

CONFIG = {
    "title": "Europa e Nord Atlantico — Pressione al suolo (hPa) e vento (kt)",
    "output": "europa_atlantico.png",
    "projection": "lambert",
    "extent": [-65, 45, 24, 72],
    "data_lat": (18, 78),
    "data_lon": (-75, 55),
    "tile_step": 25,
    "grid_res": 0.45,
    "isobar_step": 4,
    "major_step": 8,
    "smooth_sigma": 2.2,
    "extrema_window": 15,
    "min_prominence": 2.5,
    "barb_spacing_deg": 4.5,
    "barb_length": 5.0,
    "label_lat_offset": 0.7,
    "label_val_offset": 1.1,
}

if __name__ == "__main__":
    render_map(CONFIG)
