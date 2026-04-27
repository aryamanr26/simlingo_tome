#!/usr/bin/env python3
"""Build the ChauffeurNet / BEV HDF5 cache for whatever map is already loaded in CARLA.

DataAgent expects:
  team_code/birds_eye_view/maps_2ppm_cv/<last segment of get_map().name>.h5
Example: world name McityMap/McityMap_Main -> McityMap_Main.h5

Prereq: CARLA running with the target map (e.g. Mcity loaded), same port as the smoke test.

Pixels/m must match config.pixels_per_meter_collection (2.0 in team_code/config.py).

Usage (from repo root, simlingo env, CARLA Python API on PYTHONPATH):
  python scripts/generate_bev_h5_current_world.py --port 2000
"""

import argparse
import sys
from pathlib import Path

import carla
import h5py
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "team_code"))

from birds_eye_view.birdview_map_opencv import MapImage  # noqa: E402
from birds_eye_view.traffic_light import TrafficLightHandler  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Generate BEV .h5 for the current CARLA map.")
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "team_code" / "birds_eye_view" / "maps_2ppm_cv",
        help="Directory for <MapName>.h5 (default: team_code/.../maps_2ppm_cv)",
    )
    parser.add_argument(
        "--pixels-per-meter",
        type=float,
        default=2.0,
        help="Must match DataAgent / config pixels_per_meter_collection (default 2.0).",
    )
    args = parser.parse_args()

    client = carla.Client(args.host, args.port)
    client.set_timeout(60.0)
    world = client.get_world()
    carla_map = world.get_map()
    map_key = carla_map.name.split("/")[-1]
    out_path = args.output_dir / (map_key + ".h5")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    if out_path.exists():
        with h5py.File(out_path, "r") as hf:
            existing = float(hf.attrs["pixels_per_meter"])
        if np.isclose(existing, args.pixels_per_meter):
            print(f"Already exists with matching pixels_per_meter: {out_path}")
            return 0
        print(f"Overwriting {out_path} (was p/m={existing}, now {args.pixels_per_meter}).")

    print(f"Map: {carla_map.name} -> {out_path.name}")
    TrafficLightHandler.reset(world)
    print("Rendering map raster (may take a few minutes on large maps)...")
    dict_masks = MapImage.draw_map_image(carla_map, args.pixels_per_meter)

    with h5py.File(out_path, "w") as hf:
        hf.attrs["pixels_per_meter"] = args.pixels_per_meter
        hf.attrs["world_offset_in_meters"] = dict_masks["world_offset"]
        hf.attrs["width_in_meters"] = dict_masks["width_in_meters"]
        hf.attrs["width_in_pixels"] = dict_masks["width_in_pixels"]
        for key, compr in [
            ("road", 9),
            ("shoulder", 9),
            ("parking", 9),
            ("sidewalk", 9),
            ("stopline", 9),
            ("lane_marking_all", 9),
            ("lane_marking_yellow_broken", 9),
            ("lane_marking_yellow_solid", 9),
            ("lane_marking_white_broken", 9),
            ("lane_marking_white_solid", 9),
        ]:
            hf.create_dataset(key, data=dict_masks[key], compression="gzip", compression_opts=compr)

    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
