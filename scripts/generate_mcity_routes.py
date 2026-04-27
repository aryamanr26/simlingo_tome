#!/usr/bin/env python3
"""
Auto-generate short training/validation route XMLs on the Mcity digital-twin map.

Connects to a running CARLA instance that already has McityMap loaded, samples
random origin/destination pairs from the map's spawn points, traces drivable
routes with GlobalRoutePlanner, densifies them, and writes leaderboard-compatible
XML files with an empty <scenarios/> block (PDM-Lite free driving only).

Output layout (intentional, to satisfy Simlingo's training-time glob
    `{data_path}/data/simlingo/*/*/*/Town*`
after the collector writes per-route folders named like `Town_McityMap_Rep0_0`):

    data/simlingo/mcity/McityMap/routes_training/mcity_route_XXXX.xml
    data/simlingo/mcity/McityMap/routes_validation/mcity_route_XXXX.xml

Typical usage (requires an already-loaded McityMap server):

    CARLA_HOST=localhost CARLA_PORT=2000 \
        python scripts/generate_mcity_routes.py --num-routes 200

Env vars:
    CARLA_HOST (default localhost)
    CARLA_PORT (default 2000)
"""

import argparse
import json
import math
import os
import random
import xml.etree.ElementTree as ET
from pathlib import Path

import carla
from agents.navigation.global_route_planner import GlobalRoutePlanner


def indent_xml(elem, level=0, spaces=3):
    """Python-3.8 compatible pretty-print helper."""
    i = "\n" + level * spaces * " "
    j = "\n" + (level + 1) * spaces * " "
    if len(elem):
        if not elem.text or not elem.text.strip():
            elem.text = j
        for subelem in elem:
            indent_xml(subelem, level + 1, spaces)
        if not elem.tail or not elem.tail.strip():
            elem.tail = i
    else:
        if level and (not elem.tail or not elem.tail.strip()):
            elem.tail = i


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=os.getenv("CARLA_HOST", "localhost"))
    parser.add_argument("--port", type=int, default=int(os.getenv("CARLA_PORT", "2000")))
    parser.add_argument("--timeout", type=float, default=20.0)
    parser.add_argument(
        "--output-root",
        default="data/simlingo/mcity/McityMap",
        help="Output directory for routes. Train/val subdirs will be created below it.",
    )
    parser.add_argument("--train-subdir", default="routes_training")
    parser.add_argument("--val-subdir", default="routes_validation")
    parser.add_argument(
        "--town-name",
        default="McityMap_Main",
        help="Value written into the <route town=...> attribute (must match what CARLA load_world accepts).",
    )
    parser.add_argument("--num-routes", type=int, default=200,
                        help="Number of routes to keep (train+val combined).")
    parser.add_argument("--val-fraction", type=float, default=0.1,
                        help="Fraction of kept routes routed into the validation split.")
    parser.add_argument("--min-length-m", type=float, default=60.0)
    parser.add_argument("--max-length-m", type=float, default=220.0)
    parser.add_argument("--min-endpoint-distance-m", type=float, default=30.0,
                        help="Minimum Euclidean distance between origin and destination.")
    parser.add_argument("--planner-resolution-m", type=float, default=2.0,
                        help="GlobalRoutePlanner sampling resolution.")
    parser.add_argument("--dedupe-min-dist-m", type=float, default=1.0,
                        help="Drop consecutive route points closer than this.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-attempts-multiplier", type=int, default=20,
                        help="Attempt budget = multiplier * num-routes.")
    parser.add_argument(
        "--filename-prefix",
        default="mcity_route",
        help="Route XML file prefix.",
    )
    return parser.parse_args()


def route_length_m(locations):
    total = 0.0
    for a, b in zip(locations, locations[1:]):
        dx = a.x - b.x
        dy = a.y - b.y
        dz = a.z - b.z
        total += math.sqrt(dx * dx + dy * dy + dz * dz)
    return total


def dedupe_locations(locations, min_dist):
    kept = []
    for loc in locations:
        if not kept or kept[-1].distance(loc) >= min_dist:
            kept.append(loc)
    return kept


def trace_one_route(grp, origin, destination, planner_resolution, dedupe_min_dist):
    try:
        segment = grp.trace_route(origin, destination)
    except Exception:
        # Some spawn point pairs live in disconnected road-graph components on
        # custom maps. Treat these as normal rejects and keep sampling.
        return None
    if not segment or len(segment) < 2:
        return None
    raw = [wp.transform.location for wp, _ in segment]
    dense = dedupe_locations(raw, dedupe_min_dist)
    if len(dense) < 2:
        return None
    return dense


def build_route_xml(route_id, town_name, waypoints):
    """Build a leaderboard-compatible <routes><route> XML tree with an empty <scenarios/>."""
    root = ET.Element("routes")
    route_elem = ET.SubElement(root, "route", id=str(route_id), town=town_name)

    waypoints_elem = ET.SubElement(route_elem, "waypoints")
    for loc in waypoints:
        ET.SubElement(
            waypoints_elem,
            "position",
            x=f"{loc.x:.1f}",
            y=f"{loc.y:.1f}",
            z=f"{loc.z:.1f}",
        )

    ET.SubElement(route_elem, "scenarios")

    weathers_elem = ET.SubElement(route_elem, "weathers")
    for pct in (0, 100):
        ET.SubElement(
            weathers_elem,
            "weather",
            route_percentage=str(pct),
            cloudiness="50.0",
            fog_density="0.0",
            precipitation="0.0",
            precipitation_deposits="0.0",
            sun_altitude_angle="70.0",
            sun_azimuth_angle="0.0",
            wetness="0.0",
            wind_intensity="0.0",
        )

    indent_xml(root)
    return ET.ElementTree(root)


def main():
    args = parse_args()

    if args.val_fraction < 0.0 or args.val_fraction >= 1.0:
        raise ValueError("--val-fraction must be in [0.0, 1.0)")

    rng = random.Random(args.seed)

    client = carla.Client(args.host, args.port)
    client.set_timeout(args.timeout)
    world = client.get_world()
    carla_map = world.get_map()
    print(f"Connected to CARLA map: {carla_map.name}")

    spawn_points = carla_map.get_spawn_points()
    if len(spawn_points) < 4:
        raise RuntimeError(
            f"Only {len(spawn_points)} spawn points on map {carla_map.name}; need at least 4."
        )
    print(f"Found {len(spawn_points)} spawn points.")

    grp = GlobalRoutePlanner(carla_map, args.planner_resolution_m)

    output_root = Path(args.output_root)
    train_dir = output_root / args.train_subdir
    val_dir = output_root / args.val_subdir
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    kept = []
    attempts = 0
    max_attempts = max(args.num_routes * args.max_attempts_multiplier, 100)
    length_rejects = 0
    endpoint_rejects = 0
    trace_rejects = 0

    while len(kept) < args.num_routes and attempts < max_attempts:
        attempts += 1
        origin_sp, dest_sp = rng.sample(spawn_points, 2)
        origin = origin_sp.location
        destination = dest_sp.location

        if origin.distance(destination) < args.min_endpoint_distance_m:
            endpoint_rejects += 1
            continue

        traced = trace_one_route(
            grp, origin, destination,
            args.planner_resolution_m, args.dedupe_min_dist_m,
        )
        if traced is None:
            trace_rejects += 1
            continue

        length = route_length_m(traced)
        if length < args.min_length_m or length > args.max_length_m:
            length_rejects += 1
            continue

        kept.append({"waypoints": traced, "length_m": length})

    if len(kept) < args.num_routes:
        print(
            f"Warning: generated only {len(kept)}/{args.num_routes} routes "
            f"after {attempts} attempts (endpoint_rejects={endpoint_rejects}, "
            f"trace_rejects={trace_rejects}, length_rejects={length_rejects}). "
            f"Consider relaxing --min-length-m/--max-length-m."
        )

    rng.shuffle(kept)
    num_val = int(round(len(kept) * args.val_fraction))
    val_routes = kept[:num_val]
    train_routes = kept[num_val:]

    def write_split(routes, out_dir, id_start):
        written = []
        for i, route in enumerate(routes):
            route_id = id_start + i
            filename = f"{args.filename_prefix}_{route_id:04d}.xml"
            out_path = out_dir / filename
            tree = build_route_xml(route_id, args.town_name, route["waypoints"])
            tree.write(out_path, encoding="utf-8", xml_declaration=False)
            written.append({
                "file": str(out_path),
                "route_id": route_id,
                "length_m": round(route["length_m"], 2),
                "num_waypoints": len(route["waypoints"]),
            })
        return written

    train_written = write_split(train_routes, train_dir, id_start=1)
    val_written = write_split(val_routes, val_dir, id_start=10_001)

    manifest = {
        "carla_map": carla_map.name,
        "xml_town_attribute": args.town_name,
        "seed": args.seed,
        "requested_num_routes": args.num_routes,
        "generated_num_routes": len(kept),
        "attempts_used": attempts,
        "train_count": len(train_written),
        "val_count": len(val_written),
        "length_m": {
            "min": round(min((r["length_m"] for r in kept), default=0.0), 2),
            "max": round(max((r["length_m"] for r in kept), default=0.0), 2),
            "mean": round(
                sum(r["length_m"] for r in kept) / len(kept) if kept else 0.0,
                2,
            ),
        },
        "rejects": {
            "endpoint_too_close": endpoint_rejects,
            "trace_failed": trace_rejects,
            "length_out_of_bounds": length_rejects,
        },
        "train_routes": train_written,
        "val_routes": val_written,
    }
    manifest_path = output_root / "route_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"Wrote {len(train_written)} training routes to {train_dir}")
    print(f"Wrote {len(val_written)} validation routes to {val_dir}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
