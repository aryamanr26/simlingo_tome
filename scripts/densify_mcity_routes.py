#!/usr/bin/env python3
"""
Densify sparse MCity route waypoints in-place using CARLA GlobalRoutePlanner.

Default behavior:
  - Input dir: leaderboard/data/mcity_split
  - Files: mcity_001.xml ... mcity_006.xml
  - Route IDs: 1 ... 6 (matching each filename index)
"""

import argparse
import os
import xml.etree.ElementTree as ET

import carla
from agents.navigation.global_route_planner import GlobalRoutePlanner


def indent_xml(elem, level=0, spaces=3):
    """Pretty-print helper compatible with Python 3.8."""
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
    parser.add_argument("--host", default="localhost", help="CARLA host")
    parser.add_argument("--port", type=int, default=2000, help="CARLA RPC port")
    parser.add_argument(
        "--routes-dir",
        default="/home/aryamanr/simlingo_tome/leaderboard/data/mcity_split",
        help="Directory containing mcity_XXX.xml files",
    )
    parser.add_argument(
        "--start-id",
        type=int,
        default=1,
        help="First route/file index (inclusive)",
    )
    parser.add_argument(
        "--end-id",
        type=int,
        default=6,
        help="Last route/file index (inclusive)",
    )
    parser.add_argument(
        "--resolution",
        type=float,
        default=2.0,
        help="GlobalRoutePlanner sampling resolution in meters",
    )
    parser.add_argument(
        "--dedupe-min-dist",
        type=float,
        default=0.7,
        help="Minimum distance to keep consecutive points",
    )
    return parser.parse_args()


def densify_single_file(path, route_id, grp, dedupe_min_dist):
    tree = ET.parse(path)
    root = tree.getroot()

    route_elem = None
    for route in root.iter("route"):
        if route.attrib.get("id") == str(route_id):
            route_elem = route
            break
    if route_elem is None:
        return False, f"[skip] route id={route_id} not found in {os.path.basename(path)}"

    waypoints_elem = route_elem.find("waypoints")
    if waypoints_elem is None:
        return False, f"[skip] no <waypoints> tag in {os.path.basename(path)}"

    sparse = []
    for p in waypoints_elem.iter("position"):
        sparse.append(
            carla.Location(
                x=float(p.attrib["x"]),
                y=float(p.attrib["y"]),
                z=float(p.attrib["z"]),
            )
        )

    if len(sparse) < 2:
        return False, f"[skip] {os.path.basename(path)} has <2 sparse points"

    dense = []
    for i in range(len(sparse) - 1):
        segment = grp.trace_route(sparse[i], sparse[i + 1])
        dense.extend([wp.transform.location for wp, _ in segment])
    dense.append(sparse[-1])

    filtered = []
    for loc in dense:
        if not filtered:
            filtered.append(loc)
            continue
        if loc.distance(filtered[-1]) >= dedupe_min_dist:
            filtered.append(loc)

    for child in list(waypoints_elem):
        waypoints_elem.remove(child)

    for loc in filtered:
        ET.SubElement(
            waypoints_elem,
            "position",
            x=f"{loc.x:.1f}",
            y=f"{loc.y:.1f}",
            z=f"{loc.z:.1f}",
        )

    indent_xml(root)
    tree.write(path, encoding="utf-8", xml_declaration=False)
    return True, (
        f"[ok] {os.path.basename(path)}: {len(sparse)} sparse -> {len(filtered)} dense "
        f"(route id={route_id})"
    )


def main():
    args = parse_args()
    if args.start_id > args.end_id:
        raise ValueError("--start-id must be <= --end-id")

    client = carla.Client(args.host, args.port)
    client.set_timeout(10.0)
    world = client.get_world()
    grp = GlobalRoutePlanner(world.get_map(), args.resolution)

    print(f"Connected to map: {world.get_map().name}")
    print(f"Densifying routes in: {args.routes_dir}")

    ok_count = 0
    for idx in range(args.start_id, args.end_id + 1):
        filename = f"mcity_{idx:03d}.xml"
        path = os.path.join(args.routes_dir, filename)
        if not os.path.exists(path):
            print(f"[skip] file missing: {filename}")
            continue

        ok, message = densify_single_file(path, idx, grp, args.dedupe_min_dist)
        print(message)
        if ok:
            ok_count += 1

    print(f"Done. Densified {ok_count} route file(s).")


if __name__ == "__main__":
    main()
