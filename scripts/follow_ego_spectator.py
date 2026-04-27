#!/usr/bin/env python3
import argparse
import time

import carla


def norm_deg(a):
    return (a + 180.0) % 360.0 - 180.0


def lerp_angle(cur, tgt, alpha):
    delta = norm_deg(tgt - cur)
    return norm_deg(cur + alpha * delta)


def find_vehicle(world, role_names):
    vehicles = world.get_actors().filter("vehicle.*")
    for role in role_names:
        for veh in vehicles:
            if veh.attributes.get("role_name", "") == role:
                return veh
    return vehicles[0] if vehicles else None


def target_tf(vtf, mode, distance, height, pitch, yaw_offset):
    loc = vtf.location
    yaw = vtf.rotation.yaw
    fwd = vtf.get_forward_vector()

    if mode == "top":
        cam_loc = carla.Location(x=loc.x, y=loc.y, z=loc.z + height)
        cam_rot = carla.Rotation(pitch=-90.0, yaw=norm_deg(yaw + yaw_offset), roll=0.0)
    else:
        cam_loc = carla.Location(
            x=loc.x - fwd.x * distance,
            y=loc.y - fwd.y * distance,
            z=loc.z + height,
        )
        cam_rot = carla.Rotation(pitch=pitch, yaw=norm_deg(yaw + yaw_offset), roll=0.0)

    return carla.Transform(cam_loc, cam_rot)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--role-names", default="hero,ego_vehicle,ego")
    ap.add_argument("--mode", choices=["chase", "top"], default="chase")
    ap.add_argument("--distance", type=float, default=8.0)
    ap.add_argument("--height", type=float, default=4.0)
    ap.add_argument("--pitch", type=float, default=-15.0)
    ap.add_argument("--yaw-offset", type=float, default=0.0)
    ap.add_argument("--alpha", type=float, default=0.35)
    ap.add_argument("--fps", type=float, default=20.0)
    ap.add_argument("--timeout", type=float, default=10.0)
    args = ap.parse_args()

    alpha = max(0.0, min(1.0, args.alpha))
    dt = 1.0 / max(1.0, args.fps)
    roles = [r.strip() for r in args.role_names.split(",") if r.strip()]

    client = carla.Client(args.host, args.port)
    client.set_timeout(args.timeout)
    world = client.get_world()
    spectator = world.get_spectator()

    print("Connected map:", world.get_map().name)
    print("Role priority:", roles)
    print("Ctrl+C to stop")

    cur = spectator.get_transform()
    last_id = None

    try:
        while True:
            veh = find_vehicle(world, roles)
            if veh is None:
                time.sleep(dt)
                continue

            if veh.id != last_id:
                print("Following vehicle id=", veh.id, "role_name=", veh.attributes.get("role_name", ""))
                last_id = veh.id

            tgt = target_tf(
                veh.get_transform(),
                args.mode,
                args.distance,
                args.height,
                args.pitch,
                args.yaw_offset,
            )

            new_loc = carla.Location(
                x=cur.location.x + alpha * (tgt.location.x - cur.location.x),
                y=cur.location.y + alpha * (tgt.location.y - cur.location.y),
                z=cur.location.z + alpha * (tgt.location.z - cur.location.z),
            )
            new_rot = carla.Rotation(
                pitch=cur.rotation.pitch + alpha * (tgt.rotation.pitch - cur.rotation.pitch),
                yaw=lerp_angle(cur.rotation.yaw, tgt.rotation.yaw, alpha),
                roll=0.0,
            )

            cur = carla.Transform(new_loc, new_rot)
            spectator.set_transform(cur)
            time.sleep(dt)
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
