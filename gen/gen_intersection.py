"""
promt engineerd script to generate carla intersection data
"""

from __future__ import annotations

import os
import csv
import math
import queue
from typing import List, Tuple

import numpy as np
import carla
from PIL import Image


# -----------------------------
# CONFIG
# -----------------------------
HOST = "localhost"
PORT = 2000
TM_PORT = 8000

OUT_DIR = "out_carla_intersection"
PCD_DIR = os.path.join(OUT_DIR, "pcd")
RGB_DIR = os.path.join(OUT_DIR, "images")
GT_PATH = os.path.join(OUT_DIR, "ground_truth.csv")

FPS = 20
DT = 1.0 / FPS
N_FRAMES = 300
WARMUP_TICKS = 30

N_CARS = 6

# Hold cars until this fraction of frames, then release so they converge near end
RELEASE_FRAC = 0.80

# LiDAR
LIDAR_RANGE = 80.0
LIDAR_CHANNELS = 64
LIDAR_PPS = 1_200_000
LIDAR_UPPER_FOV = 10.0
LIDAR_LOWER_FOV = -30.0
LIDAR_ROT_HZ = FPS

# Bird’s-eye camera
CAM_W = 1920
CAM_H = 1080
BIRD_Z = 90.0       # height above intersection (try 60-120)
BIRD_FOV = 100.0    # wider view (try 90-120)

# How many spawn points near the intersection to consider
SPAWN_SEARCH_K = 200

SEED = 1283


# -----------------------------
# DIRS / IO
# -----------------------------
def ensure_dirs() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(PCD_DIR, exist_ok=True)
    os.makedirs(RGB_DIR, exist_ok=True)


def write_pcd_ascii(path: str, xyzi: np.ndarray) -> None:
    """
    xyzi: (N,4) float32 => x y z intensities
    Header matches your format:
      FIELDS x y z intensities
      DATA ascii
    """
    n = int(xyzi.shape[0])
    header = "\n".join(
        [
            "# .PCD v0.7 - Point Cloud Data file format",
            "VERSION 0.7",
            "FIELDS x y z intensities",
            "SIZE 4 4 4 4",
            "TYPE F F F F",
            "COUNT 1 1 1 1",
            f"WIDTH {n}",
            "HEIGHT 1",
            "VIEWPOINT 0 0 0 1 0 0 0",
            f"POINTS {n}",
            "DATA ascii",
        ]
    )
    with open(path, "w", encoding="utf-8") as f:
        f.write(header + "\n")
        for x, y, z, inten in xyzi:
            f.write(f"{x} {y} {z} {inten}\n")


def save_rgb_png(image: carla.Image, out_path: str) -> None:
    """
    CARLA rgb camera gives BGRA uint8.
    Convert to RGB and save.
    """
    arr = np.frombuffer(image.raw_data, dtype=np.uint8).reshape((image.height, image.width, 4))
    rgb = arr[:, :, :3][:, :, ::-1]  # BGRA -> RGB
    Image.fromarray(rgb).save(out_path)


# -----------------------------
# SYNC SENSOR HELPERS
# -----------------------------
def get_sensor_for_frame(q: queue.Queue, frame: int, timeout_s: float = 5.0):
    """
    Block until measurement for a specific world.tick() frame arrives.
    Prevents 'missed lidar for sim_frame ...' issues.
    """
    while True:
        data = q.get(timeout=timeout_s)
        if data.frame == frame:
            return data
        if data.frame > frame:
            q.put(data)
            raise RuntimeError(f"Sensor frame {data.frame} ahead of world frame {frame}.")


# -----------------------------
# JUNCTION + SPAWNS
# -----------------------------
def find_junction_center(world: carla.World, rng: np.random.Generator) -> carla.Transform:
    """
    Pick a random junction (seeded) and return a transform near its center.
    """
    m = world.get_map()
    wps = m.generate_waypoints(2.0)
    junction_wps = [wp for wp in wps if wp.is_junction]
    if not junction_wps:
        return m.get_spawn_points()[0]

    # group by junction id so we pick among junctions, not arbitrary waypoints
    by_id = {}
    for wp in junction_wps:
        j = wp.get_junction()
        by_id.setdefault(j.id, (j, []))[1].append(wp)

    junc_ids = list(by_id.keys())
    chosen_id = int(rng.choice(junc_ids))
    junc, j_wps = by_id[chosen_id]

    center = junc.bounding_box.location
    wp = j_wps[len(j_wps) // 2]  # stable waypoint inside the chosen junction
    tf = wp.transform
    tf.location = carla.Location(x=center.x, y=center.y, z=wp.transform.location.z)
    return tf


def pick_incoming_spawn_points(world: carla.World, center_tf: carla.Transform, n: int) -> List[carla.Transform]:
    """
    Picks spawn points near the junction whose forward direction points toward it.
    """
    m = world.get_map()
    center = center_tf.location
    sps = m.get_spawn_points()
    if not sps:
        raise RuntimeError("No spawn points on map.")

    sps = sorted(sps, key=lambda sp: sp.location.distance(center))

    chosen: List[carla.Transform] = []
    used: List[carla.Location] = []

    for sp in sps[:SPAWN_SEARCH_K]:
        if len(chosen) >= n:
            break

        # avoid stacking
        if any(sp.location.distance(p) < 12.0 for p in used):
            continue

        fwd = sp.get_forward_vector()
        to_center = carla.Vector3D(center.x - sp.location.x, center.y - sp.location.y, 0.0)
        norm = math.sqrt(to_center.x**2 + to_center.y**2) + 1e-6
        to_center = carla.Vector3D(to_center.x / norm, to_center.y / norm, 0.0)

        dot = fwd.x * to_center.x + fwd.y * to_center.y
        if dot < 0.2:
            continue

        chosen.append(sp)
        used.append(sp.location)

    if len(chosen) < n:
        chosen = sps[:n]

    return chosen


# -----------------------------
# GT TRANSFORMS (WORLD -> LIDAR)
# -----------------------------
def world_location_to_lidar_frame(lidar_tf_world: carla.Transform, loc_world: carla.Location) -> np.ndarray:
    """
    Convert a world Location to LiDAR sensor frame coordinates.
    """
    loc_lidar = lidar_tf_world.inverse_transform(loc_world)
    return np.array([loc_lidar.x, loc_lidar.y, loc_lidar.z], dtype=np.float32)


def vehicle_aabb_lidar(vehicle: carla.Vehicle, lidar_tf_world: carla.Transform) -> Tuple[np.ndarray, np.ndarray]:
    """
    Axis-aligned bbox bounds in LiDAR frame by transforming 8 bbox corners.
    """
    bb = vehicle.bounding_box
    vtf = vehicle.get_transform()

    ex, ey, ez = bb.extent.x, bb.extent.y, bb.extent.z
    corners_local = [
        carla.Location(+ex, +ey, +ez),
        carla.Location(+ex, +ey, -ez),
        carla.Location(+ex, -ey, +ez),
        carla.Location(+ex, -ey, -ez),
        carla.Location(-ex, +ey, +ez),
        carla.Location(-ex, +ey, -ez),
        carla.Location(-ex, -ey, +ez),
        carla.Location(-ex, -ey, -ez),
    ]

    pts_lidar = []
    for c in corners_local:
        p_vehicle = carla.Location(
            x=bb.location.x + c.x,
            y=bb.location.y + c.y,
            z=bb.location.z + c.z,
        )
        p_world = vtf.transform(p_vehicle)
        p_lidar = lidar_tf_world.inverse_transform(p_world)
        pts_lidar.append([p_lidar.x, p_lidar.y, p_lidar.z])

    arr = np.array(pts_lidar, dtype=np.float32)
    return arr.min(axis=0), arr.max(axis=0)


# -----------------------------
# MAIN
# -----------------------------
def main() -> None:
    rng = np.random.default_rng(SEED)
    ensure_dirs()

    client = carla.Client(HOST, PORT)
    client.set_timeout(30.0)
    world = client.get_world()
    bp_lib = world.get_blueprint_library()

    # Sync world
    original_settings = world.get_settings()
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = DT
    world.apply_settings(settings)

    # Sync TrafficManager
    tm = client.get_trafficmanager(TM_PORT)
    tm.set_synchronous_mode(True)
    tm.set_random_device_seed(SEED)
    tm.global_percentage_speed_difference(-20.0)  # negative => faster

    actors: List[carla.Actor] = []

    try:
        # Intersection center
        center_tf = find_junction_center(world, rng)

        # ---- LiDAR ----
        lidar_bp = bp_lib.find("sensor.lidar.ray_cast")
        lidar_bp.set_attribute("range", str(LIDAR_RANGE))
        lidar_bp.set_attribute("rotation_frequency", str(LIDAR_ROT_HZ))
        lidar_bp.set_attribute("channels", str(LIDAR_CHANNELS))
        lidar_bp.set_attribute("points_per_second", str(LIDAR_PPS))
        lidar_bp.set_attribute("upper_fov", str(LIDAR_UPPER_FOV))
        lidar_bp.set_attribute("lower_fov", str(LIDAR_LOWER_FOV))

        lidar_tf = carla.Transform(
            carla.Location(center_tf.location.x, center_tf.location.y, center_tf.location.z + 2.5),
            carla.Rotation(pitch=-5.0, yaw=center_tf.rotation.yaw, roll=0.0),
        )
        lidar = world.spawn_actor(lidar_bp, lidar_tf)
        actors.append(lidar)

        lidar_q: queue.Queue = queue.Queue()

        def on_lidar(data: carla.SensorData):
            lidar_q.put(data)

        lidar.listen(on_lidar)

        # ---- RGB Camera (Bird’s-eye) ----
        cam_bp = bp_lib.find("sensor.camera.rgb")
        cam_bp.set_attribute("image_size_x", str(CAM_W))
        cam_bp.set_attribute("image_size_y", str(CAM_H))
        cam_bp.set_attribute("fov", str(BIRD_FOV))

        cam_tf = carla.Transform(
            carla.Location(
                x=center_tf.location.x,
                y=center_tf.location.y,
                z=center_tf.location.z + BIRD_Z,
            ),
            carla.Rotation(
                pitch=-90.0,  # look straight down
                yaw=center_tf.rotation.yaw,  # purely aesthetic
                roll=0.0,
            ),
        )
        camera = world.spawn_actor(cam_bp, cam_tf)
        actors.append(camera)

        camera_q: queue.Queue = queue.Queue()

        def on_camera(img: carla.Image):
            camera_q.put(img)

        camera.listen(on_camera)

        # ---- Vehicles ----
        spawn_tfs = pick_incoming_spawn_points(world, center_tf, N_CARS)
        veh_bps = list(bp_lib.filter("vehicle.*"))
        if not veh_bps:
            raise RuntimeError("No vehicle blueprints found.")

        cars: List[carla.Vehicle] = []
        for sp in spawn_tfs:
            bp = rng.choice(veh_bps)
            v = world.try_spawn_actor(bp, sp)
            if v is None:
                continue
            v.set_autopilot(True, tm.get_port())  # follow road
            cars.append(v)
            actors.append(v)

        if len(cars) < N_CARS:
            raise RuntimeError(f"Spawned {len(cars)}/{N_CARS} vehicles. Try increasing SPAWN_SEARCH_K.")

        # Hold cars so they arrive near end
        for v in cars:
            v.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0))

        # ---- GT CSV ----
        with open(GT_PATH, "w", newline="", encoding="utf-8") as fgt:
            w = csv.writer(fgt)
            w.writerow(
                [
                    "Frame",
                    "Vehicle_ID",
                    "Pos_X",
                    "Pos_Y",
                    "Pos_Z",
                    "BBox_X_Min",
                    "BBox_X_Max",
                    "BBox_Y_Min",
                    "BBox_Y_Max",
                    "BBox_Z_Min",
                    "BBox_Z_Max",
                    "MVec_X",
                    "MVec_Y",
                    "MVec_Z",
                ]
            )

            # Warmup
            for _ in range(WARMUP_TICKS):
                sim_frame = world.tick()
                _ = get_sensor_for_frame(lidar_q, sim_frame, timeout_s=5.0)
                _ = get_sensor_for_frame(camera_q, sim_frame, timeout_s=5.0)

            # Init prev positions in LiDAR frame
            lidar_tf_world = lidar.get_transform()
            prev_pos = {v.id: world_location_to_lidar_frame(lidar_tf_world, v.get_transform().location) for v in cars}

            release_frame = int(RELEASE_FRAC * (N_FRAMES - 1))

            for out_frame in range(N_FRAMES):
                # Release cars late
                if out_frame == release_frame:
                    for v in cars:
                        v.apply_control(carla.VehicleControl(throttle=0.35, brake=0.0))

                sim_frame = world.tick()

                lidar_data = get_sensor_for_frame(lidar_q, sim_frame, timeout_s=5.0)
                cam_img = get_sensor_for_frame(camera_q, sim_frame, timeout_s=5.0)

                # Save LiDAR PCD (sensor frame)
                pts = np.frombuffer(lidar_data.raw_data, dtype=np.float32).reshape((-1, 4)).astype(np.float32)
                write_pcd_ascii(os.path.join(PCD_DIR, f"{out_frame}.pcd"), pts)

                # Save RGB PNG (bird’s-eye)
                save_rgb_png(cam_img, os.path.join(RGB_DIR, f"{out_frame:06d}.png"))

                # Current LiDAR transform (fixed, but read anyway)
                lidar_tf_world = lidar.get_transform()

                # Write GT in LiDAR frame
                for v in cars:
                    pos_lidar = world_location_to_lidar_frame(lidar_tf_world, v.get_transform().location)
                    mvec = pos_lidar - prev_pos[v.id] if out_frame > 0 else np.array([0.0, 0.0, 0.0], dtype=np.float32)
                    prev_pos[v.id] = pos_lidar

                    bb_min, bb_max = vehicle_aabb_lidar(v, lidar_tf_world)

                    w.writerow(
                        [
                            out_frame,
                            v.id,
                            float(pos_lidar[0]),
                            float(pos_lidar[1]),
                            float(pos_lidar[2]),
                            float(bb_min[0]),
                            float(bb_max[0]),
                            float(bb_min[1]),
                            float(bb_max[1]),
                            float(bb_min[2]),
                            float(bb_max[2]),
                            float(mvec[0]),
                            float(mvec[1]),
                            float(mvec[2]),
                        ]
                    )

                if out_frame % 50 == 0:
                    print(f"Wrote frame {out_frame}/{N_FRAMES-1}, lidar_points={pts.shape[0]}")

        print("Done.")
        print(f"PCDs: {PCD_DIR}")
        print(f"RGB:  {RGB_DIR}")
        print(f"GT:   {GT_PATH}")

    finally:
        # Stop sensors
        try:
            for a in actors:
                if isinstance(a, carla.Sensor):
                    a.stop()
        except Exception:
            pass

        # Destroy actors
        for a in actors[::-1]:
            try:
                if a.is_alive:
                    a.destroy()
            except Exception:
                pass

        # Restore settings
        world.apply_settings(original_settings)
        try:
            tm.set_synchronous_mode(False)
        except Exception:
            pass

        print("Cleaned up and restored async mode.")


if __name__ == "__main__":
    main()
