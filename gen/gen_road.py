"""
prompt engineerd script to generate carla road data
"""

from __future__ import annotations

import csv
import math
import os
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

OUT_DIR = "out_carla_road_lidar_red"
PCD_DIR = os.path.join(OUT_DIR, "pcd")
RGB_DIR = os.path.join(OUT_DIR, "images")
GT_PATH = os.path.join(OUT_DIR, "ground_truth.csv")

FPS = 20
DT = 1.0 / FPS
N_FRAMES = 300
WARMUP_TICKS = 30

# Vehicles
N_CARS_TARGET = 10
BASE_CAR_SPACING_M = 22.0
SPAWN_Z_BUMP = 0.35
MAX_SPAWN_BACKTRACK_STEPS = 90
BACKTRACK_STEP_M = 6.0
MIN_CARS_REQUIRED = 5

ENABLE_LANE_CHANGES = True
# TM percent speed difference: negative => faster
SPEED_DIFF_RANGE = (-5.0, 35.0)

# LiDAR placement (offset off-lane so it doesn't sit on the road center)
LIDAR_Z = 2.5
LIDAR_PITCH = -8.0
LIDAR_SIDE_OFFSET_M = 10.0  # increase if you want it farther from traffic

# LiDAR sensor
LIDAR_RANGE = 90.0
LIDAR_CHANNELS = 64
LIDAR_PPS = 1_200_000
LIDAR_UPPER_FOV = 10.0
LIDAR_LOWER_FOV = -30.0
LIDAR_ROT_HZ = FPS

# -----------------------------
# CAMERA (ONLY CHANGED SECTION)
# -----------------------------
CAM_W = 1920
CAM_H = 1080
CAM_FOV = 112.0           # wide view for top-down coverage
CAM_HEIGHT_ABOVE_ROAD = 220.0  # MUCH higher than before (try 160–320)

CAM_PITCH = -90.0         # straight down
CAM_YAW_ALIGN = True      # yaw doesn't matter for straight-down, but fine to align


# Debug marker appearance
DEBUG_POINT_SIZE = 0.40
DEBUG_LINE_HEIGHT = 7.0
DEBUG_LINE_THICKNESS = 0.18
DEBUG_TEXT_HEIGHT = 2.0

# Waypoint search
ROAD_WP_SPACING = 2.0
ROAD_SAMPLE_MAX = 7000

SEED = 82


# -----------------------------
# IO / UTIL
# -----------------------------
def ensure_dirs() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(PCD_DIR, exist_ok=True)
    os.makedirs(RGB_DIR, exist_ok=True)


def write_pcd_ascii(path: str, xyzi: np.ndarray) -> None:
    """
    xyzi: (N,4) float32 => x y z intensities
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
    """CARLA rgb camera gives BGRA uint8. Convert to RGB and save."""
    arr = np.frombuffer(image.raw_data, dtype=np.uint8).reshape(
        (image.height, image.width, 4))
    rgb = arr[:, :, :3][:, :, ::-1]  # BGRA -> RGB
    Image.fromarray(rgb).save(out_path)


def get_sensor_for_frame(q: queue.Queue, frame: int, timeout_s: float = 5.0):
    """Block until measurement for a specific world.tick() frame arrives."""
    while True:
        data = q.get(timeout=timeout_s)
        if data.frame == frame:
            return data
        if data.frame > frame:
            q.put(data)
            raise RuntimeError(
                f"Sensor frame {data.frame} ahead of world frame {frame}.")


# -----------------------------
# ROAD SELECTION / PLACEMENT
# -----------------------------
def find_road_segment_center(world: carla.World, rng: np.random.Generator) -> carla.Transform:
    """
    Pick a random non-junction driving waypoint as the road-segment center.
    """
    m = world.get_map()
    wps = m.generate_waypoints(ROAD_WP_SPACING)
    candidates = [wp for wp in wps if (
        not wp.is_junction) and wp.lane_type == carla.LaneType.Driving]

    if not candidates:
        sps = m.get_spawn_points()
        if not sps:
            raise RuntimeError("No waypoints or spawn points found on map.")
        return sps[0]

    if len(candidates) > ROAD_SAMPLE_MAX:
        idx = rng.choice(len(candidates), size=ROAD_SAMPLE_MAX, replace=False)
        candidates = [candidates[int(i)] for i in idx]

    wp = candidates[int(rng.integers(0, len(candidates)))]
    return wp.transform


def offset_sideways(tf: carla.Transform, offset_m: float) -> carla.Location:
    """
    Move a location sideways (to the 'right' of the forward direction in XY).
    Positive offset moves to the right side of the lane.
    """
    fwd = tf.get_forward_vector()
    right = carla.Vector3D(-fwd.y, fwd.x, 0.0)
    norm = math.sqrt(right.x**2 + right.y**2) + 1e-6
    right = carla.Vector3D(right.x / norm, right.y / norm, 0.0)
    return carla.Location(
        x=tf.location.x + right.x * offset_m,
        y=tf.location.y + right.y * offset_m,
        z=tf.location.z,
    )


def draw_lidar_debug_marker(world: carla.World, loc: carla.Location, dt: float) -> None:
    """
    Draws a big red point + vertical line + label at the LiDAR location.
    This appears in RGB camera frames and has NO collision (cars won't get stuck).
    """
    red = carla.Color(255, 0, 0)

    world.debug.draw_point(
        loc,
        size=DEBUG_POINT_SIZE,
        color=red,
        life_time=dt * 2.0,
        persistent_lines=False,
    )

    world.debug.draw_line(
        carla.Location(loc.x, loc.y, loc.z),
        carla.Location(loc.x, loc.y, loc.z + DEBUG_LINE_HEIGHT),
        thickness=DEBUG_LINE_THICKNESS,
        color=red,
        life_time=dt * 2.0,
        persistent_lines=False,
    )

    world.debug.draw_string(
        carla.Location(loc.x, loc.y, loc.z + DEBUG_TEXT_HEIGHT),
        "LIDAR",
        color=red,
        life_time=dt * 2.0,
        draw_shadow=False,
    )


# -----------------------------
# ROBUST VEHICLE SPAWNING
# -----------------------------
def _pick_vehicle_blueprint(rng: np.random.Generator, bp_lib: carla.BlueprintLibrary) -> carla.ActorBlueprint:
    """
    Pick a vehicle blueprint. Bias toward passenger cars for higher spawn success.
    """
    candidates = list(bp_lib.filter("vehicle.*"))
    if not candidates:
        raise RuntimeError("No vehicle blueprints found.")

    prefer = [bp for bp in candidates if (
        "tesla" in bp.id or "audi" in bp.id or "bmw" in bp.id or "model3" in bp.id)]
    bp = rng.choice(prefer) if prefer else rng.choice(candidates)

    if bp.has_attribute("color"):
        colors = bp.get_attribute("color").recommended_values
        if colors:
            bp.set_attribute("color", str(rng.choice(colors)))
    return bp


def spawn_convoy_robust(
    world: carla.World,
    rng: np.random.Generator,
    bp_lib: carla.BlueprintLibrary,
    center_tf: carla.Transform,
) -> List[carla.Vehicle]:
    """
    Spawn vehicles on the same lane behind a center waypoint with backtracking retries.
    """
    m = world.get_map()
    wp0 = m.get_waypoint(
        center_tf.location, project_to_road=True, lane_type=carla.LaneType.Driving)
    if wp0 is None:
        raise RuntimeError("Could not project center to a driving lane.")

    cars: List[carla.Vehicle] = []
    wp_anchor = wp0

    for i in range(N_CARS_TARGET):
        desired_gap = BASE_CAR_SPACING_M * (1.0 + 0.03 * i)
        prevs = wp_anchor.previous(desired_gap)
        if not prevs:
            break
        wp_try = prevs[0]

        spawned = None
        for _ in range(MAX_SPAWN_BACKTRACK_STEPS):
            tf = wp_try.transform
            tf.location.z += SPAWN_Z_BUMP

            bp = _pick_vehicle_blueprint(rng, bp_lib)
            actor = world.try_spawn_actor(bp, tf)
            if actor is not None:
                spawned = actor
                break

            more = wp_try.previous(BACKTRACK_STEP_M)
            if not more:
                break
            wp_try = more[0]

        if spawned is None:
            break

        cars.append(spawned)  # type: ignore[arg-type]
        wp_anchor = wp_try

    return cars


# -----------------------------
# GT TRANSFORMS (WORLD -> LIDAR)
# -----------------------------
def world_location_to_lidar_frame(lidar_tf_world: carla.Transform, loc_world: carla.Location) -> np.ndarray:
    """Convert a world Location to LiDAR sensor frame coordinates."""
    loc_lidar = lidar_tf_world.inverse_transform(loc_world)
    return np.array([loc_lidar.x, loc_lidar.y, loc_lidar.z], dtype=np.float32)


def vehicle_aabb_lidar(vehicle: carla.Vehicle, lidar_tf_world: carla.Transform) -> Tuple[np.ndarray, np.ndarray]:
    """Axis-aligned bbox bounds in LiDAR frame by transforming 8 bbox corners."""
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

    actors: List[carla.Actor] = []

    try:
        # Pick a road segment
        road_tf = find_road_segment_center(world, rng)
        road_yaw = road_tf.rotation.yaw

        # --- LiDAR (off-lane) ---
        lidar_bp = bp_lib.find("sensor.lidar.ray_cast")
        lidar_bp.set_attribute("range", str(LIDAR_RANGE))
        lidar_bp.set_attribute("rotation_frequency", str(LIDAR_ROT_HZ))
        lidar_bp.set_attribute("channels", str(LIDAR_CHANNELS))
        lidar_bp.set_attribute("points_per_second", str(LIDAR_PPS))
        lidar_bp.set_attribute("upper_fov", str(LIDAR_UPPER_FOV))
        lidar_bp.set_attribute("lower_fov", str(LIDAR_LOWER_FOV))

        lidar_xy = road_tf.location
        if abs(LIDAR_SIDE_OFFSET_M) > 1e-6:
            lidar_xy = offset_sideways(road_tf, LIDAR_SIDE_OFFSET_M)

        lidar_loc = carla.Location(
            lidar_xy.x, lidar_xy.y, road_tf.location.z + LIDAR_Z)
        lidar_tf = carla.Transform(lidar_loc, carla.Rotation(
            pitch=LIDAR_PITCH, yaw=road_yaw, roll=0.0))
        lidar = world.spawn_actor(lidar_bp, lidar_tf)
        actors.append(lidar)

        lidar_q: queue.Queue = queue.Queue()

        def on_lidar(data: carla.SensorData):
            lidar_q.put(data)

        lidar.listen(on_lidar)

        # --- Camera (TOP-DOWN, HIGH, centered on LiDAR) ---
        cam_bp = bp_lib.find("sensor.camera.rgb")
        cam_bp.set_attribute("image_size_x", str(CAM_W))
        cam_bp.set_attribute("image_size_y", str(CAM_H))
        cam_bp.set_attribute("fov", str(CAM_FOV))

        cam_yaw = road_yaw if CAM_YAW_ALIGN else 0.0

        cam_loc = carla.Location(
            x=lidar_tf.location.x,
            y=lidar_tf.location.y,
            z=lidar_tf.location.z + (CAM_HEIGHT_ABOVE_ROAD - LIDAR_Z),
        )
        cam_tf = carla.Transform(cam_loc, carla.Rotation(
            pitch=CAM_PITCH, yaw=cam_yaw, roll=0.0))

        camera = world.spawn_actor(cam_bp, cam_tf)
        actors.append(camera)

        camera_q: queue.Queue = queue.Queue()

        def on_camera(img: carla.Image):
            camera_q.put(img)

        camera.listen(on_camera)

        print("[debug] road_tf:", road_tf.location, road_tf.rotation)
        print("[debug] LiDAR:", lidar_tf.location, lidar_tf.rotation)
        print("[debug] Cam:", cam_tf.location, cam_tf.rotation)

        # --- Vehicles ---
        cars = spawn_convoy_robust(world, rng, bp_lib, road_tf)
        print(f"[spawn] spawned {len(cars)}/{N_CARS_TARGET} vehicles.")
        if len(cars) < MIN_CARS_REQUIRED:
            raise RuntimeError(
                f"Spawned only {len(cars)} vehicles. Try:\n"
                f"  - BASE_CAR_SPACING_M = 28\n"
                f"  - N_CARS_TARGET = 6\n"
                f"  - MAX_SPAWN_BACKTRACK_STEPS = 140\n"
            )

        for v in cars:
            v.set_autopilot(True, tm.get_port())
            actors.append(v)
            tm.auto_lane_change(v, ENABLE_LANE_CHANGES)
            tm.vehicle_percentage_speed_difference(
                v, float(rng.uniform(*SPEED_DIFF_RANGE)))

        # --- GT CSV ---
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

            # Warmup (draw marker during warmup too)
            for _ in range(WARMUP_TICKS):
                sim_frame = world.tick()
                draw_lidar_debug_marker(
                    world, lidar.get_transform().location, DT)
                _ = get_sensor_for_frame(lidar_q, sim_frame, timeout_s=5.0)
                _ = get_sensor_for_frame(camera_q, sim_frame, timeout_s=5.0)

            lidar_tf_world = lidar.get_transform()
            prev_pos = {v.id: world_location_to_lidar_frame(
                lidar_tf_world, v.get_transform().location) for v in cars}

            for out_frame in range(N_FRAMES):
                sim_frame = world.tick()

                # Draw red LiDAR marker every frame (shows in RGB)
                draw_lidar_debug_marker(
                    world, lidar.get_transform().location, DT)

                lidar_data = get_sensor_for_frame(
                    lidar_q, sim_frame, timeout_s=5.0)
                cam_img = get_sensor_for_frame(
                    camera_q, sim_frame, timeout_s=5.0)

                # Save LiDAR PCD (sensor frame)
                pts = np.frombuffer(lidar_data.raw_data, dtype=np.float32).reshape(
                    (-1, 4)).astype(np.float32)
                write_pcd_ascii(os.path.join(PCD_DIR, f"{out_frame}.pcd"), pts)

                # Save RGB PNG
                save_rgb_png(cam_img, os.path.join(
                    RGB_DIR, f"{out_frame:06d}.png"))

                # GT in LiDAR frame
                lidar_tf_world = lidar.get_transform()

                for v in cars:
                    pos_lidar = world_location_to_lidar_frame(
                        lidar_tf_world, v.get_transform().location)
                    mvec = (
                        pos_lidar - prev_pos[v.id]
                        if out_frame > 0
                        else np.array([0.0, 0.0, 0.0], dtype=np.float32)
                    )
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
                    print(
                        f"Wrote frame {out_frame}/{N_FRAMES-1}, lidar_points={pts.shape[0]}")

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

        # Destroy actors (reverse order)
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
