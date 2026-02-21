import argparse
from pathlib import Path
import json

import numpy as np
import pandas as pd

# ----------------------------
# LiDAR visibility parameters
# ----------------------------
LIDAR_RANGE = 80.0
LIDAR_UPPER_FOV_DEG = 10.0
LIDAR_LOWER_FOV_DEG = -30.0
WARMUP = 15

LIDAR_UPPER_FOV = np.deg2rad(LIDAR_UPPER_FOV_DEG)
LIDAR_LOWER_FOV = np.deg2rad(LIDAR_LOWER_FOV_DEG)

parser = argparse.ArgumentParser()
parser.add_argument("gt_file", type=Path, default=Path("ground_truth.csv"))
parser.add_argument("pred_dir", type=Path, default=Path("perception_results"))
args = parser.parse_args()

try:
    gt = pd.read_csv(args.gt_file)
except FileNotFoundError:
    print("Ground truth file not found at: ", args.gt_file)
    raise SystemExit(1)

if not args.pred_dir.is_dir():
    print("Predictions directory not found at: ", args.pred_dir)
    raise SystemExit(1)
elif len(list(args.pred_dir.glob("*.csv"))) == 0:
    print("No CSV files found in", args.pred_dir)
    raise SystemExit(1)

start_index = int(gt["Frame"].min())
end_index = int(gt["Frame"].max())
FPS = None
with open(f"{args.pred_dir}/fps.json", "r", encoding="utf-8") as f:
    metris = json.load(f)
FPS = metris['fps']

# ----------------------------
# Helpers
# ----------------------------
def Find_3D_Distance(pos_a, pos_b):
    return np.sqrt(
        (pos_a[0] - pos_b[0]) ** 2
        + (pos_a[1] - pos_b[1]) ** 2
        + (pos_a[2] - pos_b[2]) ** 2
    )


def Find_MVec_Diff(mvec_a, mvec_b):
    d = np.array(mvec_a, dtype=float) - np.array(mvec_b, dtype=float)
    return float(np.linalg.norm(d))


def Find_Nearest_Neighbor(pose, set_of_poses):
    min_dist = float("inf")
    min_index = -1
    for i in range(len(set_of_poses)):
        dist = Find_3D_Distance(pose, set_of_poses[i])
        if dist < min_dist:
            min_dist = dist
            min_index = i
    return min_dist, min_index


def Get_Position_Score(dist):
    if dist < 1.0:
        return 4.0
    elif dist < 1.5:
        return 3.8
    elif dist < 3.0:
        return 3.0
    else:
        return 0.0


def Get_MVec_Score(mvec_dist):
    if mvec_dist < 0.5:
        return 3.0
    elif mvec_dist < 1.0:
        return 2
    elif mvec_dist < 1.5:
        return 1.5
    else:
        return 0.0


def lidar_visible_row(row) -> bool:
    """
    Visibility gating in LiDAR SENSOR frame:
    - within range
    - within vertical FoV (elevation angle)
    """
    x = float(row["Pos_X"])
    y = float(row["Pos_Y"])
    z = float(row["Pos_Z"])

    r = np.sqrt(x * x + y * y + z * z)
    if r > LIDAR_RANGE:
        return False

    xy = np.sqrt(x * x + y * y)
    elev = np.arctan2(z, xy + 1e-9)
    return (LIDAR_LOWER_FOV <= elev <= LIDAR_UPPER_FOV)


# ----------------------------
# Scoring weights
# ----------------------------
POSITION_SCORE_PERCENTAGE = 40
MVEC_SCORE_PERCENTAGE = 30
BBOX_SCORE_PERCENTAGE = 10
FPS_SCORE_PERCENTAGE = 20
TOTAL_PERCENTAGE = POSITION_SCORE_PERCENTAGE + \
    MVEC_SCORE_PERCENTAGE + BBOX_SCORE_PERCENTAGE + \
    FPS_SCORE_PERCENTAGE

# ----------------------------
# Totals (dynamic max per frame after GT visibility filter)
# ----------------------------
position_frame_score = []
mvec_frame_score = []
bbox_frame_score = []
frame_score = []

position_frame_max = []
mvec_frame_max = []
bbox_frame_max = []
frame_max = []

for frame_number in range(start_index, end_index + 1):
    if frame_number < WARMUP:
        continue
    csv_file = args.pred_dir / f"{frame_number}.csv"
    try:
        pred_frame = pd.read_csv(csv_file)
    except FileNotFoundError:
        pred_frame = pd.DataFrame()

    gt_frame = gt[gt["Frame"] == frame_number]

    # filter GT by LiDAR visibility
    if not gt_frame.empty:
        gt_frame = gt_frame[gt_frame.apply(lidar_visible_row, axis=1)]

    visible_gt_count = int(gt_frame.shape[0])

    # Dynamic max scores based on what is actually "visible"
    max_pos = 4.0 * visible_gt_count
    max_mvec = 3.0 * visible_gt_count
    max_bbox = 1.0 * visible_gt_count
    max_total = max_pos + max_mvec + max_bbox

    position_frame_max.append(max_pos)
    mvec_frame_max.append(max_mvec)
    bbox_frame_max.append(max_bbox)
    frame_max.append(max_total)

    if visible_gt_count == 0:
        position_frame_score.append(0.0)
        mvec_frame_score.append(0.0)
        bbox_frame_score.append(0.0)
        frame_score.append(0.0)
        print(
            f"frame [{frame_number}], score: 0.00/0 (no visible GT vehicles)")
        continue

    pos_score = 0.0
    mvec_score = 0.0
    bbox_score = 0.0

    # Track extra predictions (false detections)
    false_detections = 0
    if pred_frame.shape[0] > gt_frame.shape[0]:
        false_detections = int(pred_frame.shape[0] - gt_frame.shape[0])

    # If no predictions
    if pred_frame.empty:
        position_frame_score.append(0.0)
        mvec_frame_score.append(0.0)
        bbox_frame_score.append(0.0)
        frame_score.append(0.0)
        print(
            "frame [{}], score: {:.2f}/{:.2f}, pos: {:.2f}/{:.2f}, mvec: {:.2f}/{:.2f}, bbox: {:.2f}/{:.2f}".format(
                frame_number,
                0.0,
                max_total,
                0.0,
                max_pos,
                0.0,
                max_mvec,
                0.0,
                max_bbox,
            )
        )
        continue

    # Build GT pose/mvec lists
    gt_poses = []
    gt_mvecs = []
    for _, row in gt_frame.iterrows():
        gt_poses.append([row["Pos_X"], row["Pos_Y"], row["Pos_Z"]])
        gt_mvecs.append([row["MVec_X"], row["MVec_Y"], row["MVec_Z"]])

    # Build pred pose/mvec lists
    pred_poses = []
    pred_mvecs = []
    for _, row in pred_frame.iterrows():
        pred_poses.append(
            [row["position_x"], row["position_y"], row["position_z"]])
        pred_mvecs.append([row["mvec_x"], row["mvec_y"], row["mvec_z"]])

    # Nearest-neighbor assignment
    pred_counter = 0
    while pred_counter < len(pred_poses) and len(gt_poses) > 0:
        dist, index = Find_Nearest_Neighbor(pred_poses[pred_counter], gt_poses)
        if index == -1:
            pred_counter += 1
            continue
        mvec_dist = Find_MVec_Diff(pred_mvecs[pred_counter], gt_mvecs[index])
        pos_score += Get_Position_Score(dist)
        mvec_score += Get_MVec_Score(mvec_dist)
        bbox_score += 1.0
        gt_poses.pop(index)
        gt_mvecs.pop(index)
        pred_counter += 1

    # Penalize false detections
    if false_detections > 0:
        print("False detections: ", false_detections)
        pos_score -= false_detections * 2.0
        mvec_score -= false_detections * 1.5
        bbox_score -= false_detections * 0.5

    pos_score = max(pos_score, 0.0)
    mvec_score = max(mvec_score, 0.0)
    bbox_score = max(bbox_score, 0.0)

    position_frame_score.append(pos_score)
    mvec_frame_score.append(mvec_score)
    bbox_frame_score.append(bbox_score)

    total_score = pos_score + mvec_score + bbox_score
    frame_score.append(total_score)

    print(
        "frame [{}], score: {:.2f}/{:.2f}, pos: {:.2f}/{:.2f}, mvec: {:.2f}/{:.2f}, bbox: {:.2f}/{:.2f}".format(
            frame_number,
            total_score,
            max_total,
            pos_score,
            max_pos,
            mvec_score,
            max_mvec,
            bbox_score,
            max_bbox,
        )
    )

print("***************")
print("***************")

# Totals (ignore frames where max was 0 automatically)
MAX_POSITION_SCORE = float(sum(position_frame_max))
MAX_MVEC_SCORE = float(sum(mvec_frame_max))
MAX_BBOX_SCORE = float(sum(bbox_frame_max))
MAX_SCORE = float(sum(frame_max))


def safe_pct(score_sum, max_sum, pct):
    if max_sum <= 0:
        return 0.0
    return (score_sum / max_sum) * pct


pos_out = safe_pct(sum(position_frame_score),
                   MAX_POSITION_SCORE, POSITION_SCORE_PERCENTAGE)
mvec_out = safe_pct(sum(mvec_frame_score),
                    MAX_MVEC_SCORE, MVEC_SCORE_PERCENTAGE)
bbox_out = safe_pct(sum(bbox_frame_score),
                    MAX_BBOX_SCORE, BBOX_SCORE_PERCENTAGE)
total_out = safe_pct(sum(frame_score), MAX_SCORE, TOTAL_PERCENTAGE)

fps_score = min((FPS/20), 1) * FPS_SCORE_PERCENTAGE
total_out += fps_score

print(f"Position score: {pos_out:.2f} / {POSITION_SCORE_PERCENTAGE}")
print(f"MVec score:     {mvec_out:.2f} / {MVEC_SCORE_PERCENTAGE}")
print(f"BBox score:     {bbox_out:.2f} / {BBOX_SCORE_PERCENTAGE}")
print(f"FPS score:     {fps_score:.2f} / {FPS_SCORE_PERCENTAGE}")
print(f"Total score:    {total_out:.2f} / {TOTAL_PERCENTAGE}")