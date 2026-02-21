"""file for tracking vehciles acrossed frames"""
from __future__ import annotations
from dataclasses import dataclass

import numpy as np
from .models import Vehicle


@dataclass
class TrackerConfig:
    """
    tracker config

    Args:
        max_distance: maximum distance between frams to be considerd the same
             vehicle
    """
    max_distance: float = 5.0


class NearestNeighborTracker:
    """
    Tracker class used for nearest neighbor tracking and storing the
     last known state of an vehicle
    Args:
        cfg: config
    """

    def __init__(self, cfg: TrackerConfig):
        self.cfg = cfg
        # last-known state per tracked item (order is internal)
        self.tracks: list[Vehicle] = []

    def update(self, detections: list[Vehicle]) -> list[Vehicle]:
        """
        updates last know vehciles and returns tracking for frame

        trackes vechiles be using a greedy nearest-nierghbor matching
         aproach and updates the last know state of vehciles,
         as well as calcualtes the 3d velocity of vechiles if
         previues found

        steps:
            1.) calculate the distance between cur and all previus vechiles
            2.) for the closest within max distance threshold and not assigned:
                update the motion vector and set the old vehicle to new
            3.) if no closest then treat it as a new vehcile


        Args:
            detections: next frame of collected vehciles from detection
        Returns:
            list[Vehicle]: decteions list updated with ids and velocitys
        """
        # First frame with detections: assign ids 0..n-1
        if not self.tracks and detections:
            for i, v in enumerate(detections):
                v.vehicle_id = i
            self.tracks = list(detections)
            return detections

        matched_prev_indices: set[int] = set()
        next_id = (max((v.vehicle_id for v in self.tracks), default=-1) + 1)

        prev_positions = np.array(
            [[v.position_x, v.position_y, v.position_z] for v in self.tracks],
            dtype=float,
        ) if self.tracks else np.zeros((0, 3), dtype=float)

        for cur in detections:
            cur_pos = np.array(
                [cur.position_x, cur.position_y, cur.position_z], dtype=float)

            if len(prev_positions) == 0:
                cur.vehicle_id = next_id
                next_id += 1
                self.tracks.append(cur)
                prev_positions = np.vstack([prev_positions, cur_pos])
                continue

            distances = np.linalg.norm(prev_positions - cur_pos, axis=1)
            idx_sorted = np.argsort(distances)

            assigned = False
            for idx in idx_sorted:
                if distances[idx] > self.cfg.max_distance:
                    break
                if idx in matched_prev_indices:
                    continue

                prev = self.tracks[idx]
                cur.vehicle_id = prev.vehicle_id

                cur.mvec_x = cur.position_x - prev.position_x
                cur.mvec_y = cur.position_y - prev.position_y
                cur.mvec_z = cur.position_z - prev.position_z

                self.tracks[idx] = cur
                matched_prev_indices.add(idx)
                assigned = True
                break

            if not assigned:
                cur.vehicle_id = next_id
                next_id += 1
                self.tracks.append(cur)
                prev_positions = np.vstack([prev_positions, cur_pos])
        return detections
