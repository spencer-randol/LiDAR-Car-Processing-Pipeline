"""class for detecting vehcicles from itererative pcd files"""
from __future__ import annotations
from dataclasses import dataclass

import numpy as np
import open3d as o3d

from .models import Vehicle


@dataclass
class DetectorConfig:
    """
    data class with tunned hyper parametes

    Args:
        voxel_size_pcd: voxel size to down sample to in meters

        plane_distance_threshold: how close in meters a point must
             be to the ground plane to be considerd ground
        plane_ransac_n: how many times ran_sac is run
        plane_num_iterations: how meny planes to test per iteration

        dbscan_eps: radius in meters to consider points neighbors
        dbscan_min_points: number of neirghbors required to be
             core of cluster

        warmup_frames: frames where algorthm is warming up and
             detections are not made, for best results
             should be larger then the bootstrap period
        bootstrap_frames: first x frames where the model is built
             using boot strapping
        bootstrap_min_frac: occurance rate required in bootstrapping
         phase to be considerd background

        bg_alpha: how quickly a voxel background score rises in
             the exponation moving avrage function
        bg_decay: how quickly each frame scores shrink
             score *= decay
        moving_score_threshold: points below this threshold are considerd
            not background acoring to the model
    """
    voxel_size_pcd: float = 0.4

    plane_distance_threshold: float = 0.04
    plane_ransac_n: int = 3
    plane_num_iterations: int = 1000

    dbscan_eps: float = 1.75
    dbscan_min_points: int = 5

    warmup_frames: int = 15
    bootstrap_frames: int = 8
    bootstrap_min_frac: float = 0.5

    bg_alpha: float = 0.25
    bg_decay: float = 0.985

    moving_score_threshold: float = 0.55


class PerceptionDetector:
    """
    class for detection pipeline

    Args:
        cfg: DetectorConfig holding hyper parameters for scene
    """

    def __init__(self, cfg: DetectorConfig):
        self.cfg = cfg
        self._frame_idx: int = 0
        self._bg_score: dict[tuple[int, int, int], float] = {}
        self._bg_count: dict[tuple[int, int, int], int] = {}

        assert cfg.warmup_frames >= cfg.bootstrap_frames

    def detect(
        self,
        pcd: o3d.geometry.PointCloud,
        return_viz: bool = False,
        viz_mode: str = "scene",
    ) -> tuple[list[Vehicle], o3d.geometry.PointCloud | None]:
        """
        car detections algorthm

        built to detect cars on a road givin Lidar data looking at the road.
         the alg uses a 'warm up' period to build a dynamic background mapping.
         after the warm up period is finished it returns lists of 3d car
         objects.


        Steps:
            1.) downsample pcd
            2.) segment plane ground out
            3.) update background model
            if warm up done:
                4.) extract moving data
                5.) cluster into groups
                6.) build 3d car objects

        Args:
            pcd: lidar data in the form of point clouds
            return_viz: flag for vizulazation
            viz_mode: what should be vizuilized ("scene" or "processed")
        Returns:
            list[Vehicle] : list of 3d vehicle data using Vehicle dataclass
            o3d.geometry.PointCloud: point cloud data to be vizuilized or none
        """
        cfg = self.cfg

        # down sample
        pcd = pcd.voxel_down_sample(cfg.voxel_size_pcd)

        # remove ground
        _, inliers = pcd.segment_plane(
            distance_threshold=cfg.plane_distance_threshold,
            ransac_n=cfg.plane_ransac_n,
            num_iterations=cfg.plane_num_iterations,
        )
        nonground = pcd.select_by_index(inliers, invert=True)

        # update background model & get moving points
        self._update_background_model(nonground)
        moving_pcd = self._extract_moving_points(nonground)

        # warm up logic to get stable background
        vehicles = []
        labels = None
        if self._frame_idx > cfg.warmup_frames:
            # clustering and vehicle grouping
            labels = np.array(moving_pcd.cluster_dbscan(
                eps=cfg.dbscan_eps, min_points=cfg.dbscan_min_points))
            vehicles = self._clusters_to_vehicles(labels, moving_pcd)

        # vizulaizaton logic
        viz_pcd = None
        if return_viz:
            if viz_mode == "scene":
                viz_pcd = pcd
            elif viz_mode == "processed":
                if labels is not None:
                    viz_pcd = self._colorize_clusters(moving_pcd, labels)
                else:
                    viz_pcd = moving_pcd
            else:
                raise ValueError(f"Unknown viz_mode: {viz_mode}")

        return vehicles, viz_pcd

# -------------------------------------------------------- viz helper functions

    def _colorize_clusters(self,
                           moving_pcd: o3d.geometry.PointCloud,
                           labels: np.ndarray) -> o3d.geometry.PointCloud:
        """
        colors clusters

        colors all clusters orange and the background black to help vizualise
         the solution space

        Args:
            moving_pcd: Pointcloud data of clusters cars and background noise
            labels: array where index in array represents the index in
             cars_pcd and the value is the group it belongs to
        Returns:
            new o3d.geometry.PointCloud object with all clusters ass orenge
                and background as black
        """
        out = o3d.geometry.PointCloud(moving_pcd)
        n = len(labels)
        colors = np.zeros((n, 3), dtype=float)

        orange = np.array([1.0, 0.55, 0.0], dtype=float)
        black = np.array([0.0, 0.0, 0.0], dtype=float)

        for i, lab in enumerate(labels):
            colors[i] = orange if lab != -1 else black

        out.colors = o3d.utility.Vector3dVector(colors)
        return out

# ----------------------------------------- dynamic background helper functions

    def _voxel_keys(self, pts: np.ndarray, voxel: float) -> np.ndarray:
        """
        bins 3d pts into int voxel indicies

        bins 3d points into int voxel indicies by doing (point/ voxel_size)
         floord this is good to speed up computation by grouping points as
         well as proccsing noisy data

        Args:
            pts: (N,3) numpy array of 3d points
            voxel: voxel size in meters
        Returns:
            keys: (N,3) int voxel keys
        """
        return np.floor(pts / voxel).astype(np.int32)

    def _decay_bg_scores(self) -> None:
        """
        decays background confidence score

        multiplies each background confidence score by a the decay metric
         cfg.bg_decay, this allows the background model to forget objects
         that are no longer stationary. scores bellow .05 are forgotton to save
         space and computation
        """
        cfg = self.cfg
        for k in list(self._bg_score.keys()):
            s = self._bg_score[k] * cfg.bg_decay
            if s < 0.05:
                del self._bg_score[k]
            else:
                self._bg_score[k] = s

    def _bootstrap_background(self,
                              obs: set[tuple[int, int, int]]
                              ) -> None:
        """
        bootstrap background model

        For the first cfq bootstrap_frames evry time a point is
         in a voxel indicies increment the count. calcualte the
         point occurance rate and updated the model

        The model here is point occurnce rate > bootstrap_min_frac
         set that point to background

        Args:
            obs: (n,3) unique voxel indicies that have a point in them
        Returns:
            None
        """
        cfg = self.cfg

        for k in obs:
            self._bg_count[k] = self._bg_count.get(k, 0) + 1

        min_votes = max(2, int(cfg.bootstrap_min_frac * self._frame_idx))
        self._bg_score = {k: 1.0 for k,
                          c in self._bg_count.items() if c >= min_votes}

    def _update_background_model(self,
                                 nonground: o3d.geometry.PointCloud
                                 ) -> None:
        """updates the dynamic background model

        for the first frames, uses a bootstrap vote method to build
        the a good starting background, after this phase is over uses
        a decay and exponential moving avrage model to build the
        dynamic background model

        Args:
            nonground: nonground pointclouds for current frame
        Returns:
            Nothing
        """
        cfg = self.cfg
        self._frame_idx += 1
        pts = np.asarray(nonground.points)

        # if no points decay and return updated
        if pts.size == 0:
            self._decay_bg_scores()
            return

        # convert pts into 3d voxel bin indicies
        keys = self._voxel_keys(pts, cfg.voxel_size_pcd)
        # TODO speed up bottle neck
        obs = {tuple(k) for k in keys}

        # bootstrap voting for first frames
        if self._frame_idx <= cfg.bootstrap_frames:
            self._bootstrap_background(obs)
            return

        # decay & exponetion moving avrage
        self._decay_bg_scores()
        a = cfg.bg_alpha
        for k in obs:
            prev = self._bg_score.get(k, 0.0)
            self._bg_score[k] = prev * (1.0 - a) + a * 1.0

# ------------------------------------------------- clustering helper functions

    def _extract_moving_points(self,
                               point_cloud: o3d.geometry.PointCloud
                               ) -> o3d.geometry.PointCloud:
        """
        Extracts moving points using the background model

        takes a pcd data and converts it to points, then takes
         the model and creates a mask using thresholding,
         applies the mask to the points of the pcd data allowing
         points bellow the tresh hold aka moving points thru
         converting it back to a point cloud

        Args:
            point_cloud: background and forground pcd with ground removed
        Returns:
            point_cloud: data of only moving object from background
        """
        cfg = self.cfg
        pts = np.asarray(point_cloud.points)
        out = o3d.geometry.PointCloud()

        if pts.size == 0:
            out.points = o3d.utility.Vector3dVector(np.empty((0, 3)))
            return out

        keys = self._voxel_keys(pts, cfg.voxel_size_pcd)
        # TODO speed up bottle neck
        scores = np.array([self._bg_score.get(tuple(k), 0.0)
                          for k in keys], dtype=np.float32)
        moving_mask = scores < cfg.moving_score_threshold
        moving_pts = pts[moving_mask]

        out.points = o3d.utility.Vector3dVector(moving_pts)
        return out

    def _clusters_to_vehicles(self,
                              clusters_lab: np.ndarray,
                              moving_pcd: o3d.geometry.PointCloud
                              ) -> list[Vehicle]:
        """
        converts clusters to vehicle objects

        takas pcd data and acompning numpy array representing the label of
         a givin pcd point. groups these points by matching label and creates
         vehicle objects with no velocity vetcor and a genaric id

        Args:
            clusters_lab: [n] label for pcd at givin index
            moving_pcd: n point pcd cloud matching with labels
        Returns:
            list[Vehicle]: list of vehicle objects
        """
        vehicles: list[Vehicle] = []
        unique_labels = np.unique(clusters_lab[clusters_lab != -1])
        moving_points = np.asarray(moving_pcd.points)

        for label in unique_labels:
            mask = clusters_lab == label
            cluster_pts = moving_points[mask]
            if len(cluster_pts) == 0:
                continue

            center = cluster_pts.mean(axis=0)
            aabb = o3d.geometry.AxisAlignedBoundingBox.create_from_points(
                o3d.utility.Vector3dVector(cluster_pts)
            )
            min_b = aabb.get_min_bound()
            max_b = aabb.get_max_bound()

            vehicles.append(
                Vehicle(
                    vehicle_id=-1,
                    position_x=float(center[0]),
                    position_y=float(center[1]),
                    position_z=float(center[2]),
                    bbox_x_min=float(min_b[0]),
                    bbox_x_max=float(max_b[0]),
                    bbox_y_min=float(min_b[1]),
                    bbox_y_max=float(max_b[1]),
                    bbox_z_min=float(min_b[2]),
                    bbox_z_max=float(max_b[2]),
                )
            )
        return vehicles
