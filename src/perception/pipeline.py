"""file for pipeline class"""
from dataclasses import dataclass
from pathlib import Path
from tqdm.auto import trange
import time
import json

from perception.io_utils import PointCloudIO
from perception.visualize import CloudVisualizer
from perception.detection import PerceptionDetector
from perception.tracking import NearestNeighborTracker


@dataclass
class PipelineConfig:
    """
    config for pipeline

    Args:
        viz_mode: "none","scene" or "processed"
    """
    viz_mode: str = "none"


class PerceptionPipeline:
    """
    class for proccesing pipeline

    steps:
        read point clouds in
        for each point cloud:
            1.) run detection
            2.) run tracking on vehicles
            3.) output pcd to csv
    """

    def __init__(self, data_path: Path, output_path: Path,
                 detector: PerceptionDetector, tracker: NearestNeighborTracker,
                 cfg: PipelineConfig, io: PointCloudIO | None = None):
        self.data_path = data_path
        self.output_path = output_path
        self.detector = detector
        self.tracker = tracker
        self.cfg = cfg
        self.io = io or PointCloudIO()
        self.vis = CloudVisualizer(enabled=(cfg.viz_mode != "none"))

    def run(self) -> None:
        """
        runs pipeline

        steps:
            read point clouds in
            for each point cloud:
                1.) run detection
                2.) run tracking on vehicles
                3.) output pcd to csv
        """
        pcd_files = sorted(self.data_path.glob(
            "*.pcd"), key=lambda p: int(p.stem))
        if not pcd_files:
            raise FileNotFoundError(
                f"No .pcd files found in: {self.data_path}")
        start_time = time.time()
        for i in trange(len(pcd_files), desc="Processing Frames"):
            pcd_path = pcd_files[i]
            pcd = self.io.load_point_cloud(pcd_path)

            vehicles, viz_pcd = self.detector.detect(
                pcd,
                return_viz=(self.cfg.viz_mode != "none"),
                viz_mode=("scene" if self.cfg.viz_mode ==
                          "scene" else "processed"),
            )
            vehicles = self.tracker.update(vehicles)

            if self.cfg.viz_mode != "none" and viz_pcd is not None:
                self.vis.update(viz_pcd)

            out_csv = self.output_path / f"{pcd_path.stem}.csv"
            self.io.write_vehicles_csv(out_csv, vehicles)
        fps = len(pcd_files)/(time.time() - start_time)

        out = {"fps": fps, "frames": len(pcd_files)}
        with open(f"{self.output_path}/fps.json", "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)

        self.vis.close()
