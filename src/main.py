"""main function for lidar proccesing pipeline"""
from pathlib import Path
import argparse

from perception.detection import DetectorConfig, PerceptionDetector
from perception.tracking import TrackerConfig, NearestNeighborTracker
from perception.pipeline import PipelineConfig, PerceptionPipeline


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="""LiDAR Prosesing Pipeline""")
    p.add_argument("data_path", type=Path,
                   help="Directory containing .pcd files")
    p.add_argument("-o", "--output_path", type=Path,
                   default=Path("perception_results"))

    viz = p.add_mutually_exclusive_group()
    viz.add_argument("--vizs", action="store_true",
                     help="Visualize scene point cloud")
    viz.add_argument("--vizp", action="store_true",
                     help="Visualize processed/clustered moving points")

    return p


def main() -> None:
    """
    main function for pipeline general params set here, and hyper pararam
     tuning can be done
    """
    args = build_parser().parse_args()
    args.output_path.mkdir(parents=True, exist_ok=True)

    viz_mode = "none"
    if args.vizs:
        viz_mode = "scene"
    elif args.vizp:
        viz_mode = "processed"
    # play with config here
    detector = PerceptionDetector(
        DetectorConfig(
            voxel_size_pcd=0.25,

            plane_distance_threshold=0.04,
            plane_ransac_n=3,
            plane_num_iterations=1000,

            dbscan_eps=1.75,
            dbscan_min_points=5,

            warmup_frames=15,
            bootstrap_frames=5,
            bootstrap_min_frac=0.5,

            bg_alpha=0.20,
            bg_decay=0.985,

            moving_score_threshold=0.3,
        )
    )

    tracker = NearestNeighborTracker(
        TrackerConfig(max_distance=5.0))

    pipeline = PerceptionPipeline(
        data_path=args.data_path,
        output_path=args.output_path,
        detector=detector,
        tracker=tracker,
        cfg=PipelineConfig(viz_mode=viz_mode),
    )
    pipeline.run()


if __name__ == "__main__":
    main()
