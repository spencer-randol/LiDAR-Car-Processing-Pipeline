"""io helper functions"""
from __future__ import annotations
from pathlib import Path
from typing import Iterable

import open3d as o3d

from .models import Vehicle


class PointCloudIO:
    @staticmethod
    def load_point_cloud(path_to_cloud: Path) -> o3d.geometry.PointCloud:
        """
        reads a pcd file into a point cloud object

        Args:
            path_to_cloud: Path object to file
        Returns:
            point_cloud: o3d.geometry.PointCloud object
        """
        return o3d.io.read_point_cloud(path_to_cloud)

    @staticmethod
    def write_vehicles_csv(file: Path, vehicles: Iterable[Vehicle]) -> None:
        """
        writes vehicles to a csv file

        Args:
            file: path of file to write to
            vehicles: list of vehicle objects
        Returns:
            None
        """
        file.parent.mkdir(parents=True, exist_ok=True)
        with open(file, "w", encoding="utf-8") as f:
            f.write(Vehicle.csv_header() + "\n")
            for v in vehicles:
                f.write(v.csv_row() + "\n")
