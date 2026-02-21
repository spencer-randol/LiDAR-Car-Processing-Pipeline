""" """
from __future__ import annotations
import open3d as o3d


class CloudVisualizer:
    """
    vizualizer for point cloud data

    Args:
        enabled: to create window or not
        width: pixel width
        height pixel height
    """

    def __init__(self, enabled: bool, width: int = 800, height: int = 600):
        self.enabled = enabled
        self._vis = None

        if enabled:
            self._vis = o3d.visualization.Visualizer()
            self._vis.create_window(width=width, height=height)

    def update(self, pcd: o3d.geometry.PointCloud) -> None:
        """
        clears the old frame and puts up the new frame

        Args:
            pcd: pointcloud data to display
        Returns:
            None
        """
        if not self.enabled or self._vis is None:
            return
        self._vis.clear_geometries()
        self._vis.add_geometry(pcd)
        self._vis.poll_events()
        self._vis.update_renderer()

    def close(self) -> None:
        """destroys the window"""
        if self._vis is not None:
            self._vis.destroy_window()
            self._vis = None
