"""vfile for vehicle object"""
from __future__ import annotations
from dataclasses import dataclass


@dataclass
class Vehicle:
    """
    Vehicle class that stores the id, position, motion vecotr and bounding box
    """
    vehicle_id: int = -1

    position_x: float = 0.0
    position_y: float = 0.0
    position_z: float = 0.0

    mvec_x: float = 0.0
    mvec_y: float = 0.0
    mvec_z: float = 0.0

    bbox_x_min: float = 0.0
    bbox_x_max: float = 1.0
    bbox_y_min: float = 0.0
    bbox_y_max: float = 1.0
    bbox_z_min: float = 0.0
    bbox_z_max: float = 1.0

    @classmethod
    def csv_header(cls) -> str:
        """
        creates a string representaiotn of the name of vehicle primitives
        """
        return ",".join(cls.__annotations__.keys())

    def csv_row(self) -> str:
        """
        creates a string representaiotn of the value of vehicle primitives
        """
        fields = self.__annotations__.keys()
        return ",".join(str(getattr(self, f)) for f in fields)
