"""
Detector Factory
Instantiates detectors based on configuration settings (YOLOv8n / legacy aliases / Mock).
"""

from typing import Dict, Any, Optional
from .base import BaseDetector
from .yolo26_detector import YOLOv8Detector, MockDetector


class DetectorFactory:
    """Factory for creating object detector instances."""

    @staticmethod
    def create_detector(detector_type: str = "yolov8", config: Optional[Dict[str, Any]] = None) -> BaseDetector:
        detector_type = (detector_type or "yolov8").lower()
        if detector_type in ("yolo26", "yolo", "yolov8", "ultralytics"):
            return YOLOv8Detector(config)
        elif detector_type in ("mock", "test"):
            return MockDetector(config)
        else:
            raise ValueError(f"Unknown detector type: {detector_type}. Supported: 'yolov8', 'yolo26' (legacy), 'mock'")
