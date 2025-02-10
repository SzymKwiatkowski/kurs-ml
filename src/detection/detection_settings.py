"""Detection program settings"""
from pathlib import Path


# pylint: disable=R0903
class DetectionSettings:
    """Detection settings class definition"""

    def __init__(self, settings: dict):
        self.data_path: Path = Path(settings["data_path"])
        self.batch_size: int = int(settings["batch_size"])
        self.epochs: int = int(settings["epochs"])
