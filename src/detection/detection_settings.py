"""Detection program settings"""
from pathlib import Path


# pylint: disable=R0903
class DetectionSettings:
    """Detection settings class definition"""

    def __init__(self, settings: dict):
        self.model_type: str = settings["model_type"]
        self.data_path: Path = Path(settings["data_path"])
        self.batch_size: int = settings["batch_size"]
        self.epochs: int = settings["epochs"]
