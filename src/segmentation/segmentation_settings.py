"""Segmentation program settings"""
from pathlib import Path


# pylint: disable=R0903, R0902
class SegmentationSettings:
    """Segmentation settings class definition"""

    def __init__(self, settings: dict):
        self.model_type: str = settings["model_type"]
        self.data_root_dir: Path = Path(settings["data_root_dir"])
        self.batch_size: int = settings["batch_size"]
        self.num_workers: int = settings["num_workers"]
        self.train_size: float = settings["train_size"]
        self.logger: str = settings["logger"]
        self.max_epochs: int = settings["max_epochs"]
        self.precision: float = settings["precision"]
        self.neptune_project: str = settings.get("neptune_project", "")
        self.neptune_token: str = settings.get("neptune_token", "")
