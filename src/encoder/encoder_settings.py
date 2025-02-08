"""Encoder program settings"""
from pathlib import Path


# pylint: disable=R0903
class EncoderSettings:
    """Encoder settings class definition"""

    def __init__(self, settings: dict):
        self.model_type: str = settings["model_type"]
        self.max_epochs: int = settings["max_epochs"]
        self.logger: str = settings["logger"]
        self.neptune_project: str = settings.get("neptune_project", "")
        self.neptune_token: str = settings.get("neptune_token", "")
        self.data_path: Path = Path(settings["data_path"])
