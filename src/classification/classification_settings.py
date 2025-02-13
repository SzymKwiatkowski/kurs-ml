"""Classification program settings"""

from pathlib import Path


# pylint: disable=R0903,R0902
class ClassificationSettings:
    """Classification settings class definition"""

    def __init__(self, settings: dict):
        self.model_name: str = settings["model_name"]
        self.data_path: Path = Path(settings["data_path"])
        self.neptune_token: str = settings.get("neptune_token", "")
        self.neptune_project: str = settings.get("neptune_project", "")
        self.epochs: int = settings.get("epochs")
        self.batch_size: int = settings.get("batch_size")
        self.logger: str = settings.get("logger")
        self.dataset_name: str = settings.get("dataset_name")
