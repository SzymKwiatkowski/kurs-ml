"""Simple Models program settings"""

from pathlib import Path


# pylint: disable=R0903
class SimpleModelsSettings:
    """Simple Models settings class definition"""

    def __init__(self, settings: dict):
        self._data_dir: Path = Path(settings["data_dir"])
        self._data: Path = Path(settings["data"])
        self._train_data_file: Path = Path(settings["train_data_file"])
        self._test_data_file: Path = Path(settings["test_data_file"])
        self.train_data_path = self._data_dir / self._data / self._train_data_file
        self.test_data_path = self._data_dir / self._data / self._test_data_file
