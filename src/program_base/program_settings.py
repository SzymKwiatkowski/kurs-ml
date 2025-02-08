"""Definition for settings form for each program"""


# pylint: disable=R0903
class ProgramSettings:
    """Settings template class"""

    def __init__(self, settings: dict[str, str]):
        self.tracking_uri: str = settings["tracking_uri"]
        self.use_mlflow: bool = bool(settings["use_mlflow"])
