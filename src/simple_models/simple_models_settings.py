"""Simple Models program settings"""


# pylint: disable=R0903
class SimpleModelsSettings:
    """Simple Models settings class definition"""

    def __init__(self, settings: dict):
        self.model_type: str = settings["model_type"]
