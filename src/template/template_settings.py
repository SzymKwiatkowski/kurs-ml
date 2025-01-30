"""Template program settings"""


# pylint: disable=R0903
class TemplateSettings:
    """Template settings class definition"""

    def __init__(self, settings: dict):
        self.model_type: str = settings["model_type"]
