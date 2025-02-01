"""Neural Network program settings"""


# pylint: disable=R0903
class NeuralNetworkSettings:
    """Neural Network settings class definition"""

    def __init__(self, settings: dict):
        self.model_type: str = settings["model_type"]
        self.run_select: str = settings.get("selected_run", "lightning")
