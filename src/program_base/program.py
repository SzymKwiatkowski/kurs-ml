"""Program class definition"""

import mlflow

from program_base.program_settings import ProgramSettings


class Program:
    """
    Program base class definition
    """

    def __init__(self, *args, **kwargs):
        self._name: str = kwargs["name"].upper()
        self._base_settings: ProgramSettings = ProgramSettings(kwargs["base_settings"])
        self._settings_raw = kwargs["config"]
        print(f"{self._name} program instance created")
        print(f"Using args {args}")
        if not self._base_settings.use_mlflow:
            return
        mlflow.set_tracking_uri(self._base_settings.tracking_uri)
        mlflow.set_experiment(experiment_name=self._name)

    def run(self):
        """
        Program base run method definition
        """
        print(f"{self._name} program instance started running")

    def bind_settings(self, settings_type: type):
        """Bind setting for provided class"""
        return settings_type(self._settings_raw)
