"""Start program class for presentation"""

from program_base.program import Program
from template.template_settings import TemplateSettings


class Template(Program):
    """Base class for programs"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.settings = self.bind_settings(TemplateSettings)
        print(self.settings.model_type)

    def run(self):
        """
        Base run function for program class
        """
        super().run()
        print("Running custom program")
