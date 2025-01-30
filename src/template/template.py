"""Start program class for presentation"""

from program_base.program import Program


class Template(Program):
    """Base class for programs"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        print("Testing usage program")

    def run(self):
        """
        Base run function for program class
        """
        super().run()
        print("Running custom program")
