"""Simple Models program implementation"""

from program_base.program import Program


class SimpleModelsProgram(Program):
    """Simple Models program class implementation"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        print("Prepare program")

    def run(self):
        """
        Base run function for program class
        """
        super().run()
        print("Running custom program")
