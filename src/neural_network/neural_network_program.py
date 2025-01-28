"""Neural Network program implementation"""

from program_base.program import Program


class NeuralNetworkProgram(Program):
    """Neural Network program class implementation"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        print("Prepare program")

    def run(self):
        """
        Base run function for program class
        """
        super().run()
        print("Running custom program")
