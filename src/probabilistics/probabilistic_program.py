"""Probabilistic program implementation"""

from program_base.program import Program


class ProbabilisticProgram(Program):
    """Probabilistic program implementation"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        print("Preparing program")

    def run(self):
        """
        Base run function for program class
        """
        super().run()
        print("Running custom program")
