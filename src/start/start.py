"""Start program class for presentation"""

from program_base.program import Program


class Start(Program):
    """Base class for programs"""

    def __init__(self, *args, **kwargs):
        super(Start, self).__init__(*args, **kwargs)
        print("Testing usage program")

    def run(self):
        """
        Base run function for program class
        """
        super(Start, self).run()
        print("Running custom program")
