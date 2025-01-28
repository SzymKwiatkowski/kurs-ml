"""Program class definition"""


class Program:
    """
    Program base class definition
    """

    def __init__(self, *args, **kwargs):
        self.__name__ = kwargs["name"].upper()
        print(f"{self.__name__} program instance created")
        print(f"Using args {args}")

    def run(self):
        """
        Program base run method definition
        """
        print(f"{self.__name__} program instance started running")
