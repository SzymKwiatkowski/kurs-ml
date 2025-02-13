"""Model Assembler module"""
from torch import nn


def get_model(image_size, out_features) -> nn.Sequential:
    """
    :param image_size: input image size
    :param out_features: output features
    :return: neural network pytorch model
    """
    return nn.Sequential(
        # Warstwa "spłaszczająca", która odpowiada za rozwinięcie wszystkich
        # wymiarów tensora wejściowego do jednowymiarowego,
        # ciągłego wektora. Wymagana ze względu na kolejną warstwę.
        nn.Flatten(),

        # Warstwa w pełni połączona - musi przyjąć in_features (tutaj: rozmiar obrazu)
        # wartości i zwrócić out_features wartości
        nn.Linear(in_features=image_size, out_features=512),
        # Warstwa, która warstwą nie jest - aplikuje jedynie funkcję aktywacji ReLU.
        # Argument inplace=True jest optymalizacją - modyfikuje tensor,
        # który otrzymuje zamiast tworzyć nowy.
        nn.ReLU(inplace=True),

        nn.Linear(in_features=512, out_features=256),
        nn.ReLU(inplace=True),

        nn.Linear(in_features=256, out_features=128),
        nn.ReLU(inplace=True),

        # Wartwa "końcowa", mająca tyle jednostek ile przewidywanych klas
        nn.Linear(in_features=128, out_features=out_features),
        # NIE używamy funkcji aktywacji softmax, która normalizuje
        # wyjścia sieci tak, że sumują się one do 1, a wartości poszczególnych jednostek
        # możemy traktować jako prawdopodobieństwa klas.
        # Podczas uczenia softmax zastosuje za nas funkcja kosztu "CrossEntropyLoss",
        # jednak należy pamiętać
        # że ostatecznie wyjścia sieci nie będą znormalizowane.
    )
