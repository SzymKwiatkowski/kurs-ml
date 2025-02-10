"""Module providing helpers for simple functionalities not related to business logic"""

from pathlib import Path
from typing import Type, Dict

import yaml

from classification import ClassificationProgram as Cp, ClassificationProgram
from encoder import EncoderProgram as Ep, EncoderProgram
from neural_network import NeuralNetworkProgram as Nnp, NeuralNetworkProgram
from probabilistics import ProbabilisticProgram as Pp
from program_base import Program
from program_base.program import Program as P
from segmentation import SegmentationProgram as Sp, SegmentationProgram
from simple_models import SimpleModelsProgram as Smp, SimpleModelsProgram
from template import Template as T, Template
from detection import DetectionProgram as Dp


def load_config(path: Path) -> dict:
    """
    :param path: path to config file
    :rtype: dictionary of parameters specified in yaml file
    """
    with open(path, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    return config["config"]


def load_program_config(path: Path, program: str) -> dict:
    """
    :param program: program name
    :param path: path to config file
    :rtype: dictionary of parameters specified in yaml file
    """
    with open(path, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    return config.get(program, {})


def load_program(selected_program: str, config, base_settings) -> P:
    """
    :param config: configuration for program
    :param selected_program: string with specified program to prepare
    :rtype: program class ready for execution
    """
    defined_type = program_selector().get(selected_program, T)

    return defined_type(name=selected_program, config=config, base_settings=base_settings)


def program_selector() -> dict[str, Type[
    Template | NeuralNetworkProgram | Pp | SegmentationProgram |
    SimpleModelsProgram | ClassificationProgram | EncoderProgram | Dp]]:
    """Return dictionary selector for program selection purposes"""
    return {
        "template": T,
        "probabilistic": Pp,
        "simple_models": Smp,
        "neural_network": Nnp,
        "classification": Cp,
        "segmentation": Sp,
        "detection": Dp,
        "encoder": Ep
    }
