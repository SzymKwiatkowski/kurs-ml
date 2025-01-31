"""Module providing helpers for simple functionalities not related to business logic"""

from pathlib import Path
from typing import Type

import yaml

from classification import ClassificationProgram
from encoder import EncoderProgram
from neural_network import NeuralNetworkProgram
from probabilistics import ProbabilisticProgram
from program_base.program import Program
from segmentation import SegmentationProgram
from simple_models import SimpleModelsProgram
from template import Template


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


def load_program(selected_program: str, config, base_settings) -> Program:
    """
    :param config: configuration for program
    :param selected_program: string with specified program to prepare
    :rtype: program class ready for execution
    """
    defined_type = program_selector().get(selected_program, Template)

    return defined_type(name=selected_program, config=config, base_settings=base_settings)


def program_selector() -> dict[str, Type[
    Template | NeuralNetworkProgram |
    ProbabilisticProgram | SegmentationProgram |
    SimpleModelsProgram | ClassificationProgram | EncoderProgram]]:
    """Return dictionary selector for program selection purposes"""
    return {
        "template": Template,
        "probabilistic": ProbabilisticProgram,
        "simple_models": SimpleModelsProgram,
        "neural_network": NeuralNetworkProgram,
        "classification": ClassificationProgram,
        "segmentation": SegmentationProgram,
        "encoder": EncoderProgram
    }
