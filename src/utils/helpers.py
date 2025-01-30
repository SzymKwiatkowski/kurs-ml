"""Module providing helpers for simple functionalities not related to business logic"""

from pathlib import Path
import yaml

from program_base.program import Program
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
    match selected_program:
        case "template":
            return Template(name=selected_program, config=config, base_settings=base_settings)
        case _:
            return Template(name=selected_program, config=config, base_settings=base_settings)
