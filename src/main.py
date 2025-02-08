"""Main script"""
import argparse
import os

from program_base import Program as Prog
from utils import load_config, load_program, load_program_config
from custom_logging import ProgramLogger as Pl


def main(args):
    """Main executable script"""
    config = load_config(args.config)
    program_config = load_program_config(args.config, args.program)
    Pl.setup_custom_logger()

    program = load_program(args.program, config=program_config, base_settings=config)

    run_program(program)


def run_program(program: Prog):
    """Run program wrapper"""
    program.run()

    print('─' * 30)
    print("Program Finished!")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        prog='ProgramRunner',
        description='What the program does',
        epilog='Text at the bottom of help')
    parser.add_argument('-c', '--config', action='store', default='../config.yaml')
    parser.add_argument('-p', '--program', action='store', default='template')

    args_parsed = parser.parse_args()
    main(args_parsed)
