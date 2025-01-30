"""Main script"""
import argparse
import os

from program_base import Program
from utils.helpers import load_config, load_program, load_program_config


def main(args):
    """Main executable script"""
    config = load_config(args.config)
    program_config = load_program_config(args.config, args.program)

    program = load_program(args.program, config=program_config)

    if program is None:
        print(f"No such a program exists as {args.program}!")
        return

    program.run()


def run_program(program: Program):
    """Run program wrapper"""
    program.run()

    term_size = os.get_terminal_size()
    print('=' * term_size.columns)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        prog='ProgramName',
        description='What the program does',
        epilog='Text at the bottom of help')
    parser.add_argument('-c', '--config', action='store', default='./config.yaml')
    parser.add_argument('-p', '--program', action='store', default='template')

    args_parsed = parser.parse_args()
    main(args_parsed)
