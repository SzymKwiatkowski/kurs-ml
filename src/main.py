"""Main script"""
import argparse

from utils.helpers import load_config, load_program, load_program_config


def main(args):
    """Main executable script"""
    config = load_config(args.config)
    area = config['PARAM']
    program_config = load_program_config(args.config, args.program)

    program = load_program(args.program, config=program_config)

    if program is None:
        print(f"No such a program exists as {args.program}!")
        return

    program.run()

    print(area)



if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        prog='ProgramName',
        description='What the program does',
        epilog='Text at the bottom of help')
    parser.add_argument('-c', '--config', action='store', default='./config.yaml')
    parser.add_argument('-p', '--program', action='store', default='start')

    args_parsed = parser.parse_args()
    main(args_parsed)
