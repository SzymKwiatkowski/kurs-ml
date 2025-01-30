"""Logger for programs"""

import logging


class ProgramLogger:
    """Program logger class definition"""

    @staticmethod
    def logger_name() -> str:
        """Define name for logging instance statically"""
        return "logger"

    @staticmethod
    def setup_custom_logger():
        """Create user defined logging instance"""
        formatter = logging.Formatter(fmt='%(asctime)s - %(levelname)s - %(module)s - %(message)s')

        handler = logging.StreamHandler()
        handler.setFormatter(formatter)

        logger = logging.getLogger(ProgramLogger.logger_name())
        logger.setLevel(logging.DEBUG)
        logger.addHandler(handler)

        logger.info("Logger set up finished!")

        return logger

    @staticmethod
    def get_logger() -> logging.Logger:
        """Get logger instance"""
        return logging.getLogger(ProgramLogger.logger_name())
