import graypy
import logging
import sys
from pathlib import Path

from loguru import logger
from mpi4py import MPI

from httomo import globals


class _ReconstructionLogHandler(logging.Handler):
    """Forward backend reconstruction messages to HTTomo's sinks on rank zero."""

    def emit(self, record):
        if MPI.COMM_WORLD.rank != 0:
            return
        try:
            level = logger.level(record.levelname).name
        except ValueError:
            level = record.levelno
        logger.log(level, record.getMessage())


def _configure_reconstruction_logging():
    backend_logger = logging.getLogger("httomolibgpu.recon.algorithm")
    if not any(
        isinstance(handler, _ReconstructionLogHandler)
        for handler in backend_logger.handlers
    ):
        backend_logger.addHandler(_ReconstructionLogHandler())
    backend_logger.setLevel(logging.DEBUG)


def setup_logger(out_path: Path):
    concise_logfile_path = out_path / "user.log"
    verbose_logfile_path = out_path / "debug.log"
    logger.remove(0)
    # Concise logs displayed in terminal
    logger.add(sink=sys.stdout, level="INFO", colorize=True, format="{message}")
    # Concise logs written to file
    logger.add(
        sink=concise_logfile_path, level="INFO", colorize=False, format="{message}"
    )
    # Verbose logs written to file
    logger.add(sink=verbose_logfile_path, level="DEBUG", colorize=False, enqueue=True)
    # Verbose logs sent to syslog server in GELF format
    syslog_handler = graypy.GELFTCPHandler(globals.SYSLOG_SERVER, globals.SYSLOG_PORT)
    logger.add(sink=syslog_handler, level="DEBUG", colorize=False)
    _configure_reconstruction_logging()
