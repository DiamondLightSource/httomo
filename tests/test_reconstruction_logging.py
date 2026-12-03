"""Backend padding messages should reach HTTomo's configured log sinks."""

import logging
from types import SimpleNamespace

import pytest
from loguru import logger

import httomo.logger as application_logging


@pytest.mark.parametrize("rank", [0, 1])
def test_backend_padding_message_reaches_logfile_once_on_rank_zero(
    tmp_path, monkeypatch, rank
):
    backend_logger = logging.getLogger("httomolibgpu.recon.algorithm")
    monkeypatch.setattr(backend_logger, "handlers", [])
    monkeypatch.setattr(backend_logger, "level", logging.NOTSET)
    monkeypatch.setattr(
        application_logging,
        "MPI",
        SimpleNamespace(COMM_WORLD=SimpleNamespace(rank=rank)),
    )
    logfile = tmp_path / "user.log"
    sink = logger.add(logfile, format="{message}", level="INFO")
    try:
        application_logging._configure_reconstruction_logging()
        application_logging._configure_reconstruction_logging()
        backend_logger.info(
            "Detector padding: %d pixels per side; detector width: %d -> %d.",
            100,
            2560,
            2760,
        )
    finally:
        logger.remove(sink)
    text = logfile.read_text()
    if rank == 0:
        assert (
            text.count(
                "Detector padding: 100 pixels per side; detector width: 2560 -> 2760."
            )
            == 1
        )
    else:
        assert text == ""
