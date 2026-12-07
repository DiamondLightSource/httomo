import logging
from types import SimpleNamespace

import pytest
from loguru import logger

import httomo.logger as logging_module


@pytest.mark.parametrize("rank", [0, 1])
def test_padding_logged_once_at_debug_per_run(monkeypatch, tmp_path, rank):
    backend = logging.getLogger("httomolibgpu.recon.algorithm")
    monkeypatch.setattr(backend, "handlers", [])
    monkeypatch.setattr(backend, "level", logging.NOTSET)
    monkeypatch.setattr(backend, "propagate", False)
    monkeypatch.setattr(
        logging_module, "MPI", SimpleNamespace(COMM_WORLD=SimpleNamespace(rank=rank))
    )
    debug_path = tmp_path / "debug.log"
    user_path = tmp_path / "user.log"
    debug_sink = logger.add(debug_path, level="DEBUG", format="{level}: {message}")
    user_sink = logger.add(user_path, level="INFO", format="{message}")
    try:
        logging_module._configure_reconstruction_logging()
        for _ in range(8):
            backend.info(
                "Detector padding: %d pixels per side; detector width: %d -> %d.",
                0,
                5120,
                5120,
            )
        backend.info("Other reconstruction message")
        first_run = debug_path.read_text()
        assert first_run.count("DEBUG: Detector padding:") == (1 if rank == 0 else 0)
        assert "Detector padding:" not in user_path.read_text()
        assert ("Other reconstruction message" in user_path.read_text()) == (rank == 0)

        # Starting another run resets the suppression without duplicating handlers.
        logging_module._configure_reconstruction_logging()
        backend.info(
            "Detector padding: %d pixels per side; detector width: %d -> %d.",
            100,
            5120,
            5320,
        )
        assert len(backend.handlers) == 1
        assert debug_path.read_text().count("DEBUG: Detector padding:") == (
            2 if rank == 0 else 0
        )
    finally:
        logger.remove(debug_sink)
        logger.remove(user_sink)
