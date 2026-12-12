"""Structured, fail-loud logging.

- Logs to stdout (flushed, for SLURM op_file.txt) AND to a per-run rotating file.
- `flush=True` semantics: handlers flush on every record so `tail -f` works under sbatch.
- `log_call` decorator times a stage and logs start/finish/failure uniformly.
"""
from __future__ import annotations

import functools
import logging
import os
import sys
import time
from pathlib import Path

_CONFIGURED = False


class _FlushStreamHandler(logging.StreamHandler):
    def emit(self, record):  # noqa: D102
        super().emit(record)
        self.flush()


def setup_logging(log_dir: str | os.PathLike | None = None,
                  level: str = "INFO",
                  run_name: str = "mangrove") -> logging.Logger:
    """Idempotent root-logger setup. Safe to call many times."""
    global _CONFIGURED
    logger = logging.getLogger("mangrove")
    if _CONFIGURED:
        return logger

    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    sh = _FlushStreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    if log_dir is not None:
        try:
            Path(log_dir).mkdir(parents=True, exist_ok=True)
            fh = logging.FileHandler(Path(log_dir) / f"{run_name}.log")
            fh.setFormatter(fmt)
            logger.addHandler(fh)
        except OSError as e:  # never let logging setup kill the run
            logger.warning("Could not open log file in %s: %s", log_dir, e)

    logger.propagate = False
    _CONFIGURED = True
    return logger


def get_logger(name: str = "mangrove") -> logging.Logger:
    if not _CONFIGURED:
        setup_logging()
    return logging.getLogger(f"mangrove.{name}" if name != "mangrove" else "mangrove")


def log_call(stage: str):
    """Decorator: log start / elapsed / failure of a stage with consistent format."""

    def deco(fn):
        @functools.wraps(fn)
        def wrap(*args, **kwargs):
            log = get_logger(stage)
            t0 = time.time()
            log.info("START %s", stage)
            try:
                out = fn(*args, **kwargs)
                log.info("DONE  %s (%.1fs)", stage, time.time() - t0)
                return out
            except Exception as e:  # noqa: BLE001 - we re-raise after logging
                log.error("FAIL  %s (%.1fs): %s: %s",
                          stage, time.time() - t0, type(e).__name__, e)
                raise
        return wrap
    return deco
